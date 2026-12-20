"""The demonstration: does an information-optimal trajectory identify the material better?

    uv run python -m diff_mat_char.experiment_design.demo [--samples 200] [--out DIR]

Takes the committed design (``assets/designs/beam_d_optimal.json``: two manual trajectories and
the optimized one), and for each of them

1. simulates the experiment on the beam and computes the Fisher information about ``(mu, lam)``:
   the D-optimal criterion ``log det`` and the Cramer-Rao standard errors it predicts;
2. checks that prediction the hard way: simulates ``--samples`` noisy copies of the measurement,
   recovers the parameters from each by Gauss-Newton, and measures the spread of the estimates.

It writes ``experiment_design_demo.json`` (every number in the figure) and
``experiment_design_demo.png``. Needs a CUDA GPU with the newton_mk libraries built; see the
README. About 5 minutes per 100 samples.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from diff_mat_char.experiment_design import estimate, information, optimize, sensitivities
from diff_mat_char.experiment_design.specimen import load_beam

DEFAULT_OUT = Path("runs") / "experiment_design_demo"

#: One colour and one marker per trajectory, fixed: the colour follows the trajectory wherever
#: it appears. Categorical slots 1 to 3 of the validated default palette (all-pairs colour-vision
#: separation 10.8 or better); the marker shapes and the direct labels carry identity without it.
STYLE = {
    "axial pull": {"color": "#257de0", "marker": "s"},
    "pull with twist": {"color": "#f47230", "marker": "^"},
    "optimized": {"color": "#00b894", "marker": "o"},
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def run(samples: int, seed: int = 0, mesh: float = 5.0) -> dict:
    """Score and Monte Carlo every trajectory of the committed design. Returns plain data."""
    design = json.loads(optimize.DESIGN_PATH.read_text())
    problem = optimize.DesignProblem(load_beam(mesh, dt=design["dt_s"]), duration=design["duration_s"])
    truth = sensitivities.material_parameters(problem.specimen)
    rng = np.random.default_rng(seed)
    results = {}
    for name, control in optimize.load_controls(optimize.DESIGN_PATH).items():
        started = time.perf_counter()
        scored = problem.evaluate(control)
        if not scored.feasible:
            raise RuntimeError(f"trajectory {name!r} is outside the rig's limits: "
                               f"{dict(zip(optimize.CONSTRAINT_NAMES, np.round(scored.usage, 3)))}")
        model = estimate.WrenchModel(problem.specimen, problem.spline(control))
        recovered = estimate.monte_carlo(model, problem.noise, truth, samples, rng)
        bound = information.cramer_rao_bound(recovered.information)
        results[name] = {
            "control": np.asarray(control).tolist(),
            "log_det": information.log_det(recovered.information),
            "information": recovered.information.tolist(),
            "predicted_standard_error": np.sqrt(np.diag(bound)).tolist(),
            "monte_carlo_standard_error": recovered.errors.std(axis=0, ddof=1).tolist(),
            "monte_carlo_mean_error": recovered.errors.mean(axis=0).tolist(),
            "predicted_correlation": float(bound[0, 1] / np.sqrt(bound[0, 0] * bound[1, 1])),
            "monte_carlo_correlation": float(np.corrcoef(recovered.errors.T)[0, 1]),
            "limit_usage": dict(zip(optimize.CONSTRAINT_NAMES, scored.usage.tolist())),
            "estimates": recovered.estimates.tolist(),
            "seconds": round(time.perf_counter() - started, 1),
        }
        print(f"{name}: done in {results[name]['seconds']:.0f} s", flush=True)
    return {
        "truth": {"mu": truth[0], "lam": truth[1]},
        "samples": samples,
        "seed": seed,
        "vertices": int(problem.specimen.rest_positions.shape[0]),
        "steps": int(round(design["duration_s"] / design["dt_s"])),
        "duration_s": design["duration_s"],
        "noise_sigma": np.asarray(problem.noise.sigma).tolist(),
        # A variance estimated from N draws is uncertain by sqrt(2 / (N - 1)) of itself.
        "variance_sampling_error": float(np.sqrt(2.0 / (samples - 1))),
        "trajectories": results,
    }


def joint_error(trajectory: dict, truth) -> float:
    """Mean of ``error^T I error`` over the fits: 2 if they are Gaussian with the predicted covariance."""
    errors = np.asarray(trajectory["estimates"]) - np.asarray(truth)
    return float(np.einsum("ni,ij,nj->n", errors, np.asarray(trajectory["information"]), errors).mean())


def summarize(results: dict) -> str:
    """The comparison as a text table, with the check of Monte Carlo against the prediction."""
    truth = np.array([results["truth"]["mu"], results["truth"]["lam"]])
    band = 3.0 * results["variance_sampling_error"]
    lines = [
        f"{results['samples']} noisy experiments per trajectory; true mu = {truth[0]:.4f}, lam = {truth[1]:.4f} MPa",
        f"{'trajectory':17s} {'log det':>8s}   {'std error of mu, % of mu':>27s}   {'std error of lam, % of lam':>27s}   "
        f"variance / bound",
        f"{'':17s} {'':8s}   {'predicted':>13s} {'Monte Carlo':>13s}   {'predicted':>13s} {'Monte Carlo':>13s}   "
        f"{'mu':>6s} {'lam':>6s}",
    ]
    curved = []
    for name, r in results["trajectories"].items():
        predicted = 100 * np.array(r["predicted_standard_error"]) / truth
        measured = 100 * np.array(r["monte_carlo_standard_error"]) / truth
        ratio = (measured / predicted) ** 2
        joint = joint_error(r, truth)
        if abs(joint - 2.0) > 3.0 * 2.0 / np.sqrt(results["samples"]):
            curved.append(name)
        lines.append(f"{name:17s} {r['log_det']:8.3f}   {predicted[0]:13.4f} {measured[0]:13.4f}   "
                     f"{predicted[1]:13.4f} {measured[1]:13.4f}   {ratio[0]:6.2f} {ratio[1]:6.2f}   {joint:8.2f}")
    lines[1] += "   joint"
    lines[2] += "   (2 = ok)"
    lines.append(f"(variance / bound is 1 when the estimates are as tight as the information predicts; "
                 f"with {results['samples']} samples, within {band:.2f} of 1 is sampling error)")
    lines.append("(joint: the mean squared error of the fits in units of the predicted covariance, both "
                 "parameters together; 2 when the fits fill the predicted region)")
    for name in curved:
        lines.append(f"note: for {name} the joint figure is off. Each parameter's spread is as predicted, but "
                     f"the fits do not lie in the predicted region: this trajectory determines one combination of "
                     f"the parameters so poorly that the model is not linear over the range the fits cover, "
                     f"and they follow a curve. The prediction is a linearization and is not reliable here.")
    names = list(results["trajectories"])
    best, others = results["trajectories"]["optimized"], [n for n in names if n != "optimized"]
    for other in others:
        r = results["trajectories"][other]
        gain = np.array(r["monte_carlo_standard_error"]) / np.array(best["monte_carlo_standard_error"])
        lines.append(f"optimized vs {other}: log det +{best['log_det'] - r['log_det']:.2f}; Monte Carlo spread "
                     f"{gain[0]:.1f}x tighter in mu, {gain[1]:.1f}x tighter in lam")
    return "\n".join(lines)


def _ellipse(bound, level: float = 5.991, points: int = 200) -> np.ndarray:
    """Boundary of the 95% region of a 2-D Gaussian with covariance ``bound`` (chi-square, 2 dof)."""
    values, vectors = np.linalg.eigh(bound)
    angle = np.linspace(0.0, 2.0 * np.pi, points)
    circle = np.stack([np.cos(angle), np.sin(angle)])
    return (vectors @ (np.sqrt(level * values)[:, None] * circle)).T


def plot(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth = np.array([results["truth"]["mu"], results["truth"]["lam"]])
    names = list(results["trajectories"])
    rows = np.arange(len(names))[::-1]  # first trajectory on top

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure = plt.figure(figsize=(12.0, 8.2), constrained_layout=True)
    grid = figure.add_gridspec(2, 6, height_ratios=[1.0, 1.7])
    top = [figure.add_subplot(grid[0, 0:2]), figure.add_subplot(grid[0, 2:4]), figure.add_subplot(grid[0, 4:6])]
    wide, zoom = figure.add_subplot(grid[1, 0:3]), figure.add_subplot(grid[1, 3:6])

    # Top left: the criterion. A dot per trajectory; log det has no meaningful zero to grow a bar from.
    axis = top[0]
    for row, name in zip(rows, names):
        value = results["trajectories"][name]["log_det"]
        axis.plot(value, row, STYLE[name]["marker"], color=STYLE[name]["color"], markersize=10)
        axis.annotate(f"{value:.1f}", (value, row), xytext=(0, 9), textcoords="offset points", ha="center")
    axis.set_yticks(rows, names)
    axis.set_ylim(-0.6, len(names) - 0.4)
    axis.set_xlabel("log det of the Fisher information")
    axis.set_title("Information (D-optimal criterion)", loc="left", fontsize=10.5)
    values = [results["trajectories"][n]["log_det"] for n in names]
    axis.set_xlim(min(values) - 2.0, max(values) + 2.0)

    # Top middle and right: predicted against measured standard error, one parameter each.
    for axis, index, symbol in ((top[1], 0, "μ"), (top[2], 1, "λ")):
        for row, name in zip(rows, names):
            r, style = results["trajectories"][name], STYLE[name]
            predicted = 100 * r["predicted_standard_error"][index] / truth[index]
            measured = 100 * r["monte_carlo_standard_error"][index] / truth[index]
            axis.plot(predicted, row + 0.16, style["marker"], markerfacecolor="white", markeredgecolor=style["color"],
                      markeredgewidth=1.8, markersize=9)
            axis.plot(measured, row - 0.16, style["marker"], color=style["color"], markersize=9)
            axis.annotate(f"{measured:.3g}%", (measured, row - 0.16), xytext=(9, 0), textcoords="offset points",
                          va="center")
        axis.set_xscale("log")
        axis.set_yticks(rows, [] if index else names)
        if index:
            axis.tick_params(axis="y", length=0)
        axis.set_ylim(-0.6, len(names) - 0.4)
        axis.set_xlabel(f"standard error of {symbol}, % of its value (log scale)")
        axis.set_title(f"Uncertainty in {symbol}", loc="left", fontsize=10.5)
        low, high = axis.get_xlim()
        axis.set_xlim(low / 1.6, high * 4.0)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    top[1].plot([], [], "o", markerfacecolor="white", markeredgecolor=MUTED, markeredgewidth=1.8, markersize=8,
                label="predicted (Cramér–Rao)")
    top[1].plot([], [], "o", color=MUTED, markersize=8, label=f"Monte Carlo, {results['samples']} fits")
    top[1].legend(loc="lower right", frameon=False, fontsize=8.5, handletextpad=0.3)

    # Bottom: the estimates themselves, as relative errors, with each trajectory's predicted 95% region.
    def scatter(axis, shown, title):
        for name in shown:
            r, style = results["trajectories"][name], STYLE[name]
            errors = 100 * (np.asarray(r["estimates"]) - truth) / truth
            axis.plot(errors[:, 0], errors[:, 1], style["marker"], color=style["color"], markersize=3.6,
                      markeredgecolor="white", markeredgewidth=0.4, alpha=0.9, linestyle="none")
            outline = 100 * _ellipse(np.linalg.inv(np.asarray(r["information"]))) / truth
            axis.plot(outline[:, 0], outline[:, 1], color=style["color"], linewidth=2.0)
        axis.axhline(0.0, color=GRID, linewidth=0.8, zorder=0)
        axis.axvline(0.0, color=GRID, linewidth=0.8, zorder=0)
        axis.set_xlabel("error in μ, % of its value")
        axis.set_ylabel("error in λ, % of its value")
        axis.set_title(title, loc="left", fontsize=10.5)

    def label_regions(axis, shown, offsets):
        """Name each region beside it, joined by a leader in the trajectory's colour."""
        for name in shown:
            outline = 100 * _ellipse(np.linalg.inv(np.asarray(results["trajectories"][name]["information"]))) / truth
            peak = outline[np.argmax(outline[:, 1])]
            axis.annotate(name, peak, xytext=offsets[name], textcoords="offset points", ha="left", va="center",
                          fontsize=9.5, fontweight="bold",
                          arrowprops={"arrowstyle": "-", "color": STYLE[name]["color"], "linewidth": 1.2,
                                      "shrinkA": 2, "shrinkB": 0})

    scatter(wide, names, "Recovered parameters: every fit, and the predicted 95% region")
    # The two tighter regions sit on top of each other at this scale: fan their labels out.
    label_regions(wide, names, dict(zip(names, ((14, 4), (70, 62), (70, 30)))))
    zoomed = [name for name in names if name != names[0]]
    scatter(zoom, zoomed, f"The same, without {names[0]} (note the axis ranges)")
    label_regions(zoom, zoomed, dict(zip(zoomed, ((14, 4), (40, 34)))))

    figure.suptitle(
        f"Identifying (μ, λ) of the 20 × 20 × 80 mm beam from simulated six-axis wrenches: "
        f"manual trajectories against the optimized one\n"
        f"{results['duration_s']:g} s at {results['steps'] / results['duration_s']:g} Hz, "
        f"{results['vertices']} mesh vertices, sensor noise of one Mini40 SI-40-2 resolution step per axis; "
        f"all data simulated",
        fontsize=10.5, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=200, help="noisy experiments per trajectory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="directory for the JSON and the figure")
    parser.add_argument("--replot", action="store_true", help="redraw the figure from an existing JSON; no simulation")
    args = parser.parse_args()
    data = args.out / "experiment_design_demo.json"
    if args.replot:
        results = json.loads(data.read_text())
    else:
        results = run(args.samples, args.seed)
        args.out.mkdir(parents=True, exist_ok=True)
        data.write_text(json.dumps(results, indent=1) + "\n")
    plot(results, args.out / "experiment_design_demo.png")
    print(summarize(results))
    print(f"wrote {data} and {args.out / 'experiment_design_demo.png'}")


if __name__ == "__main__":
    main()
