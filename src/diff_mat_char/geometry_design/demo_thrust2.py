"""Thrust 2's demonstration (superseded by ``demo``: linear tets, 108% volume; kept for the record).

Do a designed shape and a designed trajectory identify the material better?

    uv run python -m diff_mat_char.geometry_design.demo_thrust2 [--samples 60] [--out DIR]

Five designs, from the committed files in ``assets/designs``, each a specimen shape and a
fixture trajectory:

1. the bar under a trajectory one would try by hand (pull with twist);
2. the bar under Thrust 1's optimized trajectory;
3. the bar under its own best trajectory (re-optimized on the mesh size used here);
4. the optimized shape under Thrust 1's optimized trajectory (geometry only);
5. the joint design: shape and trajectory optimized together.

For each one the script meshes the shape afresh, runs the experiment, and reports

* ``log det`` of the Fisher information about ``(mu, lam)`` and the standard errors it predicts;
* every limit: wrench and motion, stretch, volume, envelope, feature size, connectivity;
* a Monte Carlo check of the prediction: ``--samples`` noisy experiments, the parameters
  recovered from each by Gauss-Newton, and the spread of the estimates.

It writes ``geometry_design_demo.json`` (every number in the figure) and
``geometry_design_demo.png``. Needs a CUDA GPU with the newton_mk libraries built and the
fTetWild binary (see the README). About 7 minutes for 10 samples, half an hour for 60.

Every run meshes anew, and the mesher is not reproducible: ``log det`` of one design moves by
about 0.1 from run to run. The differences this script reports between designs 3, 4 and 5 are a
few tenths; the averages over several meshes, at two mesh sizes, are in
``assets/designs/joint_d_optimal.json`` and are printed at the end.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from diff_mat_char.experiment_design import estimate, information, optimize, sensitivities
from diff_mat_char.experiment_design.demo import _ellipse, joint_error
from diff_mat_char.geometry_design import codesign, constraints, sdf, tetmesh
from diff_mat_char.geometry_design import optimize_geometry as geometry

DEFAULT_OUT = Path("runs") / "geometry_design_demo"

MANUAL, THRUST_1, BAR_BEST, SHAPE, JOINT = (
    "bar, manual trajectory", "bar, Thrust 1 trajectory", "bar, its best trajectory",
    "optimized shape, Thrust 1 trajectory", "joint design")

#: One colour and one marker per design, fixed: the colour follows the design wherever it
#: appears. Categorical slots 1 to 5 of the validated default palette, in order; marker shapes
#: and direct labels carry identity without the colour.
STYLE = {
    MANUAL: {"color": "#257de0", "marker": "s"},
    THRUST_1: {"color": "#f47230", "marker": "^"},
    BAR_BEST: {"color": "#00b894", "marker": "o"},
    SHAPE: {"color": "#f2a600", "marker": "D"},
    JOINT: {"color": "#ee7fac", "marker": "P"},
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load_designs() -> dict[str, codesign.Design]:
    """The five designs, from the committed files."""
    config = sdf.SDFConfig()
    bar = sdf.init_params(config, jax.random.PRNGKey(0))
    thrust_1 = optimize.load_controls(optimize.DESIGN_PATH)
    bar_best = np.asarray(json.loads(codesign.BAR_TRAJECTORY_PATH.read_text())["control"])
    shape_config, shape = sdf.load(geometry.GEOMETRY_PATH)
    return {
        MANUAL: codesign.Design(config, bar, thrust_1["pull with twist"]),
        THRUST_1: codesign.Design(config, bar, thrust_1["optimized"]),
        BAR_BEST: codesign.Design(config, bar, bar_best),
        SHAPE: codesign.Design(shape_config, shape, thrust_1["optimized"]),
        JOINT: codesign.load_design(codesign.JOINT_PATH),
    }


def section_areas(design: codesign.Design, stations: int = 81, spacing: float = 0.25):
    """Cross-section area of the shape along its axis: ``(z, area)`` in mm and mm^2."""
    config = design.config
    half = 0.5 * config.envelope + 1.0
    line = np.arange(-half + 0.5 * spacing, half, spacing)
    x, y = np.meshgrid(line, line, indexing="ij")
    z = np.linspace(0.5, config.length - 0.5, stations)  # the end faces themselves are on the surface
    areas = []
    for station in z:
        points = np.stack([x.ravel(), y.ravel(), np.full(x.size, station)], axis=1)
        areas.append(float((np.asarray(sdf.phi(config, design.params, jnp.asarray(points))) < 0.0).sum()) * spacing**2)
    return z, np.array(areas)


def run(samples: int, seed: int = 0, edge_length: float = 2.5) -> dict:
    """Score, check and Monte Carlo every design, each on a fresh mesh. Returns plain data."""
    options = geometry.Options(edge_length=edge_length)
    rng = np.random.default_rng(seed)
    results = {}
    truth = None
    for name, design in load_designs().items():
        started = time.perf_counter()
        built = tetmesh.build_specimen(design.config, design.params, edge_length=edge_length,
                                       grid_spacing=min(2.5, edge_length), dt=options.dt)
        specimen = built.specimen
        truth = sensitivities.material_parameters(specimen)
        spline = geometry._spline(design.control, options)
        model = estimate.WrenchModel(specimen, spline)
        recovered = estimate.monte_carlo(model, options.noise, truth, samples, rng)
        # The limits, on this mesh.
        nominal = model.linearize(truth)
        usage = np.concatenate([constraints.wrench_usage(nominal.wrenches, options.rig.wrench),
                                geometry._motion_usage(spline, options)])
        stretch = constraints.trajectory_stretch(specimen, spline, config=design.config)
        report = constraints.check_geometry(constraints.field_of(design.config, design.params), design.config)
        violations = geometry._violations(report, usage, stretch, options)
        bound = information.cramer_rao_bound(recovered.information)
        z, areas = section_areas(design)
        results[name] = {
            "control": np.asarray(design.control).tolist(),
            "vertices": int(specimen.rest_positions.shape[0]),
            "log_det": information.log_det(recovered.information),
            "information": recovered.information.tolist(),
            "predicted_standard_error": np.sqrt(np.diag(bound)).tolist(),
            "monte_carlo_standard_error": recovered.errors.std(axis=0, ddof=1).tolist(),
            "monte_carlo_mean_error": recovered.errors.mean(axis=0).tolist(),
            "limit_usage": dict(zip(optimize.CONSTRAINT_NAMES, usage.tolist())),
            "stretch": stretch, "volume": report.volume_fraction, "minimum_feature": report.minimum_feature,
            "envelope_margin": report.envelope_margin, "bodies": report.bodies, "violations": violations,
            "section_z": z.tolist(), "section_area": areas.tolist(),
            "estimates": recovered.estimates.tolist(),
            "seconds": round(time.perf_counter() - started, 1),
        }
        print(f"{name}: log det {results[name]['log_det']:.3f}, done in {results[name]['seconds']:.0f} s", flush=True)
    return {
        "truth": {"mu": truth[0], "lam": truth[1]},
        "samples": samples, "seed": seed, "edge_length": edge_length,
        "duration_s": options.duration, "steps": int(round(options.duration / options.dt)),
        "noise_sigma": np.asarray(options.noise.sigma).tolist(),
        "max_stretch": options.limits.max_stretch,
        # A variance estimated from N draws is uncertain by sqrt(2 / (N - 1)) of itself.
        "variance_sampling_error": float(np.sqrt(2.0 / (samples - 1))),
        "designs": results,
    }


def checks(results: dict) -> list[tuple[str, bool, str]]:
    """The three claims of the demonstration on this run: ``(claim, holds, the numbers)``."""
    d = results["designs"]
    value = {name: d[name]["log_det"] for name in d}
    truth = np.array([results["truth"]["mu"], results["truth"]["lam"]])
    out = [
        ("(a) the optimized shape is more informative than the bar, same trajectory",
         value[SHAPE] > value[THRUST_1],
         f"{value[SHAPE]:.2f} against {value[THRUST_1]:.2f} ({value[SHAPE] - value[THRUST_1]:+.2f})"),
        ("(b) the joint design beats trajectory-only and geometry-only",
         value[JOINT] > value[BAR_BEST] and value[JOINT] > value[SHAPE],
         f"{value[JOINT]:.2f} against {value[BAR_BEST]:.2f} ({value[JOINT] - value[BAR_BEST]:+.2f}) and "
         f"{value[SHAPE]:.2f} ({value[JOINT] - value[SHAPE]:+.2f})"),
        ("    every design inside every limit", all(not d[name]["violations"] for name in d),
         "; ".join(f"{name}: {', '.join(d[name]['violations'])}" for name in d if d[name]["violations"]) or "yes"),
    ]
    band = 3.0 * results["variance_sampling_error"]
    joint_band = 3.0 * 2.0 / np.sqrt(results["samples"])
    worst_ratio, worst_joint = 0.0, 0.0
    for name in (BAR_BEST, SHAPE, JOINT):
        ratio = (np.array(d[name]["monte_carlo_standard_error"]) / np.array(d[name]["predicted_standard_error"])) ** 2
        worst_ratio = max(worst_ratio, float(np.abs(ratio - 1.0).max()))
        worst_joint = max(worst_joint, abs(joint_error(d[name], truth) - 2.0))
    tighter = all(np.all(np.array(d[JOINT]["monte_carlo_standard_error"]) < np.array(d[other]["monte_carlo_standard_error"]))
                  for other in (MANUAL, THRUST_1))
    out.append(("(c) Monte Carlo recovery matches the prediction for the optimized designs",
                worst_ratio < band and worst_joint < joint_band,
                f"variance / bound within {worst_ratio:.2f} of 1 (sampling error allows {band:.2f}); joint statistic "
                f"within {worst_joint:.2f} of 2 (allows {joint_band:.2f})"))
    out.append(("    and the joint design's fits are tighter than the bar's under Thrust 1's trajectories", tighter,
                "in both parameters" if tighter else "not in both parameters"))
    return out


def summarize(results: dict) -> str:
    truth = np.array([results["truth"]["mu"], results["truth"]["lam"]])
    d = results["designs"]
    width = max(len(name) for name in d)
    lines = [
        f"{results['samples']} noisy experiments per design; true mu = {truth[0]:.4f}, lam = {truth[1]:.4f} MPa; "
        f"{results['edge_length']:g} mm meshes",
        f"{'design':{width}s} {'log det':>8s}   {'std error of mu, %':>21s}   {'std error of lam, %':>21s}   "
        f"{'var / bound':>11s} {'joint':>6s}   {'limits: wrench, stretch, volume':>31s}",
        f"{'':{width}s} {'':8s}   {'predicted':>10s} {'MC':>10s}   {'predicted':>10s} {'MC':>10s}   "
        f"{'mu':>5s} {'lam':>5s} {'(2)':>6s}",
    ]
    for name, r in d.items():
        predicted = 100 * np.array(r["predicted_standard_error"]) / truth
        measured = 100 * np.array(r["monte_carlo_standard_error"]) / truth
        ratio = (measured / predicted) ** 2
        wrench = max(list(r["limit_usage"].values())[:6])
        lines.append(f"{name:{width}s} {r['log_det']:8.3f}   {predicted[0]:10.4f} {measured[0]:10.4f}   "
                     f"{predicted[1]:10.4f} {measured[1]:10.4f}   {ratio[0]:5.2f} {ratio[1]:5.2f} "
                     f"{joint_error(r, truth):6.2f}   {wrench:10.3f} {r['stretch']:9.3f} {100 * r['volume']:9.1f}%"
                     + ("" if not r["violations"] else f"   VIOLATES: {'; '.join(r['violations'])}"))
    lines.append(f"(var / bound is 1 when the fits are as tight as the information predicts; with "
                 f"{results['samples']} samples, within {3.0 * results['variance_sampling_error']:.2f} of 1 is "
                 f"sampling error. joint: mean squared error of the fits in units of the predicted covariance; 2 "
                 f"when they fill the predicted region. Limits: 1 for the wrench, {results['max_stretch']:g} for "
                 f"the stretch, 70% to 110% for the volume.)")
    lines.append("")
    for claim, holds, numbers in checks(results):
        lines.append(f"{'PASS' if holds else 'FAIL'}  {claim}: {numbers}")
    record = json.loads(codesign.JOINT_PATH.with_suffix(".json").read_text()).get("comparison")
    if record:
        lines.append("")
        lines.append("The same designs averaged over several fresh meshes (committed record; mean +- sd of log det):")
        for size, table in record.items():
            for name, row in table.items():
                lines.append(f"  {size} mm  {name:38s} {row['mean']:.3f} +- {row['sd']:.3f}")
    return "\n".join(lines)


def plot(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401  (used as matplotlib.ticker below)

    truth = np.array([results["truth"]["mu"], results["truth"]["lam"]])
    d = results["designs"]
    names = list(d)
    rows = np.arange(len(names))[::-1]  # first design on top

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure = plt.figure(figsize=(13.0, 9.0), constrained_layout=True)
    grid = figure.add_gridspec(2, 6, height_ratios=[1.0, 1.5])
    top = [figure.add_subplot(grid[0, 0:2]), figure.add_subplot(grid[0, 2:4]), figure.add_subplot(grid[0, 4:6])]
    cloud, shape = figure.add_subplot(grid[1, 0:3]), figure.add_subplot(grid[1, 3:6])

    # Top left: the criterion. A dot per design; log det has no meaningful zero to grow a bar from.
    axis = top[0]
    for row, name in zip(rows, names):
        value = d[name]["log_det"]
        axis.plot(value, row, STYLE[name]["marker"], color=STYLE[name]["color"], markersize=10)
        axis.annotate(f"{value:.1f}", (value, row), xytext=(0, 9), textcoords="offset points", ha="center")
    axis.set_yticks(rows, names)
    axis.set_ylim(-0.6, len(names) - 0.4)
    axis.set_xlabel("log det of the Fisher information")
    axis.set_title("Information (D-optimal criterion)", loc="left", fontsize=10.5)
    values = [d[n]["log_det"] for n in names]
    axis.set_xlim(min(values) - 1.0, max(values) + 1.0)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)

    # Top middle and right: predicted against measured standard error, one parameter each.
    for axis, index, symbol in ((top[1], 0, "μ"), (top[2], 1, "λ")):
        for row, name in zip(rows, names):
            r, style = d[name], STYLE[name]
            predicted = 100 * r["predicted_standard_error"][index] / truth[index]
            measured = 100 * r["monte_carlo_standard_error"][index] / truth[index]
            axis.plot(predicted, row + 0.16, style["marker"], markerfacecolor="white", markeredgecolor=style["color"],
                      markeredgewidth=1.8, markersize=9)
            axis.plot(measured, row - 0.16, style["marker"], color=style["color"], markersize=9)
            axis.annotate(f"{measured:.3g}%", (measured, row - 0.16), xytext=(9, 0), textcoords="offset points",
                          va="center")
        axis.set_xscale("log")
        axis.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
        axis.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axis.set_yticks(rows, [])
        axis.tick_params(axis="y", length=0)
        axis.set_ylim(-0.6, len(names) - 0.4)
        axis.set_xlabel(f"standard error of {symbol}, % of its value (log scale)", fontsize=9)
        axis.set_title(f"Uncertainty in {symbol}", loc="left", fontsize=10.5)
        low, high = axis.get_xlim()
        axis.set_xlim(low / 1.3, high * 2.2)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    top[1].plot([], [], "o", markerfacecolor="white", markeredgecolor=MUTED, markeredgewidth=1.8, markersize=8,
                label="predicted (Cramér–Rao)")
    top[1].plot([], [], "o", color=MUTED, markersize=8, label=f"Monte Carlo, {results['samples']} fits")
    top[1].legend(loc="lower right", frameon=False, fontsize=8.5, handletextpad=0.3)

    # Bottom left: the fits of the three optimized designs, with each one's predicted 95% region.
    shown = [BAR_BEST, SHAPE, JOINT]
    peaks = {}
    for name in shown:
        r, style = d[name], STYLE[name]
        errors = 100 * (np.asarray(r["estimates"]) - truth) / truth
        cloud.plot(errors[:, 0], errors[:, 1], style["marker"], color=style["color"], markersize=4.0,
                   markeredgecolor="white", markeredgewidth=0.4, alpha=0.9, linestyle="none")
        outline = 100 * _ellipse(np.linalg.inv(np.asarray(r["information"]))) / truth
        cloud.plot(outline[:, 0], outline[:, 1], color=style["color"], linewidth=2.0)
        peaks[name] = outline
    cloud.axhline(0.0, color=GRID, linewidth=0.8, zorder=0)
    cloud.axvline(0.0, color=GRID, linewidth=0.8, zorder=0)
    cloud.set_xlabel("error in μ, % of its value")
    cloud.set_ylabel("error in λ, % of its value")
    cloud.set_title("Recovered parameters of the three optimized designs: every fit,\nand the predicted 95% region",
                    loc="left", fontsize=10.5)
    for name in shown:  # three series whose regions overlap: a legend, in the designs' own colours and markers
        cloud.plot([], [], STYLE[name]["marker"], color=STYLE[name]["color"], markersize=7, linestyle="-",
                   linewidth=2.0, label=name)
    cloud.legend(loc="upper right", frameon=False, fontsize=9.5)

    # Bottom right: what the shapes are. Cross-section area along the axis, relative to the bar's.
    bar_area = np.asarray(d[THRUST_1]["section_area"])
    z = np.asarray(d[THRUST_1]["section_z"])
    shape.axhline(100.0, color=MUTED, linewidth=1.2)
    shape.annotate("bar", (80.0, 100.0), xytext=(5, 0), textcoords="offset points", va="center", color=INK)
    for name, label in ((SHAPE, "optimized shape"), (JOINT, "joint design")):
        relative = 100.0 * np.asarray(d[name]["section_area"]) / bar_area
        # The two profiles nearly coincide, so no room for labels on the lines: a legend.
        shape.plot(z, relative, color=STYLE[name]["color"], linewidth=2.0,
                   label=f"{label}: up to {np.nanmax(relative) - 100:+.0f}%")
    shape.legend(loc="upper left", bbox_to_anchor=(0.14, 0.98), frameon=False, fontsize=9.5)
    for low, high in ((0.0, 10.0), (70.0, 80.0)):
        shape.axvspan(low, high, color=GRID, zorder=0)
    shape.set_ylim(bottom=94.0)
    shape.annotate("mounting zone\n(fixed end)", (5.0, 94.0), xytext=(0, 4), textcoords="offset points",
                   ha="center", va="bottom", fontsize=8.5, color=MUTED)
    shape.annotate("mounting zone\n(sensor end)", (75.0, 94.0), xytext=(0, 4), textcoords="offset points",
                   ha="center", va="bottom", fontsize=8.5, color=MUTED)
    shape.set_xlim(0.0, 88.0)
    shape.set_xlabel("position along the specimen, mm")
    shape.set_ylabel("cross-section area, % of the bar's")
    shape.set_title("The shapes: cross-section area along the axis", loc="left", fontsize=10.5)
    shape.grid(axis="y", color=GRID, linewidth=0.8)
    shape.set_axisbelow(True)

    figure.suptitle(
        f"Identifying (μ, λ) from simulated six-axis wrenches: designing the specimen's shape as well as the "
        f"fixture's trajectory\n"
        f"{results['duration_s']:g} s at {results['steps'] / results['duration_s']:g} Hz, "
        f"{results['edge_length']:g} mm meshes, sensor noise of one Mini40 SI-40-2 resolution step per axis; "
        f"every design inside the rig, stretch and volume limits; all data simulated",
        fontsize=10.5, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=60, help="noisy experiments per design")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--edge-length", type=float, default=2.5, help="tet size of the meshes, mm")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="directory for the JSON and the figure")
    parser.add_argument("--replot", action="store_true", help="redraw the figure from an existing JSON; no simulation")
    args = parser.parse_args()
    data = args.out / "geometry_design_demo.json"
    if args.replot:
        results = json.loads(data.read_text())
    else:
        results = run(args.samples, args.seed, args.edge_length)
        args.out.mkdir(parents=True, exist_ok=True)
        data.write_text(json.dumps(results, indent=1) + "\n")
    plot(results, args.out / "geometry_design_demo.png")
    print(summarize(results))
    print(f"wrote {data} and {args.out / 'geometry_design_demo.png'}")


if __name__ == "__main__":
    main()
