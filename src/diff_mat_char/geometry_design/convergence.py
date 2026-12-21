"""Does the information converge under mesh refinement? A measurement, for the bar.

    uv run python -m diff_mat_char.geometry_design.convergence [--out FILE] [--repeats 3]
    uv run python -m diff_mat_char.geometry_design.convergence --summarize FILE

For the rectangular bar under two fixed trajectories (Thrust 1's optimized one and the bar's
best one), with linear and with quadratic tetrahedra, at Poisson ratios 0.45 and 0.49, on
several mesh sizes and several fresh meshes of each size: ``log det`` of the Fisher information
about ``(mu, lam)``, the two standard errors and the peak wrench.

Every mesh is a fresh fTetWild mesh of the bar's field, built through the same pipeline as the
designed shapes. One mesh serves both Poisson ratios and both trajectories, so those
comparisons are paired; meshes of different sizes and elements are independent draws. The
"size" of a quadratic mesh is the size of the linear mesh it was made from: at a given size
it has about seven times the nodes.

Linear tetrahedra lock as the material approaches incompressible and over-report the
information about ``lam``; whether, and where, each element's ``log det`` stops moving is what
this script records. Results go to a JSON file as they come.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from diff_mat_char.experiment_design import information, optimize, sensitivities, specimen
from diff_mat_char.experiment_design.observations import MINI40_SI_40_2
from diff_mat_char.experiment_design.trajectory import PoseSpline
from diff_mat_char.geometry_design import codesign, sdf, tetmesh

DEFAULT_OUT = Path(__file__).resolve().parents[3] / "docs" / "figures" / "thrust3_convergence.json"
SIZES = {"linear": (5.0, 2.5, 1.6, 1.2), "quadratic": (10.0, 7.0, 5.0, 3.5, 2.5)}
POISSON_RATIOS = (0.45, 0.49)
DURATION, DT = 2.0, 2.0e-2


def trajectories() -> dict[str, np.ndarray]:
    return {
        "Thrust 1 optimized": optimize.load_controls(optimize.DESIGN_PATH)["optimized"],
        "bar's best": np.asarray(json.loads(codesign.BAR_TRAJECTORY_PATH.read_text())["control"]),
    }


def measure(built, control, poisson_ratio: float) -> dict:
    """Information, standard errors and peak wrench of one mesh under one trajectory."""
    mu, lam = specimen.lame_parameters(specimen.YOUNGS_MODULUS, poisson_ratio)
    spline = PoseSpline(jax.numpy.asarray(np.asarray(control).reshape(-1, 6)), DURATION)
    result = sensitivities.tangent_sensitivities(built.specimen.with_material(mu, lam), spline)
    info = information.fisher_information(result.jacobian, MINI40_SI_40_2)
    errors = np.sqrt(np.diag(np.linalg.inv(info)))
    return {"log_det": information.log_det(info), "se_mu": float(errors[0]), "se_lam": float(errors[1]),
            "se_mu_relative": float(errors[0] / mu), "se_lam_relative": float(errors[1] / lam),
            "peak_wrench": np.abs(result.wrenches).max(axis=0).tolist()}


def run(out: Path, repeats: int, sizes: dict | None = None, log=print) -> list[dict]:
    """Every (element, size, mesh, Poisson ratio, trajectory); appended to ``out`` as they finish."""
    sizes = SIZES if sizes is None else sizes
    config = sdf.SDFConfig()
    bar = sdf.init_params(config, jax.random.PRNGKey(0))
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(r["element"], r["size"], r["mesh"], r["poisson_ratio"], r["trajectory"]) for r in rows}
    # Coarse meshes of both elements first, so that the cheap results are in early.
    order = sorted(((element, size) for element in sizes for size in sizes[element]),
                   key=lambda item: -item[1] * (0.5 if item[0] == "quadratic" else 1.0))
    for element, size in order:
        for mesh in range(repeats):
            wanted = [(nu, name) for nu in POISSON_RATIOS for name in trajectories()
                      if (element, size, mesh, nu, name) not in done]
            if not wanted:
                continue
            built = tetmesh.build_specimen(config, bar, edge_length=size, grid_spacing=min(2.5, size), dt=DT,
                                           quadratic=element == "quadratic")
            nodes = int(built.specimen.rest_positions.shape[0])
            for nu, name in wanted:
                started = time.perf_counter()
                try:
                    values = measure(built, trajectories()[name], nu)
                except (RuntimeError, FloatingPointError) as error:  # the solver gave up: recorded, not hidden
                    values = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
                row = {"element": element, "size": size, "mesh": mesh, "nodes": nodes, "poisson_ratio": nu,
                       "trajectory": name, "seconds": round(time.perf_counter() - started, 1), **values}
                rows.append(row)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(rows, indent=1))
                log(f"{element:9s} {size:5.1f} mm mesh {mesh} ({nodes:6d} nodes) nu {nu} {name:18s}: "
                    + (f"log det {row['log_det']:.3f}  se(lam) {row['se_lam']:.5f}  peak F "
                       f"{max(row['peak_wrench'][:3]):.2f}  {row['seconds']:.0f} s" if "log_det" in row
                       else row["error"]))
    return rows


def table(rows: list[dict]) -> dict:
    """Mean and standard deviation over meshes of every quantity, per cell."""
    cells = {}
    for row in rows:
        if "log_det" not in row:
            continue
        key = (row["element"], row["poisson_ratio"], row["trajectory"], row["size"])
        cells.setdefault(key, []).append(row)
    out = {}
    for key, group in cells.items():
        values = {name: np.array([r[name] for r in group]) for name in ("log_det", "se_mu", "se_lam")}
        force = np.array([max(r["peak_wrench"][:3]) for r in group])
        out[key] = {"meshes": len(group), "nodes": int(np.mean([r["nodes"] for r in group])),
                    **{name: float(v.mean()) for name, v in values.items()},
                    **{name + "_sd": float(v.std(ddof=1)) if len(group) > 1 else float("nan")
                       for name, v in values.items()},
                    "peak_force": float(force.mean())}
    return out


def summarize(rows: list[dict]) -> str:
    cells = table(rows)
    lines = []
    groups = sorted({key[:3] for key in cells})
    for element, nu, name in groups:
        sizes = sorted((key[3] for key in cells if key[:3] == (element, nu, name)), reverse=True)
        lines.append(f"{element} tets, nu = {nu}, {name}")
        lines.append(f"  {'size':>6s} {'nodes':>7s} {'log det':>9s} {'sd':>6s} {'se(mu)':>10s} {'se(lam)':>10s} "
                     f"{'peak F':>7s}   change from the coarser size, in units of noise")
        previous = None
        for size in sizes:
            c = cells[(element, nu, name, size)]
            note = ""
            if previous is not None:
                noise = np.sqrt((np.nan_to_num(c["log_det_sd"]) ** 2 + np.nan_to_num(previous["log_det_sd"]) ** 2)
                                / max(c["meshes"], 1))  # standard error of the difference of two means
                change = c["log_det"] - previous["log_det"]
                note = f"{change:+.3f}" + (f"  ({abs(change) / noise:.1f} standard errors)" if noise > 0 else "")
            lines.append(f"  {size:6.1f} {c['nodes']:7d} {c['log_det']:9.3f} {c['log_det_sd']:6.3f} "
                         f"{c['se_mu']:10.3e} {c['se_lam']:10.3e} {c['peak_force']:7.2f}   {note}")
            previous = c
        lines.append("")
    failed = [r for r in rows if "error" in r]
    if failed:
        lines.append(f"{len(failed)} run(s) did not complete:")
        lines += [f"  {r['element']} {r['size']} mm mesh {r['mesh']} nu {r['poisson_ratio']} {r['trajectory']}: "
                  f"{r['error']}" for r in failed]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repeats", type=int, default=3, help="fresh meshes per size")
    parser.add_argument("--summarize", type=Path, default=None, help="print the table of an existing file and stop")
    args = parser.parse_args()
    if args.summarize is not None:
        print(summarize(json.loads(args.summarize.read_text())))
        return
    print(summarize(run(args.out, args.repeats)))


if __name__ == "__main__":
    main()
