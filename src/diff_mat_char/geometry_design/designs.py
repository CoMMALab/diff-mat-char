"""Produce and compare the Thrust 4 designs: one script, every geometry backend.

Every design is made the same way, whatever describes its shape: quadratic tets, an
optimization mesh of 5 mm, equal volume, validation on fresh 2.5 mm meshes deciding what the
shape optimizer retains, and every limit of ``constraints.Limits`` (rig, stretch, nonlocal
stretch, peel, shear, feature size, envelope). A trajectory found on the optimization mesh is
then *repaired*: shrunk in small steps until the design is inside every hard limit on fresh
validation meshes.

    uv run python -m diff_mat_char.geometry_design.designs --bar-trajectory
    uv run python -m diff_mat_char.geometry_design.designs --backend sections --mode shape
    uv run python -m diff_mat_char.geometry_design.designs --backend ffd --mode joint
    uv run python -m diff_mat_char.geometry_design.designs --compare

Designs are saved in ``assets/designs`` as ``t4_<backend>_<mode>.npz`` and ``.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from diff_mat_char.experiment_design import optimize
from diff_mat_char.geometry_design import backend as backends
from diff_mat_char.geometry_design import codesign, ffd, parametric, sdf
from diff_mat_char.geometry_design import optimize_geometry as geometry

DESIGNS = geometry.DESIGNS
BAR_TRAJECTORY = DESIGNS / "t4_bar_trajectory.json"
COMPARISON = DESIGNS / "t4_comparison.json"

#: Short names of the shape backends, as the command line and the file names use them.
BACKENDS = {
    "sections": lambda config: parametric.SectionSpline(config),
    "ffd": lambda config: ffd.FreeFormDeformation(config),
    "neural": lambda config: backends.NeuralSDF(config),
}

#: How every Thrust 4 design is optimized.
OPTIONS = geometry.Options(edge_length=5.0, quadratic=True, equal_volume=True, validation_meshes=3,
                           validation_edge_length=2.5, validation_every=3)


def design_path(backend: str, mode: str) -> Path:
    return DESIGNS / f"t4_{backend}_{mode}.npz"


def repair(backend, design, control, options: geometry.Options = OPTIONS, *, shrink: float = 0.98,
           attempts: int = 10, log=print) -> tuple[np.ndarray, geometry.Validation, int]:
    """``(control, validation, shrinks)``: ``control`` scaled towards rest, ``shrink`` at a time,
    until the design is inside every hard limit on ``options.validation_meshes`` fresh meshes
    of the validation size. A trajectory is found on the coarser optimization mesh, where the
    wrench reads a little high and the peel a little low; this is where it meets the meshes
    that count. Raises if ``attempts`` shrinks are not enough.
    """
    control = np.asarray(control, dtype=np.float64)
    for count in range(attempts + 1):
        found = geometry.validate(backend, design, control, options)
        log(f"  repair: scale {shrink ** count:.3f}: log det {found.mean:.3f} (sd {found.sd:.3f})"
            + ("  inside every limit" if found.feasible else f"  VIOLATES: {'; '.join(found.violations)}"))
        if found.feasible:
            return control, found, count
        control = control * shrink
    raise RuntimeError(f"still outside a limit after {attempts} shrinks: {found.violations}")


def bar_trajectory(options: geometry.Options = OPTIONS, *, evaluations: int = 150, log=print) -> dict:
    """The bar's best trajectory under every limit: found on the optimization mesh from Thrust
    1's trajectory, then repaired on validation meshes."""
    backend = backends.NeuralSDF(sdf.SDFConfig())
    start = optimize.load_controls(optimize.DESIGN_PATH)["optimized"]
    started = time.perf_counter()
    best, first = codesign.trajectory_for(backend, backend.bar(), start, options, evaluations=evaluations, log=log)
    control, found, shrinks = repair(backend, backend.bar(), best.control, options, log=log)
    return {"control": control.tolist(), "optimization_mesh": {"start_log_det": first.log_det, "log_det": best.log_det,
                                                               "usage": best.usage.tolist()},
            "constraints": list(codesign.CONSTRAINT_NAMES), "shrinks": shrinks, "validation": found.record(),
            "seconds": time.perf_counter() - started}


def load_bar_trajectory() -> np.ndarray:
    return np.asarray(json.loads(BAR_TRAJECTORY.read_text())["control"])


def shape_design(name: str, options: geometry.Options = OPTIONS, *, evaluations: int = 40, log=print):
    """The shape of backend ``name`` under the bar's best trajectory. ``(ShapeDesign, record)``.

    Every retained design is saved beside the final file (``..._partial.npz``), and a run that
    finds such a file starts from it: a run that was cut off is continued, not repeated.
    """
    backend = BACKENDS[name](sdf.SDFConfig())
    control = load_bar_trajectory()
    partial = design_path(name, "shape").with_name(f"t4_{name}_shape_partial.npz")
    start, earlier = backend.bar(), []
    if partial.exists():
        start = codesign.load_shape(partial, backend.frame).design
        earlier = json.loads(partial.with_suffix(".json").read_text()).get("history", [])
        log(f"continuing from {partial.name} ({len(earlier)} earlier evaluations)")
    started = time.perf_counter()
    phase = dataclasses.replace(options, evaluations=evaluations, updates=evaluations)

    def checkpoint(design, row, history):
        codesign.save_shape(partial, codesign.ShapeDesign(backend, design, control), {"history": earlier + history})

    result = geometry.optimize_shape(backend, start, control, phase, log=log, checkpoint=checkpoint)
    record = {"mode": "shape", "variables": backend.size, "history": earlier + result.history, "best": result.best,
              "continued": bool(earlier), "validation": result.validation.record(),
              "seconds": time.perf_counter() - started}
    return codesign.ShapeDesign(backend, result.design, control), record


def joint_design(name: str, options: geometry.Options = OPTIONS, *, rounds: int = 1, trajectory_evaluations: int = 100,
                 geometry_evaluations: int = 30, log=print, checkpoint=None):
    """The shape and trajectory of backend ``name`` designed together.

    Starts from that backend's shape design under the bar's best trajectory if it has been
    saved (that run *is* the joint design's first geometry phase), else from the bar; then
    alternates trajectory and geometry phases, ``rounds`` times, ending with a trajectory
    phase, which is repaired on validation meshes.
    """
    backend = BACKENDS[name](sdf.SDFConfig())
    start = codesign.ShapeDesign(backend, backend.bar(), load_bar_trajectory())
    if design_path(name, "shape").exists():
        start = codesign.load_shape(design_path(name, "shape"), backend.frame)
        start = codesign.ShapeDesign(backend, start.design, start.control)
    started = time.perf_counter()
    shape, phases = codesign.codesign_shape(start, options, rounds=rounds, trajectory_evaluations=trajectory_evaluations,
                                            geometry_evaluations=geometry_evaluations, log=log, checkpoint=checkpoint)
    control, found, shrinks = repair(backend, shape.design, shape.control, options, log=log)
    record = {"mode": "joint", "variables": backend.size, "started_from_shape_design": design_path(name, "shape").exists(),
              "phases": phases, "shrinks": shrinks, "validation": found.record(), "seconds": time.perf_counter() - started}
    return codesign.ShapeDesign(backend, shape.design, control), record


def fine_repair(name: str, options: geometry.Options = OPTIONS, *, edge_length: float = 1.8, shrink: float = 0.98,
                attempts: int = 12, log=print):
    """Backend ``name``'s joint design with its trajectory repaired on fresh meshes of the
    finer reporting size.

    The joint runs repair on 2.5 mm meshes. A design can pass there and break a pointwise
    limit at 1.8 mm, where a local collapse at the mount's edge is resolved that the coarser
    mesh does not see (measured for the neural and spline-section joint designs). This is
    the same repair, on the meshes that count; the shape is not touched.
    """
    shape = codesign.load_shape(design_path(name, "joint"), sdf.SDFConfig())
    fine = dataclasses.replace(options, validation_edge_length=edge_length)
    started = time.perf_counter()
    control, found, shrinks = repair(shape.backend, shape.design, shape.control, fine, shrink=shrink,
                                     attempts=attempts, log=log)
    record = {"mode": "joint_fine", "variables": shape.backend.size, "repaired_at": edge_length, "shrink": shrink,
              "shrinks": shrinks, "scale": shrink ** shrinks, "validation": found.record(),
              "seconds": time.perf_counter() - started}
    return codesign.ShapeDesign(shape.backend, shape.design, control), record


def saved_designs() -> dict[str, codesign.ShapeDesign]:
    """Every design this script has saved, and the bar under Thrust 1's and its own best trajectory."""
    config = sdf.SDFConfig()
    bar = backends.NeuralSDF(config)
    out = {"bar, Thrust 1 trajectory": codesign.ShapeDesign(bar, bar.bar(), optimize.load_controls(optimize.DESIGN_PATH)["optimized"])}
    if BAR_TRAJECTORY.exists():
        out["bar, its best trajectory"] = codesign.ShapeDesign(bar, bar.bar(), load_bar_trajectory())
    for name in BACKENDS:
        for mode in ("shape", "joint", "joint_fine"):
            if design_path(name, mode).exists():
                out[f"{name}, {mode}"] = codesign.load_shape(design_path(name, mode), config)
    return out


def compare(options: geometry.Options = OPTIONS, sizes=((2.5, 5), (1.8, 3)), log=print) -> dict:
    """Every saved design on fresh meshes of each size; appends to ``COMPARISON`` as it goes."""
    record = json.loads(COMPARISON.read_text()) if COMPARISON.exists() else {}
    shapes = saved_designs()
    for size, repeats in sizes:
        done = record.setdefault(f"{size:g}", {})
        for name, shape in shapes.items():
            if name in done:
                continue
            done[name] = codesign.compare_shapes({name: shape}, options, edge_length=size, repeats=repeats, log=log)[name]
            done[name]["variables"] = int(shape.backend.size) if "bar" not in name else 0
            COMPARISON.write_text(json.dumps(record, indent=1))
    return record


def table(record: dict) -> str:
    lines = []
    for size, rows in record.items():
        lines.append(f"{size} mm: log det, mean +- sd over fresh meshes; inside every limit")
        reference = rows.get("bar, its best trajectory", {}).get("mean")
        for name, row in rows.items():
            gain = "" if reference is None else f"  ({row['mean'] - reference:+.3f} against the bar's best)"
            lines.append(f"  {name:28s} {row['mean']:.3f} +- {row['sd']:.3f}  {'yes' if row['feasible'] else 'NO '}{gain}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bar-trajectory", action="store_true", help="find the bar's best trajectory and save it")
    parser.add_argument("--backend", choices=sorted(BACKENDS))
    parser.add_argument("--mode", choices=("shape", "joint", "joint_fine"), default="shape",
                        help="joint_fine: the saved joint design, its trajectory repaired on 1.8 mm meshes")
    parser.add_argument("--evaluations", type=int, default=40, help="shape evaluations (shape mode)")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--trajectory-evaluations", type=int, default=100)
    parser.add_argument("--geometry-evaluations", type=int, default=30)
    parser.add_argument("--compare", action="store_true", help="assess every saved design on fresh meshes")
    parser.add_argument("--table", action="store_true", help="print the saved comparison and stop")
    args = parser.parse_args()
    if args.table:
        print(table(json.loads(COMPARISON.read_text())))
    elif args.compare:
        print(table(compare()))
    elif args.bar_trajectory:
        record = bar_trajectory(evaluations=args.trajectory_evaluations)
        BAR_TRAJECTORY.write_text(json.dumps(record, indent=1))
        print(f"wrote {BAR_TRAJECTORY}: validation log det {record['validation']['mean']:.3f}")
    elif args.backend:
        path = design_path(args.backend, args.mode)
        if args.mode == "shape":
            shape, record = shape_design(args.backend, evaluations=args.evaluations)
        elif args.mode == "joint_fine":
            shape, record = fine_repair(args.backend)
        else:
            def checkpoint(current, phases):
                codesign.save_shape(path.with_name(path.stem + "_partial.npz"), current, {"phases": phases})

            shape, record = joint_design(args.backend, rounds=args.rounds,
                                         trajectory_evaluations=args.trajectory_evaluations,
                                         geometry_evaluations=args.geometry_evaluations, checkpoint=checkpoint)
        codesign.save_shape(path, shape, record)
        print(f"wrote {path}: validation log det {record['validation']['mean']:.3f} "
              f"(sd {record['validation']['sd']:.3f}), {record['seconds'] / 60:.0f} min")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
