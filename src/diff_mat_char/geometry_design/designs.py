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
import re
import time
from pathlib import Path

import numpy as np

from diff_mat_char.experiment_design import optimize
from diff_mat_char.geometry_design import backend as backends
from diff_mat_char.geometry_design import codesign, constraints, ffd, parametric, sdf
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

#: How every design is assessed, and how the Thrust 4 designs (``t4_...``) were optimized: the
#: shape phase charged for the safety measures with no gradient behind the charge.
OPTIONS = geometry.Options(edge_length=5.0, quadratic=True, equal_volume=True, validation_meshes=3,
                           validation_edge_length=2.5, validation_every=3, safety_gradient=False,
                           limits=constraints.BONDED, stretch_target=1.45)


#: How designs are optimized since Thrust 5: the same, with the shape phase steered by the
#: gradient of the safety measures (``optimize_geometry.Options.safety_gradient``, now the
#: optimizer's default). ``t5_...`` were made so inside the lattice's earlier range (6 mm);
#: ``t6_...`` inside the range widened at the close of Thrust 5 (``WIDE``).
STEERED = dataclasses.replace(OPTIONS, safety_gradient=True)
#: Tag of the designs made in the widened free-form-deformation range.
WIDE = "t6"
#: Tag of the designs made with the bond treated as rigid (no peel or shear limit) and the
#: stretch limit at 2.5 (the user's decisions, 2026-12-24), and how
#: they are optimized and assessed. The bar's best trajectory is found again under the same
#: limits (``t7_bar_trajectory.json``): a design is compared with the bar under equal rules.
RIGID = "t7"
RIGID_OPTIONS = dataclasses.replace(STEERED, limits=constraints.RIGID,
                                    stretch_target=geometry.Options().stretch_target)
RIGID_SUFFIX = ", rigid bond"
#: Tag of the designs made under the compression limit of Thrust 6 (the user's decision,
#: 2026-12-27: 0.65 on the averaged smallest principal stretch) on top of the rigid-bond rules,
#: and how they are optimized and assessed. The bar under these rules is the rigid-bond bar: its
#: best trajectory is inside the compression limit on every mesh on record.
COMPRESSION = "t8"
COMPRESSION_OPTIONS = dataclasses.replace(RIGID_OPTIONS, limits=constraints.LIMITS)
COMPRESSION_SUFFIX = ", compression limit"


def options_of(name: str, default: geometry.Options | None = None) -> geometry.Options:
    """The rules a saved design was made under, from its name."""
    if name.endswith(COMPRESSION_SUFFIX):
        return COMPRESSION_OPTIONS
    if name.endswith(RIGID_SUFFIX):
        return RIGID_OPTIONS
    return OPTIONS if default is None else default
#: Modes of the steered designs: the shape under the bar's best trajectory from the bar, the
#: joint design from the bar, and the joint design continued from the primary candidate.
STEERED_MODES = ("shape", "joint", "joint_continued")


def design_path(backend: str, mode: str, tag: str = "t4") -> Path:
    return DESIGNS / f"{tag}_{backend}_{mode}.npz"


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


def bar_trajectory(options: geometry.Options = OPTIONS, *, evaluations: int = 150, start=None, log=print) -> dict:
    """The bar's best trajectory under every limit: found on the optimization mesh from Thrust
    1's trajectory (or from ``start``), then repaired on validation meshes."""
    backend = backends.NeuralSDF(sdf.SDFConfig())
    if start is None:
        start = optimize.load_controls(optimize.DESIGN_PATH)["optimized"]
    started = time.perf_counter()
    best, first = codesign.trajectory_for(backend, backend.bar(), start, options, evaluations=evaluations, log=log)
    control, found, shrinks = repair(backend, backend.bar(), best.control, options, log=log)
    return {"control": control.tolist(), "optimization_mesh": {"start_log_det": first.log_det, "log_det": best.log_det,
                                                               "usage": best.usage.tolist()},
            "constraints": list(codesign.CONSTRAINT_NAMES), "shrinks": shrinks, "validation": found.record(),
            "seconds": time.perf_counter() - started}


def bar_trajectory_path(tag: str = "t4", continued: bool = False) -> Path:
    """``continued``: the search under the rigid-bond rules started from the earlier best
    trajectory (which those looser rules also admit), not from Thrust 1's."""
    if continued:
        return DESIGNS / f"{RIGID}_bar_trajectory_continued.json"
    return DESIGNS / f"{RIGID}_bar_trajectory.json" if tag == RIGID else BAR_TRAJECTORY


def load_bar_trajectory(tag: str = "t4") -> np.ndarray:
    return np.asarray(json.loads(bar_trajectory_path(tag).read_text())["control"])


def shape_design(name: str, options: geometry.Options = OPTIONS, *, evaluations: int = 40, log=print, tag: str = "t4"):
    """The shape of backend ``name`` under the bar's best trajectory. ``(ShapeDesign, record)``.

    Every retained design is saved beside the final file (``..._partial.npz``), and a run that
    finds such a file starts from it: a run that was cut off is continued, not repeated.
    """
    backend = BACKENDS[name](sdf.SDFConfig())
    control = load_bar_trajectory(tag)
    partial = design_path(name, "shape", tag).with_name(f"{tag}_{name}_shape_partial.npz")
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
                 geometry_evaluations: int = 30, log=print, checkpoint=None, tag: str = "t4"):
    """The shape and trajectory of backend ``name`` designed together.

    Starts from that backend's shape design under the bar's best trajectory if it has been
    saved (that run *is* the joint design's first geometry phase), else from the bar; then
    alternates trajectory and geometry phases, ``rounds`` times, ending with a trajectory
    phase, which is repaired on validation meshes.
    """
    backend = BACKENDS[name](sdf.SDFConfig())
    start = codesign.ShapeDesign(backend, backend.bar(), load_bar_trajectory(tag))
    if design_path(name, "shape", tag).exists():
        start = codesign.load_shape(design_path(name, "shape", tag), backend.frame)
        start = codesign.ShapeDesign(backend, start.design, start.control)
    started = time.perf_counter()
    shape, phases = codesign.codesign_shape(start, options, rounds=rounds, trajectory_evaluations=trajectory_evaluations,
                                            geometry_evaluations=geometry_evaluations, log=log, checkpoint=checkpoint)
    control, found, shrinks = repair(backend, shape.design, shape.control, options, log=log)
    record = {"mode": "joint", "variables": backend.size, "started_from_shape_design": design_path(name, "shape", tag).exists(),
              "phases": phases, "shrinks": shrinks, "validation": found.record(), "seconds": time.perf_counter() - started}
    return codesign.ShapeDesign(backend, shape.design, control), record


def continued_design(options: geometry.Options = STEERED, *, trajectory_evaluations: int = 100,
                     geometry_evaluations: int = 30, log=print, checkpoint=None, start_scale: float = 1.0):
    """The primary candidate continued: a geometry phase from its shape under its own trajectory,
    then a trajectory phase, repaired on validation meshes. ``(ShapeDesign, record)``."""
    backend_name, mode = (part.strip() for part in PRIMARY.split(","))
    start = codesign.load_shape(design_path(backend_name, mode), sdf.SDFConfig())
    if start_scale != 1.0:  # e.g. to start inside a limit the primary candidate was not made under
        start = codesign.ShapeDesign(start.backend, start.design, start_scale * start.control)
    started = time.perf_counter()
    shape, phases = codesign.codesign_shape(start, options, rounds=1, trajectory_evaluations=trajectory_evaluations,
                                            geometry_evaluations=geometry_evaluations, geometry_first=True, log=log,
                                            checkpoint=checkpoint)
    control, found, shrinks = repair(shape.backend, shape.design, shape.control, options, log=log)
    record = {"mode": "joint_continued", "variables": shape.backend.size, "continued_from": PRIMARY, "phases": phases,
              "start_scale": start_scale,
              "shrinks": shrinks, "validation": found.record(), "seconds": time.perf_counter() - started}
    return codesign.ShapeDesign(shape.backend, shape.design, control), record


def fine_repair(name: str, options: geometry.Options = OPTIONS, *, edge_length: float = 1.8, shrink: float = 0.98,
                attempts: int = 12, log=print, tag: str = "t4", start_scale: float = 1.0, source: str | None = None,
                mode: str = "joint"):
    """Backend ``name``'s joint design with its trajectory repaired on fresh meshes of the
    finer reporting size.

    The joint runs repair on 2.5 mm meshes. A design can pass there and break a pointwise
    limit at 1.8 mm, where a local collapse at the mount's edge is resolved that the coarser
    mesh does not see (measured for the neural and spline-section joint designs). This is
    the same repair, on the meshes that count; the shape is not touched.
    """
    # ``source``: the tag of the joint design to repair, when it was made under other rules than ``tag``'s.
    shape = codesign.load_shape(design_path(name, mode, source or tag), sdf.SDFConfig())
    fine = dataclasses.replace(options, validation_edge_length=edge_length)
    started = time.perf_counter()
    control, found, shrinks = repair(shape.backend, shape.design, start_scale * shape.control, fine, shrink=shrink,
                                     attempts=attempts, log=log)
    record = {"mode": f"{mode}_fine", "variables": shape.backend.size, "repaired_at": edge_length, "shrink": shrink,
              "shrinks": shrinks, "start_scale": start_scale, "scale": start_scale * shrink ** shrinks,
              "source": source or tag,
              "validation": found.record(),
              "seconds": time.perf_counter() - started}
    return codesign.ShapeDesign(shape.backend, shape.design, control), record


#: The density designs' solids: the field each is cut from. ``joint_repaired`` is the joint
#: field's solid again with its trajectory shrunk further: the first repair passed on its three
#: meshes at full scale and the fresh meshes of the comparison then read over the stretch limit.
TOPOLOGY_MODES = {"shape": "t4_topology", "joint": "t4_topology_joint", "joint_repaired": "t4_topology_joint"}


def solid_path(mode: str) -> Path:
    name = "t4_topology_joint_repaired" if mode == "joint_repaired" else TOPOLOGY_MODES[mode]
    return DESIGNS / f"{name}_solid.npz"


def _field_seconds(source: Path) -> float | None:
    """What optimizing a saved density field cost, with the field it started from."""
    saved = json.loads(source.with_suffix(".json").read_text())
    seconds = saved.get("seconds") or (saved["history"][-1]["seconds"] if saved.get("history") else None)
    if seconds is not None and saved.get("started_from"):
        seconds += _field_seconds(Path(saved["started_from"])) or 0.0
    return seconds


def topology_solid(mode: str = "shape", options: geometry.Options = OPTIONS, *, edge_length: float = 1.8,
                   start_scale: float = 1.0, shrink: float = 0.98, log=print) -> dict:
    """Reconstruct the solid of a saved density design and repair its trajectory on fine meshes.

    The density design (``topology.py``) is a field; this is the design that counts: the solid at
    the threshold that gives it the bar's volume, with the trajectory the field was optimized
    under shrunk, if need be, until the solid is inside every hard limit on three fresh meshes of
    ``edge_length``. Saved beside the field as ``..._solid.npz``.
    """
    from diff_mat_char.geometry_design import density, solid

    source = DESIGNS / f"{TOPOLOGY_MODES[mode]}.npz"
    saved = np.load(source)
    field = json.loads(source.with_suffix(".json").read_text())
    mesh = density.background(sdf.SDFConfig(), float(saved["spacing"]))
    started = time.perf_counter()
    built = solid.reconstruct(mesh, saved["rho"])
    backend = solid.SolidBackend(built)
    report = backend.report()
    log(f"  solid of {source.name}: threshold {built.threshold:.4f}, volume {100 * built.volume_fraction:.2f}% of the bar's, "
        f"{report.bodies} piece(s), thinnest feature {report.minimum_feature:.2f} mm"
        + ("" if not report.violations(options.hard_limits) else f"  VIOLATES: {'; '.join(report.violations(options.hard_limits))}"))
    fine = dataclasses.replace(options, validation_edge_length=edge_length)
    record = {"mode": mode, "variables": built.variables, "threshold": built.threshold,
              "geometry": dataclasses.asdict(report), "geometry_violations": report.violations(options.hard_limits),
              "log_det_density_model": field["log_det_density_model"], "grey_fraction": field["grey_fraction"],
              "field_seconds": _field_seconds(source)}
    try:
        control, found, shrinks = repair(backend, backend.bar(), start_scale * np.asarray(field["control"]), fine,
                                         shrink=shrink, attempts=12, log=log)
        record.update(repaired_at=edge_length, shrinks=shrinks, scale=start_scale * shrink ** shrinks,
                      validation=found.record())
    except RuntimeError as error:  # the solid breaks a limit at every scale tried: that is the result
        control = np.asarray(field["control"])
        record.update(repaired_at=edge_length, repair_failed=str(error))
    record["seconds"] = time.perf_counter() - started
    solid.save(solid_path(mode), built, control, record)
    return record


def bar_solid() -> "codesign.ShapeDesign":
    """A control for the reconstruction: the bar's own density field put through it, under the
    bar's best trajectory. What it reads beside the bar says what reconstructing costs."""
    from diff_mat_char.geometry_design import density, solid

    mesh = density.background(sdf.SDFConfig(), 5.0)
    return codesign.ShapeDesign(solid.SolidBackend(solid.reconstruct(mesh, density.bar_density(mesh))), np.zeros(0),
                                load_bar_trajectory())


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
    for name in BACKENDS:
        for mode in STEERED_MODES:
            if design_path(name, mode, "t5").exists():
                out[f"{name}, {mode}, steered"] = codesign.load_shape(design_path(name, mode, "t5"), config)
        for mode in (*STEERED_MODES, "joint_fine", "joint_continued_fine"):
            if design_path(name, mode, WIDE).exists():
                out[f"{name}, {mode}, wide range"] = codesign.load_shape(design_path(name, mode, WIDE), config)
            if design_path(name, mode, RIGID).exists():
                out[f"{name}, {mode}{RIGID_SUFFIX}"] = codesign.load_shape(design_path(name, mode, RIGID), config)
            if design_path(name, mode, COMPRESSION).exists():
                out[f"{name}, {mode}{COMPRESSION_SUFFIX}"] = codesign.load_shape(design_path(name, mode, COMPRESSION), config)
    if bar_trajectory_path(RIGID).exists():
        out[f"bar, its best trajectory{RIGID_SUFFIX}"] = codesign.ShapeDesign(bar, bar.bar(), load_bar_trajectory(RIGID))
    if bar_trajectory_path(continued=True).exists():
        control = np.asarray(json.loads(bar_trajectory_path(continued=True).read_text())["control"])
        out[f"bar, its best trajectory, continued{RIGID_SUFFIX}"] = codesign.ShapeDesign(bar, bar.bar(), control)
    if any(solid_path(mode).exists() for mode in TOPOLOGY_MODES):
        from diff_mat_char.geometry_design import solid

        out["bar, reconstructed (control)"] = bar_solid()
        for mode in TOPOLOGY_MODES:
            if solid_path(mode).exists():
                built, control = solid.load(solid_path(mode), config)
                out[f"topology, {mode}"] = codesign.ShapeDesign(solid.SolidBackend(built), np.zeros(0), control)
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


#: The primary geometry-design candidate, by its name in the comparison, and the design it is
#: measured against. Later designs are compared with it by name.
PRIMARY = "ffd, joint"
REFERENCE = "bar, its best trajectory"


def summarize(rows: list[dict]) -> dict:
    """Mean, scatter and feasibility of a list of per-mesh rows, as ``compare_shapes`` gives them."""
    values = np.array([row["log_det"] for row in rows])
    return {"meshes": rows, "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if len(rows) > 1 else float("nan"),
            "low": float(values.min()), "high": float(values.max()),
            "feasible": all(not row["violations"] for row in rows)}


def extend(names=(PRIMARY, REFERENCE), size: float = 1.8, meshes: int = 6, options: geometry.Options = OPTIONS,
           log=print) -> dict:
    """Add fresh meshes of ``size`` to the saved comparison until each design in ``names`` has
    ``meshes`` of them. Earlier meshes are kept: the row's mean and scatter are over all."""
    record = json.loads(COMPARISON.read_text())
    shapes = saved_designs()
    done = record.setdefault(f"{size:g}", {})
    for name in names:
        while len(done.get(name, {}).get("meshes", [])) < meshes:
            earlier = done.get(name, {})
            judged = options_of(name, options)
            new = codesign.compare_shapes({name: shapes[name]}, judged, edge_length=size, repeats=1, log=log)[name]
            done[name] = {**earlier, **summarize(earlier.get("meshes", []) + new["meshes"])}
            done[name].setdefault("variables", int(shapes[name].backend.size) if "bar" not in name else 0)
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


ABLATION = Path("docs/figures/thrust4_ablation.json")

#: The ablation's rows: the label in the table, the design's name in the comparison, and the file
#: that holds its optimization record (for the cost).
ABLATION_ROWS = (
    ("bar, Thrust 1's trajectory", "bar, Thrust 1 trajectory", None),
    ("bar, its best trajectory", "bar, its best trajectory", "t4_bar_trajectory.json"),
    ("bar, reconstructed (control)", "bar, reconstructed (control)", None),
    ("spline sections, joint", "sections, joint", "t4_sections_joint.json"),
    ("free-form deformation, joint", "ffd, joint", "t4_ffd_joint.json"),
    ("free-form deformation, joint, re-run with the safety gradient", "ffd, joint, steered", "t5_ffd_joint.json"),
    ("free-form deformation, joint, the primary candidate continued", "ffd, joint_continued, steered",
     "t5_ffd_joint_continued.json"),
    ("free-form deformation, joint, widened range", "ffd, joint, wide range", "t6_ffd_joint.json"),
    ("free-form deformation, joint, the primary candidate continued, widened range", "ffd, joint_continued, wide range",
     "t6_ffd_joint_continued.json"),
    ("bar, its best trajectory, rigid bond and stretch 2.5 (search from Thrust 1's trajectory)",
     "bar, its best trajectory, rigid bond", "t7_bar_trajectory.json"),
    ("bar, its best trajectory, rigid bond and stretch 2.5 (search from the earlier best)",
     "bar, its best trajectory, continued, rigid bond", "t7_bar_trajectory_continued.json"),
    ("free-form deformation, joint, rigid bond and stretch 2.5", "ffd, joint, rigid bond", "t7_ffd_joint.json"),
    ("free-form deformation, joint, rigid bond and stretch 2.5, trajectory shrunk", "ffd, joint_fine, rigid bond",
     "t7_ffd_joint_fine.json"),
    ("neural SDF, joint (abandoned)", "neural, joint", "t4_neural_joint.json"),
    ("topology solid, fixed trajectory", "topology, shape", "t4_topology_solid.json"),
    ("topology solid, joint", "topology, joint", "t4_topology_joint_solid.json"),
    ("topology solid, joint, trajectory shrunk", "topology, joint_repaired", "t4_topology_joint_repaired_solid.json"),
)


def _worst(violations) -> list[str]:
    """One entry per kind of violation, with the largest value any mesh showed."""
    worst: dict[str, tuple[float, str]] = {}
    for text in violations:
        found = re.match(r"(.*?) (?:at )?([0-9.]+)", text)
        label, value = (found.group(1), found.group(2)) if found else (text, "0")
        if label not in worst or float(value) > worst[label][0]:
            worst[label] = (float(value), f"{label} {value}" if found else text)
    return sorted(entry for _, entry in worst.values())


def ablation(record: dict | None = None) -> dict:
    """The ablation table from the saved comparison: one row per design that was compared, at both
    mesh sizes, with its design-variable count and what its optimization cost."""
    record = json.loads(COMPARISON.read_text()) if record is None else record
    sizes = list(record)
    reference = {size: record[size].get("bar, its best trajectory", {}).get("mean") for size in sizes}
    rows = []
    for label, name, source in ABLATION_ROWS:
        if not any(name in record[size] for size in sizes):
            continue
        row = {"design": label, "variables": None, "minutes": None, "sizes": {}}
        if source is not None and (DESIGNS / source).exists():
            saved = json.loads((DESIGNS / source).read_text())
            seconds = saved.get("seconds") or 0.0
            # A reconstructed solid's cost is the field's optimization plus its own repair.
            if saved.get("backend") == "topology solid":
                seconds += _field_seconds(DESIGNS / f"{TOPOLOGY_MODES[saved['mode']]}.npz") or 0.0
            row["minutes"] = seconds / 60.0 if seconds else None
        for size in sizes:
            found = record[size].get(name)
            if found is None:
                continue
            row["variables"] = found.get("variables", row["variables"])
            row["sizes"][size] = {
                "mean": found["mean"], "sd": found["sd"], "meshes": len(found["meshes"]), "feasible": found["feasible"],
                "gain": None if reference[size] is None else found["mean"] - reference[size],
                "violations": _worst(v for mesh in found["meshes"] for v in mesh["violations"]),
            }
        rows.append(row)
    return {"sizes": sizes, "reference": "bar, its best trajectory", "rows": rows}


def ablation_table(result: dict) -> str:
    sizes = result["sizes"]
    head = "| design | variables | cost, min | " + " | ".join(f"{size} mm: log det (gain) | inside every limit" for size in sizes) + " |"
    lines = [head, "|" + "---|" * (3 + 2 * len(sizes))]
    for row in result["rows"]:
        cells = [row["design"], "-" if not row["variables"] else str(row["variables"]),
                 "-" if row["minutes"] is None else f"{row['minutes']:.0f}"]
        for size in sizes:
            found = row["sizes"].get(size)
            if found is None:
                cells += ["-", "-"]
                continue
            gain = "" if found["gain"] is None else f" ({found['gain']:+.2f})"
            cells.append(f"{found['mean']:.3f} +- {found['sd']:.3f}{gain}")
            cells.append("yes" if found["feasible"] else "NO: " + "; ".join(found["violations"]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bar-trajectory", action="store_true", help="find the bar's best trajectory and save it")
    parser.add_argument("--backend", choices=sorted(BACKENDS))
    parser.add_argument("--mode", choices=("shape", "joint", "joint_fine", "joint_continued", "joint_continued_fine"),
                        default="shape",
                        help="joint_fine: the saved joint design, its trajectory repaired on 1.8 mm meshes; "
                             "joint_continued (with --steered): the primary candidate continued")
    parser.add_argument("--steered", action="store_true",
                        help="steer the shape phase by the gradient of the safety measures; saved as t5_...")
    parser.add_argument("--tag", help="prefix of the saved files (default: t5 with --steered, else t4); "
                                      f"{WIDE} is the widened free-form-deformation range")
    parser.add_argument("--start-scale", type=float, default=1.0,
                        help="joint_fine: scale the saved trajectory by this before the first check")
    parser.add_argument("--from-tag", help="joint_fine: the tag of the joint design to repair (default: --tag)")
    parser.add_argument("--names", nargs="*", help="designs for --extend, as the comparison names them")
    parser.add_argument("--evaluations", type=int, default=40, help="shape evaluations (shape mode)")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--trajectory-evaluations", type=int, default=100)
    parser.add_argument("--from-best", action="store_true",
                        help="with --bar-trajectory --tag t7: start from the earlier best trajectory")
    parser.add_argument("--geometry-evaluations", type=int, default=30)
    parser.add_argument("--compare", action="store_true", help="assess every saved design on fresh meshes")
    parser.add_argument("--extend", type=int, metavar="MESHES",
                        help="add fresh meshes to the comparison until the primary candidate and the bar have this many")
    parser.add_argument("--size", type=float, default=1.8, help="mesh size for --extend, mm")
    parser.add_argument("--table", action="store_true", help="print the saved comparison and stop")
    parser.add_argument("--topology-solid", choices=sorted(TOPOLOGY_MODES),
                        help="reconstruct the solid of a saved density design and repair its trajectory at 1.8 mm")
    parser.add_argument("--ablation", action="store_true", help="write and print the ablation table from the comparison")
    args = parser.parse_args()
    if args.ablation:
        result = ablation()
        ABLATION.write_text(json.dumps(result, indent=1))
        print(ablation_table(result))
    elif args.topology_solid:
        repaired = args.topology_solid == "joint_repaired"
        record = topology_solid(args.topology_solid, start_scale=0.96 if repaired else 1.0,
                                shrink=0.96 if repaired else 0.98)
        print(f"wrote {solid_path(args.topology_solid)}: "
              + (f"log det {record['validation']['mean']:.3f} (sd {record['validation']['sd']:.3f}) at "
                 f"{record['repaired_at']:g} mm, scale {record['scale']:.3f}" if "validation" in record
                 else f"NOT inside the limits: {record['repair_failed']}")
              + f"; the density model read {record['log_det_density_model']:.3f}")
    elif args.extend:
        print(table(extend(args.names or (PRIMARY, REFERENCE), size=args.size, meshes=args.extend)))
    elif args.table:
        print(table(json.loads(COMPARISON.read_text())))
    elif args.compare:
        print(table(compare()))
    elif args.bar_trajectory:
        rigid = args.tag == RIGID
        continued = rigid and args.from_best
        record = bar_trajectory(RIGID_OPTIONS if rigid else OPTIONS, evaluations=args.trajectory_evaluations,
                                start=load_bar_trajectory() if continued else None)
        path = bar_trajectory_path(args.tag or "t4", continued)
        path.write_text(json.dumps(record, indent=1))
        print(f"wrote {path}: validation log det {record['validation']['mean']:.3f}")
    elif args.backend:
        tag, options = ("t5", STEERED) if args.steered else ("t4", OPTIONS)
        tag = args.tag or tag
        if tag == RIGID:
            options = RIGID_OPTIONS
        if tag == COMPRESSION:
            options = COMPRESSION_OPTIONS
        path = design_path(args.backend, args.mode, tag)

        def checkpoint(current, phases):
            codesign.save_shape(path.with_name(path.stem + "_partial.npz"), current, {"phases": phases})

        if args.mode == "shape":
            shape, record = shape_design(args.backend, options, evaluations=args.evaluations, tag=tag)
        elif args.mode in ("joint_fine", "joint_continued_fine"):
            shape, record = fine_repair(args.backend, options, tag=tag, start_scale=args.start_scale,
                                        source=args.from_tag, mode=args.mode[: -len("_fine")])
        elif args.mode == "joint_continued":
            if not (args.steered or tag == COMPRESSION) or f"{args.backend}, joint" != PRIMARY:
                parser.error("joint_continued continues the primary candidate: --backend ffd --steered (or --tag t8)")
            shape, record = continued_design(options, trajectory_evaluations=args.trajectory_evaluations,
                                             geometry_evaluations=args.geometry_evaluations, checkpoint=checkpoint,
                                             start_scale=args.start_scale)
        else:
            shape, record = joint_design(args.backend, options, rounds=args.rounds,
                                         trajectory_evaluations=args.trajectory_evaluations,
                                         geometry_evaluations=args.geometry_evaluations, checkpoint=checkpoint, tag=tag)
        record["safety_gradient"] = bool(options.safety_gradient)
        codesign.save_shape(path, shape, record)
        print(f"wrote {path}: validation log det {record['validation']['mean']:.3f} "
              f"(sd {record['validation']['sd']:.3f}), {record['seconds'] / 60:.0f} min")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
