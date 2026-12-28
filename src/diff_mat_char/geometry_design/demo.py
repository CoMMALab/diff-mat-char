"""The demonstration: which designed specimens tell more about the material than the bar?

    uv run python -m diff_mat_char.geometry_design.demo [--meshes 2] [--edge-length 2.5] [--out DIR]

Runs the committed designs of every geometry backend (``assets/designs/t4_*``) the way every
number in the README was measured: each design is meshed afresh with quadratic tetrahedra at the
working size (2.5 mm), its trajectory is simulated, and it is put through the same controls.

For every design, PASS or FAIL per control, on every mesh:

* ``volume``: the bar's volume to within 0.5%;
* ``mounts``: the two bonded faces and the zones behind them are the bar's;
* ``geometry``: one connected body joining the faces, inside the envelope, no feature under 4 mm;
* ``rig``: the six wrench components, speed and acceleration inside the rig's limits;
* ``stretch``: largest principal stretch of the designable part at most 1.5;
* ``safety``: the averaged stretch, and peel and shear on the bonded faces, inside their limits.

The "rigid bond" rows are judged under the rules they were made under (``designs.RIGID_OPTIONS``,
the user's decisions of 2026-12-24): stretch at most 2.5, pointwise and averaged, and no limit on
peel or shear, which are still measured and reported.

Then the claims, each PASS or FAIL on this run's meshes. A design *beats* another here when it
passes every control on every mesh, is inside every limit on every mesh of the committed
comparison (both sizes), and its lowest ``log det`` over its meshes clears the other's
highest by twice the mesh scatter on record for the two designs (the larger standard deviation
over fresh meshes in ``assets/designs/t4_comparison.json`` at this mesh size).

The numbers move by a few hundredths from run to run (the mesher is not reproducible); the
record over more meshes and at 1.8 mm is ``assets/designs/t4_comparison.json``, printed beside
each design. A FAIL is not a broken script: the density design is expected to FAIL its claim,
and the neural SDF joint design fails the stretch control at 1.8 mm (``--edge-length 1.8``).

Writes ``geometry_design_demo.json``. Needs a CUDA GPU with the newton_mk libraries built and
the fTetWild binary (see the README). About 2 minutes per design and mesh at 2.5 mm, so about
half an hour with the defaults (68 minutes on a GPU shared with another job); ``--meshes 1``
halves it but leaves the claims to single meshes.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from diff_mat_char.experiment_design import optimize
from diff_mat_char.geometry_design import designs
from diff_mat_char.geometry_design import optimize_geometry as geometry

DEFAULT_OUT = Path("runs") / "geometry_design_demo"

#: The primary candidate's measured manufacturability controls, written by ``manufacture.py``.
PRIMARY_REPORT = designs.DESIGNS / "primary_candidate.report.json"

BAR_T1, BAR_BEST, CONTROL = "bar, Thrust 1 trajectory", "bar, its best trajectory", "bar, reconstructed (control)"

#: The designs the demonstration runs, as ``designs.saved_designs`` names them, and what to call
#: them. Shape-only designs are left out by default (``--all`` adds them).
#: The bar under the rules of the rigid-bond designs (``designs.RIGID_OPTIONS``): its trajectory
#: search started from the earlier best trajectory, which those looser rules also admit.
BAR_RIGID = "bar, its best trajectory, continued, rigid bond"
ROWS = (
    (BAR_T1, "bar, Thrust 1's trajectory"),
    (BAR_BEST, "bar, its best trajectory"),
    ("sections, shape", "spline sections, shape only"),
    ("ffd, shape", "free-form deformation, shape only"),
    ("neural, shape", "neural SDF, shape only"),
    ("sections, joint", "spline sections, joint"),
    ("ffd, joint", "free-form deformation, joint (primary candidate)"),
    ("ffd, shape, steered", "free-form deformation, shape only, re-run with the safety gradient"),
    ("ffd, joint, steered", "free-form deformation, joint, re-run with the safety gradient"),
    ("ffd, joint_continued, steered", "free-form deformation, joint, the primary candidate continued"),
    ("ffd, shape, wide range", "free-form deformation, shape only, widened range"),
    ("ffd, joint, wide range", "free-form deformation, joint, widened range"),
    ("ffd, joint_continued, wide range", "free-form deformation, joint, the primary candidate continued, widened range"),
    (BAR_RIGID, "bar, its best trajectory, rigid bond and stretch 2.5"),
    ("ffd, joint, rigid bond", "free-form deformation, joint, rigid bond and stretch 2.5"),
    ("ffd, joint_fine, rigid bond", "free-form deformation, joint, rigid bond and stretch 2.5, trajectory shrunk"),
    ("neural, joint", "neural SDF, joint (abandoned)"),
    (CONTROL, "bar, reconstructed from its density field (control)"),
    ("topology, shape", "density, shape only, as a solid"),
    ("topology, joint", "density, joint, as a solid"),
    ("topology, joint_repaired", "density, joint, as a solid, trajectory shrunk"),
)
SHAPE_ONLY = ("sections, shape", "ffd, shape", "neural, shape", "ffd, shape, steered", "ffd, shape, wide range")
CONTROLS = ("volume", "mounts", "geometry", "rig", "stretch", "safety")


def controls(result: geometry.Assessment, options: geometry.Options) -> dict[str, bool]:
    """The six controls of one assessment (one design on one mesh)."""
    limits, report, safe = options.hard_limits, result.geometry, result.safety
    return {
        "volume": abs(report.volume_fraction - 1.0) <= options.volume_tolerance,
        "mounts": report.mount_change <= 1.0e-9,
        "geometry": (report.bodies == 1 and report.joins_faces and report.envelope_margin >= 0.0
                     and report.minimum_feature >= limits.minimum_feature),
        "rig": bool(np.all(result.usage <= 1.0)),
        "stretch": result.stretch <= limits.max_stretch,
        "safety": (safe.stretch <= limits.max_nonlocal_stretch and safe.peel <= limits.max_peel
                   and safe.shear <= limits.max_shear and safe.compression >= limits.min_nonlocal_compression),
    }


def run(meshes: int = 2, edge_length: float = 2.5, *, shape_only: bool = False, only=None, log=print) -> dict:
    """Every committed design on ``meshes`` fresh meshes of ``edge_length``."""
    saved = designs.saved_designs()
    comparison = json.loads(designs.COMPARISON.read_text()) if designs.COMPARISON.exists() else {}
    record = comparison.get(f"{edge_length:g}", {})
    out = {"edge_length": edge_length, "meshes": meshes, "designs": {}}
    for name, label in ROWS:
        if name not in saved or (only and name not in only) or (name in SHAPE_ONLY and not shape_only and not only):
            continue
        shape, rows = saved[name], []
        # A design is judged under the rules it was made under.
        options = designs.RIGID_OPTIONS if name.endswith(designs.RIGID_SUFFIX) else designs.OPTIONS
        for index in range(meshes):
            started = time.perf_counter()
            result = geometry.assess_design(shape.backend, shape.design, shape.control, options, edge_length=edge_length)
            passed = controls(result, options)
            rows.append({
                "log_det": float(result.log_det), "controls": passed, "violations": result.violations,
                "volume": float(result.geometry.volume_fraction), "stretch": float(result.stretch),
                "usage": dict(zip(optimize.CONSTRAINT_NAMES, np.asarray(result.usage, dtype=float).tolist())),
                "safety": result.safety.record(), "vertices": int(result.vertices),
                "standard_errors": np.sqrt(np.diag(np.linalg.inv(result.information))).tolist(),
                "seconds": time.perf_counter() - started})
            log(f"  {label:52s} mesh {index}: log det {result.log_det:.3f}  "
                + "  ".join(f"{key} {'PASS' if passed[key] else 'FAIL'}" for key in CONTROLS)
                + ("" if not result.violations else f"   [{'; '.join(result.violations)}]"))
        values = np.array([row["log_det"] for row in rows])
        found = record.get(name)
        out["designs"][name] = {
            "label": label, "variables": 0 if name.startswith("bar") else int(shape.backend.size), "rows": rows,
            "mean": float(values.mean()), "low": float(values.min()), "high": float(values.max()),
            "sd": float(values.std(ddof=1)) if meshes > 1 else None,
            "controls": {key: all(row["controls"][key] for row in rows) for key in CONTROLS},
            "recorded": None if found is None else {"mean": found["mean"], "sd": found["sd"], "meshes": len(found["meshes"]),
                                                    "feasible": found["feasible"]},
            # Whether the committed comparison has this design inside every limit on every mesh,
            # at every mesh size it was run at (``None``: not in the comparison).
            "recorded_inside": (all(rows[name]["feasible"] for rows in comparison.values() if name in rows)
                                if any(name in rows for rows in comparison.values()) else None)}
    return out


def beats(results: dict, name: str, other: str) -> bool | None:
    """Whether design ``name`` beats ``other`` on this run (``None`` if either was not run).

    It must pass every control on every mesh of this run, be inside every limit on every mesh of
    the committed comparison at every size (a design on a limit passes on some meshes and not
    on others: two meshes here do not overrule eight there), and its lowest ``log det`` must
    clear the other's highest by twice the larger of the two designs' recorded mesh scatter (the
    standard deviation over fresh meshes in the committed comparison at this size; zero where
    there is no record).
    """
    found = results["designs"]
    if name not in found or other not in found:
        return None
    scatter = max((found[n]["recorded"] or {}).get("sd") or 0.0 for n in (name, other))
    inside = all(found[name]["controls"].values()) and found[name].get("recorded_inside") is not False
    return inside and found[name]["low"] - found[other]["high"] > 2.0 * scatter


def claims(results: dict) -> list[tuple[str, bool, str]]:
    """``(claim, holds, numbers)`` for every claim whose designs were run."""
    found = results["designs"]

    def numbers(*names):
        return "; ".join(f"{found[n]['label']} {found[n]['low']:.3f} to {found[n]['high']:.3f}"
                         + ("" if all(found[n]["controls"].values()) else " (FAILS a control)")
                         + (" (outside a limit on record)" if found[n].get("recorded_inside") is False else "")
                         for n in names)

    out = []

    def add(claim, name, other):
        holds = beats(results, name, other)
        if holds is not None:
            out.append((claim, holds, numbers(name, other)))

    add("the bar's best trajectory beats Thrust 1's trajectory on the bar", BAR_BEST, BAR_T1)
    for name in SHAPE_ONLY:
        add(f"a designed shape beats the bar under the same trajectory ({found.get(name, {}).get('label', name)})",
            name, BAR_BEST)
    for backend in ("sections", "ffd", "neural"):
        add(f"the joint design beats the bar under its best trajectory ({backend})", f"{backend}, joint", BAR_BEST)
        add(f"the joint design beats the shape alone ({backend})", f"{backend}, joint", f"{backend}, shape")
    # Thrust 5: the free-form-deformation designs made again with the shape phase steered by the
    # gradient of the safety measures, against the primary candidate.
    add("the joint design re-run with the safety gradient beats the primary candidate", "ffd, joint, steered", designs.PRIMARY)
    add("the primary candidate continued with the safety gradient beats the primary candidate",
        "ffd, joint_continued, steered", designs.PRIMARY)
    add("the shape re-run with the safety gradient beats the earlier shape under the same trajectory",
        "ffd, shape, steered", "ffd, shape")
    # After Thrust 5: the same runs in the lattice's widened range (12 mm of control displacement).
    add("the joint design made in the widened range beats the primary candidate", "ffd, joint, wide range", designs.PRIMARY)
    add("the primary candidate continued in the widened range beats the primary candidate",
        "ffd, joint_continued, wide range", designs.PRIMARY)
    # The user's decisions of 2026-12-24: the bond rigid (no peel or shear limit), stretch to 2.5.
    add("under the rigid-bond rules the bar's best trajectory beats its best under the earlier rules", BAR_RIGID, BAR_BEST)
    add("the primary candidate beats the bar under the rigid-bond rules", designs.PRIMARY, BAR_RIGID)
    for name in ("ffd, joint, rigid bond", "ffd, joint_fine, rigid bond"):
        add(f"the joint design made under the rigid-bond rules beats the bar under them ({found.get(name, {}).get('label', name)})",
            name, BAR_RIGID)
        add(f"the joint design made under the rigid-bond rules beats the primary candidate ({found.get(name, {}).get('label', name)})",
            name, designs.PRIMARY)
    for mode in ("shape", "joint", "joint_repaired"):
        add(f"the density design's solid beats the bar ({mode})", f"topology, {mode}", BAR_BEST)
        add(f"the density design's solid beats the reconstructed bar ({mode})", f"topology, {mode}", CONTROL)
    return out


def primary(results: dict) -> list[str]:
    """The primary geometry-design candidate (``designs.PRIMARY``): its verdict on this run
    against the bar under its best trajectory, and its manufacturability controls as exported
    with its surface (``manufacture.py``; no simulation)."""
    name, found = designs.PRIMARY, results["designs"]
    if name not in found:
        return []
    holds = beats(results, name, BAR_BEST)
    lines = [f"Primary candidate: {found[name]['label']}, {found[name]['variables']} variables: "
             + ("not compared with the bar on this run" if holds is None
                else f"{'PASS' if holds else 'FAIL'} against the bar under its best trajectory "
                     f"({found[name]['low'] - found[BAR_BEST]['high']:+.3f} from its lowest to the bar's highest)")]
    report = PRIMARY_REPORT
    if report.exists():
        saved = json.loads(report.read_text())
        lines.append(f"  manufacturability ({report.name}): "
                     + ("every control PASS" if saved["inside_every_control"] else "a control FAILS"))
        lines += [f"    {key}: {row['value']:.4g} ({row['limit']}) {'PASS' if row['inside'] else 'FAIL'}"
                  for key, row in saved["controls"].items()]
    return lines + [""]


def summarize(results: dict) -> str:
    lines = [f"Fresh quadratic meshes of {results['edge_length']:g} mm, {results['meshes']} per design. log det: mean (low to high); "
             "then the controls; then the committed record at this size.", ""]
    for entry in results["designs"].values():
        recorded = entry["recorded"]
        lines.append(
            f"{entry['label']:52s} {entry['variables']:5d} variables  {entry['mean']:.3f} ({entry['low']:.3f} to {entry['high']:.3f})  "
            + "  ".join(f"{key} {'PASS' if entry['controls'][key] else 'FAIL'}" for key in CONTROLS)
            + ("" if recorded is None else f"   record {recorded['mean']:.3f} +- {recorded['sd']:.3f} over {recorded['meshes']}"
               + ("" if recorded["feasible"] else ", outside a limit")))
    lines.append("")
    lines.extend(primary(results))
    for claim, holds, numbers in claims(results):
        lines.append(f"{'PASS' if holds else 'FAIL'}  {claim}: {numbers}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--meshes", type=int, default=2, help="fresh meshes per design")
    parser.add_argument("--edge-length", type=float, default=2.5, help="mesh size in mm (1.8: several times slower)")
    parser.add_argument("--all", action="store_true", help="also the shape-only designs")
    parser.add_argument("--only", nargs="*", help="designs to run, by their short names (e.g. 'ffd, joint')")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    started = time.perf_counter()
    results = run(args.meshes, args.edge_length, shape_only=args.all, only=args.only)
    results["seconds"] = time.perf_counter() - started
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "geometry_design_demo.json").write_text(json.dumps(results, indent=1))
    print()
    print(summarize(results))
    print(f"\nwrote {args.out / 'geometry_design_demo.json'} ({results['seconds'] / 60:.0f} min)")


if __name__ == "__main__":
    main()
