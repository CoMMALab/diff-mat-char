"""Does the shape gradient predict what independently meshed shapes do? A measurement.

    uv run python -m diff_mat_char.geometry_design.gradient_check [--out FILE]
    uv run python -m diff_mat_char.geometry_design.gradient_check --summarize FILE

The gradient of ``log det`` with respect to the field's weights is computed on one mesh, whose
connectivity is held fixed while its nodes follow the field (piecewise-differentiable shape
optimization with periodic remeshing). Against finite differences *on that same mesh* it is
exact to 1e-5. That says nothing about a shape that is meshed again from scratch, which is what
the optimizer's remeshing and any final assessment do.

So, at a base shape that is not the bar, for several directions in weight space, each scaled to
move the boundary by at most ``amplitude`` mm:

* **predicted**: ``2 a (d log det / d theta . direction)`` from the adjoint, on each of several
  fresh meshes of the base shape (their mean, and their spread: how much the gradient itself
  depends on the mesh);
* **measured**: the mean ``log det`` over fresh meshes of the field at ``theta + a direction``
  minus the mean over fresh meshes at ``theta - a direction``, with its standard error.

The central difference cancels the response's curvature but not its higher orders, and the map
from weights to shape is itself far from linear, so a finite change can differ from the slope
for reasons that have nothing to do with meshing. Two more things separate the two:

* **same mesh**: the same finite change, ``log det`` at ``theta +- a direction``, with the nodes
  of *one* mesh of the base shape following the field (no remeshing). Fresh meshes against
  this is the comparison the question is about: the same shapes, the same amplitude, meshed
  again or not.
* **half amplitude**: everything again at ``a / 2``. If the gradient is right, both finite
  changes approach its prediction as the amplitude shrinks.

Meshes are quadratic tets (the element whose ``log det`` converges; ``convergence.py``),
at the sizes an optimizer would use. Results go to a JSON file as they come.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from diff_mat_char.experiment_design import information, sensitivities
from diff_mat_char.experiment_design.observations import MINI40_SI_40_2
from diff_mat_char.experiment_design.trajectory import PoseSpline
from diff_mat_char.geometry_design import codesign, information_gradient, mesh_motion, sdf, tetmesh

DEFAULT_OUT = Path(__file__).resolve().parents[3] / "docs" / "figures" / "thrust3_gradient_check.json"
#: Mesh size (mm) and how many fresh meshes per shape at that size. The coarser the mesh, the
#: noisier its log det (convergence.py), so the more meshes it takes to resolve a change.
MESHES = {5.0: 5, 3.5: 3, 2.5: 3}
AMPLITUDE = 1.0  # mm: largest boundary displacement of a perturbation
DURATION, DT = 2.0, 2.0e-2
RANDOM_DIRECTIONS = 4
#: Fractions of ``AMPLITUDE`` at which the finite changes are measured, and their labels in a shape's name.
FRACTIONS = {1.0: "", 0.5: " half"}
#: Fresh base meshes per size on which the same-mesh changes are measured.
SAME_MESH = 3


def _tree(params, flat):
    return ravel_pytree(params)[1](jnp.asarray(flat))


def _random_direction(params, seed: int):
    key = jax.random.PRNGKey(seed)
    return [(jax.random.normal(jax.random.fold_in(key, 2 * i), w.shape),
             jax.random.normal(jax.random.fold_in(key, 2 * i + 1), b.shape)) for i, (w, b) in enumerate(params)]


def base_shape(config: sdf.SDFConfig, offset: float = 1.0, seed: int = 3):
    """The bar's field moved along a random weight direction until its surface is ``offset`` mm
    from the bar's somewhere: a generic shape that is not the bar (where the map from weights to
    surface has a one-sided derivative on the sharp edges) and is well inside the envelope."""
    bar = sdf.init_params(config, jax.random.PRNGKey(0))
    return _scaled_to(config, bar, np.asarray(ravel_pytree(_random_direction(bar, seed))[0]), offset)[0]


def _reference_motion(config, params, edge_length: float = 5.0):
    built = tetmesh.build_specimen(config, params, edge_length=edge_length, dt=DT)
    return built, mesh_motion.MeshMotion(config, params, built.points, built.tets, built.boundary_vertices)


def _scaled_to(config, params, flat_direction, amplitude: float):
    """``(params + a direction, a)`` with ``a`` such that the boundary of a mesh of ``params``
    travels ``amplitude`` mm at most (measured: the field is not linear in its weights)."""
    _, motion = _reference_motion(config, params)
    flat = np.asarray(ravel_pytree(params)[0])
    low, high = 0.0, None
    scale = amplitude / max(float(np.abs(motion.jvp(params, _tree(params, flat_direction))).max()), 1e-30)
    for _ in range(40):
        try:
            travel = motion.travel(motion.positions(_tree(params, flat + scale * flat_direction)))
        except mesh_motion.MeshMotionError:
            travel = np.inf
        if abs(travel - amplitude) < 1.0e-3 * amplitude:
            break
        if travel > amplitude:
            high = scale
        else:
            low = scale
        scale = 0.5 * (low + high) if high is not None else 2.0 * scale
    return _tree(params, flat + scale * flat_direction), scale


def directions(config, params, spline) -> dict[str, np.ndarray]:
    """Flat weight directions, each scaled so that ``+-1`` of it moves the boundary by ``AMPLITUDE``.

    ``ascent``: the step the geometry optimizer would take (steepest ascent of ``log det`` in the
    metric of boundary motion, from one 5 mm mesh). ``random k``: random weight directions.
    """
    # The optimizer's direction needs the gradient on the mesh whose motion it uses: one mesh for both.
    quadratic = tetmesh.build_specimen(config, params, edge_length=5.0, dt=DT, quadratic=True)
    motion = mesh_motion.MeshMotion(config, params, quadratic.points, quadratic.tets, quadratic.boundary_vertices)
    gradient = information_gradient.log_det_shape_gradient(quadratic.specimen, spline)
    jacobian = motion.boundary_jacobian(params)
    ascent = jacobian.T @ motion.boundary_cotangent(gradient.rest_gradient).reshape(-1)
    gram = jacobian.T @ jacobian
    step = np.linalg.solve(gram + 1.0e-3 * np.trace(gram) / gram.shape[0] * np.eye(gram.shape[0]), ascent)
    out = {"ascent": step}
    for k in range(RANDOM_DIRECTIONS):
        out[f"random {k}"] = np.asarray(ravel_pytree(_random_direction(params, 100 + k))[0])
    scaled = {}
    for name, flat_direction in out.items():
        _, scale = _scaled_to(config, params, flat_direction, AMPLITUDE)
        scaled[name] = scale * flat_direction
    return scaled


def _log_det(built, spline) -> float:
    result = sensitivities.tangent_sensitivities(built.specimen, spline)
    return information.log_det(information.fisher_information(result.jacobian, MINI40_SI_40_2))


def run(out: Path, meshes: dict | None = None, log=print) -> dict:
    meshes = MESHES if meshes is None else meshes
    config = sdf.SDFConfig()
    control = np.asarray(json.loads(codesign.BAR_TRAJECTORY_PATH.read_text())["control"])
    spline = PoseSpline(jnp.asarray(control.reshape(-1, 6)), DURATION)
    record = json.loads(out.read_text()) if out.exists() else {"amplitude": AMPLITUDE, "rows": []}
    params = base_shape(config)
    flat = np.asarray(ravel_pytree(params)[0])
    if "directions" not in record:
        record["directions"] = {name: d.tolist() for name, d in directions(config, params, spline).items()}
    chosen = {name: np.asarray(d) for name, d in record["directions"].items()}
    done = {(r["size"], r["shape"], r["mesh"]) for r in record["rows"]}

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1))

    save()
    for size, count in sorted(meshes.items(), reverse=True):
        shapes = [("base", params)]
        for fraction, label in FRACTIONS.items():
            for name, d in chosen.items():
                shapes += [(f"{name} +{label}", _tree(params, flat + fraction * d)),
                           (f"{name} -{label}", _tree(params, flat - fraction * d))]
        for shape, weights in shapes:
            for mesh in range(count):
                if (size, shape, mesh) in done:
                    continue
                started = time.perf_counter()
                built = tetmesh.build_specimen(config, weights, edge_length=size, grid_spacing=min(2.5, size), dt=DT,
                                               quadratic=True)
                row = {"size": size, "shape": shape, "mesh": mesh, "nodes": int(built.specimen.rest_positions.shape[0])}
                if shape == "base":
                    motion = mesh_motion.MeshMotion(config, weights, built.points, built.tets, built.boundary_vertices)
                    gradient, weights_gradient = information_gradient.log_det_field_gradient(
                        motion, weights, built.specimen, spline)
                    g = np.asarray(ravel_pytree(weights_gradient)[0])
                    row["log_det"] = float(gradient.log_det)
                    # Central prediction for +-1 of each direction: 2 (g . d).
                    row["predicted"] = {name: float(2.0 * g @ d) for name, d in chosen.items()}
                    row["gradient_seconds"] = round(gradient.forward_seconds + gradient.reverse_seconds, 1)
                else:
                    row["log_det"] = _log_det(built, spline)
                row["seconds"] = round(time.perf_counter() - started, 1)
                record["rows"].append(row)
                save()
                log(f"{size:4.1f} mm {shape:10s} mesh {mesh} ({row['nodes']:6d} nodes): log det {row['log_det']:.4f}  "
                    f"{row['seconds']:.0f} s" + (f"  predicted {row['predicted']}" if shape == "base" else ""))
        # The same finite changes without remeshing: one mesh of the base shape, moved with the field.
        for mesh in range(SAME_MESH):
            if (size, "same mesh", mesh) in done:
                continue
            started = time.perf_counter()
            built = tetmesh.build_specimen(config, params, edge_length=size, grid_spacing=min(2.5, size), dt=DT,
                                           quadratic=True)
            motion = mesh_motion.MeshMotion(config, params, built.points, built.tets, built.boundary_vertices)
            row = {"size": size, "shape": "same mesh", "mesh": mesh, "nodes": int(built.specimen.rest_positions.shape[0]),
                   "log_det": _log_det(built, spline), "moved": {}}
            for fraction, label in FRACTIONS.items():
                for name, d in chosen.items():
                    for sign, factor in (("+", fraction), ("-", -fraction)):
                        try:
                            nodes = motion.positions(_tree(params, flat + factor * d))
                            moved = type(built)(built.specimen.with_rest_positions(nodes), built.boundary_vertices,
                                                built.boundary_triangles, built.projection_distance)
                            row["moved"][f"{name} {sign}{label}"] = _log_det(moved, spline)
                        except (mesh_motion.MeshMotionError, RuntimeError) as error:
                            row["moved"][f"{name} {sign}{label}"] = None  # the mesh could not follow this far
                            log(f"   same mesh {name} {sign}{label}: {type(error).__name__}: {str(error)[:80]}")
            row["seconds"] = round(time.perf_counter() - started, 1)
            record["rows"].append(row)
            save()
            log(f"{size:4.1f} mm same mesh  mesh {mesh} ({row['nodes']:6d} nodes): log det {row['log_det']:.4f}  "
                f"{row['seconds']:.0f} s")
    return record


def table(record: dict) -> list[dict]:
    """Per mesh size, amplitude and direction: the central change of ``log det`` predicted by the
    adjoint, measured on fresh meshes, and measured on one mesh moved with the field."""
    rows = record["rows"]
    out = []
    for size in sorted({r["size"] for r in rows}, reverse=True):
        base = [r for r in rows if r["size"] == size and r["shape"] == "base"]
        same = [r for r in rows if r["size"] == size and r["shape"] == "same mesh"]
        if not base:
            continue
        base_values = np.array([r["log_det"] for r in base])
        for fraction, label in FRACTIONS.items():
            for name in record["directions"]:
                sides = [np.array([r["log_det"] for r in rows if r["size"] == size and r["shape"] == f"{name} {sign}{label}"])
                         for sign in "+-"]
                if min(len(v) for v in sides) < 2:
                    continue
                predicted = fraction * np.array([r["predicted"][name] for r in base])
                measured = float(sides[0].mean() - sides[1].mean())
                error = float(np.sqrt(sides[0].var(ddof=1) / len(sides[0]) + sides[1].var(ddof=1) / len(sides[1])))
                row = {
                    "size": size, "direction": name, "fraction": fraction, "meshes": len(base),
                    "predicted": float(predicted.mean()),
                    "predicted_sd": float(predicted.std(ddof=1)) if len(predicted) > 1 else float("nan"),
                    "measured": measured, "standard_error": error,
                    "deviation_in_standard_errors": (measured - float(predicted.mean())) / error,
                    # One-sided changes from the base shape's mean: their mismatch is the curvature.
                    "up": float(sides[0].mean() - base_values.mean()),
                    "down": float(base_values.mean() - sides[1].mean()),
                    "base_log_det": float(base_values.mean()), "base_sd": float(base_values.std(ddof=1)),
                }
                changes = [r["moved"][f"{name} +{label}"] - r["moved"][f"{name} -{label}"] for r in same
                           if r["moved"].get(f"{name} +{label}") is not None
                           and r["moved"].get(f"{name} -{label}") is not None]
                if changes:
                    row["same_mesh"] = float(np.mean(changes))
                    row["same_mesh_sd"] = float(np.std(changes, ddof=1)) if len(changes) > 1 else float("nan")
                    row["same_mesh_count"] = len(changes)
                    spread = np.nan_to_num(row["same_mesh_sd"]) ** 2 / len(changes)
                    row["fresh_minus_same_in_standard_errors"] = (measured - row["same_mesh"]) / float(
                        np.sqrt(error**2 + spread))
                out.append(row)
    return out


def summarize(record: dict) -> str:
    lines = [f"Central change of log det for +- a mm of boundary motion along each direction (a = fraction x "
             f"{record['amplitude']:g} mm)",
             f"{'size':>5s} {'a':>4s} {'direction':10s} {'adjoint':>8s} {'same mesh':>10s} {'fresh':>8s} {'+- se':>6s} "
             f"{'fresh-adjoint':>14s} {'fresh-same':>11s}   {'up':>7s} {'down':>7s}"]
    for row in table(record):
        same = f"{row['same_mesh']:+10.3f}" if "same_mesh" in row else f"{'':10s}"
        against = f"{row['fresh_minus_same_in_standard_errors']:+8.1f} se" if "same_mesh" in row else f"{'':11s}"
        lines.append(f"{row['size']:5.1f} {row['fraction'] * record['amplitude']:4.1f} {row['direction']:10s} "
                     f"{row['predicted']:+8.3f} {same} {row['measured']:+8.3f} {row['standard_error']:6.3f} "
                     f"{row['deviation_in_standard_errors']:+11.1f} se {against}   {row['up']:+7.3f} {row['down']:+7.3f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summarize", type=Path, default=None, help="print the table of an existing file and stop")
    args = parser.parse_args()
    if args.summarize is not None:
        print(summarize(json.loads(args.summarize.read_text())))
        return
    print(summarize(run(args.out)))


if __name__ == "__main__":
    main()
