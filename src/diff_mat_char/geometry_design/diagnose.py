"""Thrust 6, step 1: one design on independent meshes, everything about each rollout kept.

A measurement, run from the command line; nothing here changes the optimizer or the solver.
For a saved design (``designs.saved_designs``) it makes ``repeats`` fresh meshes of each size,
runs the design's trajectory, and writes one ``.npz`` per mesh: the mesh itself (the mesher has
no seed and is not reproducible, so the mesh is the record), the wrench and sensitivity
histories, the Fisher information, the solver's passes and residuals, and per time step the
stretch and the deformation determinant measured three ways:

* ``corner``: the affine map of an element's four corners (what ``constraints.max_principal_stretch``
  and the stretch limit use);
* ``quadrature``: the quadratic interpolation at the element's four quadrature points (where the
  solver evaluates the energy);
* ``nodes``: the quadratic interpolation at the element's ten nodes (its extremes along edges).

    uv run python -m diff_mat_char.geometry_design.diagnose --design "ffd, joint, rigid bond" --sizes 2.5 --repeats 10
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from diff_mat_char.experiment_design import information, rollout, sensitivities
from diff_mat_char.geometry_design import constraints, designs, safety
from diff_mat_char.geometry_design import optimize_geometry as geometry

OUT = Path("runs/thrust6/diagnose")
#: Barycentric coordinates of an element's ten nodes: corners, then mid-edge nodes.
_NODES = None


def _node_points() -> np.ndarray:
    from diff_vbd.solver.kinematics import TET10_EDGES

    global _NODES
    if _NODES is None:
        corners = np.eye(4)
        _NODES = np.concatenate([corners, [0.5 * (corners[a] + corners[b]) for a, b in TET10_EDGES]])
    return _NODES


def shape_gradients(rest: np.ndarray, tets: np.ndarray, barycentric: np.ndarray) -> np.ndarray:
    """``d N_a / d X`` of ten-node elements at barycentric points: ``(T, Q, 10, 3)``.

    The element is subparametric (straight-edged at rest): the rest Jacobian is that of the
    four corners and is constant over the element.
    """
    from diff_vbd.solver.kinematics import tet10_shape_derivatives

    corners = rest[tets[:, :4]]
    edges = np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2)  # columns are edge vectors
    inverse = np.linalg.inv(edges)  # rows: grad L1, L2, L3
    bary = np.concatenate([-inverse.sum(axis=1, keepdims=True), inverse], axis=1)  # (T, 4, 3)
    return np.einsum("qak,tkj->tqaj", tet10_shape_derivatives(barycentric), bary)


def deformation_gradients(gradients: np.ndarray, tets: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """``F`` at the points of ``gradients`` for one configuration ``(V, 3)``: ``(T, Q, 3, 3)``."""
    return np.einsum("tai,tqaj->tqij", positions[tets], gradients)


def corner_gradients(rest: np.ndarray, tets: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """The affine ``F`` of each element's four corners: ``(T, 3, 3)``."""
    corners = rest[tets[:, :4]]
    inverse = np.linalg.inv(np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2))
    now = positions[tets[:, :4]]
    return np.swapaxes(now[:, 1:] - now[:, :1], 1, 2) @ inverse


def element_quality(rest: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Per element, ``6 sqrt(2) V / l_rms^3``: 1 for a regular tetrahedron, toward 0 for a sliver."""
    corners = rest[tets[:, :4]]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    lengths = np.stack([np.linalg.norm(corners[:, a] - corners[:, b], axis=1) for a, b in pairs], axis=1)
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0
    return 6.0 * np.sqrt(2.0) * volume / np.sqrt((lengths ** 2).mean(axis=1)) ** 3


def _gpu_memory() -> float | None:
    """This process's GPU memory in MiB, as the driver reports it now (allocation is on demand)."""
    import os

    try:
        rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout.splitlines()
        for row in rows:
            pid, used = (part.strip() for part in row.split(","))
            if int(pid) == os.getpid():
                return float(used)
    except Exception:
        pass
    return None


def measure(shape, edge_length: float, options: geometry.Options = designs.OPTIONS, *, keep_every: int = 1) -> dict:
    """One fresh mesh of ``shape`` at ``edge_length`` and everything about its rollout (arrays)."""
    started = time.perf_counter()
    realization = shape.backend.realize(shape.design, edge_length=edge_length, quadratic=options.quadratic, dt=options.dt)
    meshed = time.perf_counter() - started
    specimen = realization.specimen
    problem = specimen.problem
    rest = np.asarray(problem.mesh.rest_positions)
    tets = np.asarray(problem.mesh.tets)
    spline = geometry._spline(shape.control, options)

    started = time.perf_counter()
    result = sensitivities.tangent_sensitivities(specimen, spline)
    tangent_seconds = time.perf_counter() - started
    started = time.perf_counter()
    run = rollout.roll_out(specimen, spline.targets(rest[specimen.moving_vertices], specimen.moving_center, options.dt))
    rollout_seconds = time.perf_counter() - started
    positions = np.asarray(run.positions)

    info = information.fisher_information(result.jacobian, options.noise)
    parameters = np.asarray(result.parameters, dtype=float)
    # In log-parameter coordinates eta = log(theta / theta_0): I_eta = D I D, D = diag(theta_0).
    scaled = parameters[:, None] * info * parameters[None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(scaled)

    corners4 = tets[:, :4]
    designable = constraints.designable_tets(shape.backend.frame, rest, corners4)
    at_quadrature = at_nodes = None
    if tets.shape[1] == 10:
        from diff_vbd.solver.kinematics import TET10_QUADRATURE_POINTS

        at_quadrature = shape_gradients(rest, tets, TET10_QUADRATURE_POINTS)
        at_nodes = shape_gradients(rest, tets, _node_points())
    centroids = rest[corners4].mean(axis=1)

    steps = positions.shape[0]
    names = ("corner", "quadrature", "nodes")
    per_step = {f"{kind}_{name}": np.full(steps, np.nan) for name in names
                for kind in ("stretch", "stretch_all", "det_min", "det_min_all")}
    where = {f"where_{name}": np.zeros((steps, 3)) for name in names}
    element_peak = {name: np.zeros(tets.shape[0]) for name in names}  # largest stretch of each element over time
    element_det = {name: np.full(tets.shape[0], np.inf) for name in names}
    for k, frame in enumerate(positions):
        fields = {"corner": corner_gradients(rest, tets, frame)[:, None]}
        if at_quadrature is not None:
            fields["quadrature"] = deformation_gradients(at_quadrature, tets, frame)
            fields["nodes"] = deformation_gradients(at_nodes, tets, frame)
        for name, field in fields.items():
            stretch = np.linalg.svd(field, compute_uv=False)[..., 0].max(axis=1)
            det = np.linalg.det(field).min(axis=1)
            element_peak[name] = np.maximum(element_peak[name], stretch)
            element_det[name] = np.minimum(element_det[name], det)
            per_step[f"stretch_all_{name}"][k] = stretch.max()
            per_step[f"det_min_all_{name}"][k] = det.min()
            inside = np.where(designable, stretch, 0.0)
            per_step[f"stretch_{name}"][k] = inside.max()
            per_step[f"det_min_{name}"][k] = det[designable].min()
            where[f"where_{name}"][k] = centroids[int(np.argmax(inside))]

    measures = safety.SafetyMeasures(specimen)
    nonlocal_stretch = np.array([measures.stretch(frame) for frame in positions])
    nonlocal_compression = np.array([measures.compression(frame) for frame in positions])
    tractions = np.array([measures.tractions(frame) for frame in positions])  # peel, shear, magnitude
    quality = element_quality(rest, tets)
    out = {
        "edge_length": edge_length, "vertices": int(realization.points.shape[0]), "nodes": int(rest.shape[0]),
        "elements": int(tets.shape[0]), "rest": rest, "tets": tets, "designable": designable,
        "base_vertices": np.asarray(specimen.base_vertices), "moving_vertices": np.asarray(specimen.moving_vertices),
        "wrenches": np.asarray(result.wrenches), "jacobian": np.asarray(result.jacobian), "parameters": parameters,
        "information": info, "log_det": float(information.log_det(info)),
        "information_log": scaled, "eigenvalues_log": eigenvalues, "eigenvectors_log": eigenvectors,
        "usage": np.concatenate([constraints.wrench_usage(result.wrenches, options.rig.wrench),
                                 geometry._motion_usage(spline, options)]),
        "passes": np.asarray(run.passes), "residuals": np.asarray(run.residuals),
        "nonlocal_stretch": nonlocal_stretch, "nonlocal_compression": nonlocal_compression, "peel": tractions[:, 0], "shear": tractions[:, 1],
        "quality": quality, "dt": options.dt, "control": np.asarray(shape.control), "design": np.asarray(shape.design),
        "seconds_mesh": meshed, "seconds_tangent": tangent_seconds, "seconds_rollout": rollout_seconds,
        "gpu_memory_mib": np.nan if (memory := _gpu_memory()) is None else memory,
        "positions": positions[::keep_every].astype(np.float32), "keep_every": keep_every,
        **per_step, **where,
        **{f"element_stretch_{name}": value for name, value in element_peak.items()},
        **{f"element_det_{name}": value for name, value in element_det.items()},
    }
    return out


def rerun(path, dt: float, *, name: str | None = None, options: geometry.Options = designs.OPTIONS) -> dict:
    """The rollout of a saved mesh again with another time step (same mesh, same trajectory in time).

    Rebuilds the specimen from the saved arrays, so the mesh is exactly the saved one. Returns
    per-step node measures; ``name`` is the saved design whose trajectory is used (default:
    the control saved with the mesh).
    """
    from diff_mat_char.experiment_design import specimen as specimen_module
    from diff_mat_char.experiment_design.specimen import assemble_specimen, lame_parameters

    saved = np.load(path)
    corners = int(saved["vertices"])
    rest, tets = saved["rest"], saved["tets"]
    mu, lam = lame_parameters(specimen_module.YOUNGS_MODULUS, specimen_module.POISSON_RATIO)
    base, moving = saved["base_vertices"], saved["moving_vertices"]
    specimen = assemble_specimen(rest[:corners], tets[:, :4], base[base < corners], moving[moving < corners],
                                 mu=mu, lam=lam, dt=dt, quadratic=tets.shape[1] == 10)
    if not np.array_equal(np.asarray(specimen.problem.mesh.tets), tets):
        raise RuntimeError("the rebuilt mesh does not number its nodes as the saved one")
    frame = designs.saved_designs()[name].backend.frame if name else None
    length = float(rest[:, 2].max()) if frame is None else frame.length
    specimen = dataclasses.replace(specimen, moving_center=np.array([0.0, 0.0, length]))
    spline = geometry._spline(saved["control"], options)
    started = time.perf_counter()
    run = rollout.roll_out(specimen, spline.targets(rest[specimen.moving_vertices], specimen.moving_center, dt))
    seconds = time.perf_counter() - started
    positions = np.asarray(run.positions)
    at_nodes = shape_gradients(rest, tets, _node_points())
    measures = safety.SafetyMeasures(specimen)
    det = np.array([np.linalg.det(deformation_gradients(at_nodes, tets, frame_)).min() for frame_ in positions])
    return {"dt": dt, "steps": positions.shape[0] - 1, "times": dt * np.arange(positions.shape[0]),
            "det_min_all_nodes": det, "nonlocal_compression": np.array([measures.compression(f) for f in positions]),
            "nonlocal_stretch": np.array([measures.stretch(f) for f in positions]),
            "passes": np.asarray(run.passes), "residuals": np.asarray(run.residuals), "seconds": seconds,
            "final": positions[-1]}


def summary(found: dict) -> dict:
    """The scalars of one measurement, for the index and the log."""
    out = {key: float(found[key]) for key in ("edge_length", "log_det", "seconds_mesh", "seconds_tangent",
                                              "seconds_rollout", "gpu_memory_mib")}
    out.update(vertices=found["vertices"], elements=found["elements"],
               usage=np.asarray(found["usage"]).tolist(), passes=int(np.sum(found["passes"])),
               passes_max=int(np.max(found["passes"])), residual_max=float(np.max(found["residuals"])),
               nonlocal_stretch=float(found["nonlocal_stretch"].max()),
               nonlocal_compression=float(found["nonlocal_compression"].min()), peel=float(found["peel"].max()),
               shear=float(found["shear"].max()), quality_min=float(found["quality"].min()),
               quality_p01=float(np.quantile(found["quality"], 0.01)), quality_median=float(np.median(found["quality"])),
               eigenvalues_log=np.asarray(found["eigenvalues_log"]).tolist())
    for name in ("corner", "quadrature", "nodes"):
        out[f"stretch_{name}"] = float(np.nanmax(found[f"stretch_{name}"]))
        out[f"stretch_all_{name}"] = float(np.nanmax(found[f"stretch_all_{name}"]))
        out[f"det_min_{name}"] = float(np.nanmin(found[f"det_min_{name}"]))
        out[f"det_min_all_{name}"] = float(np.nanmin(found[f"det_min_all_{name}"]))
        peak = int(np.nanargmax(found[f"stretch_{name}"]))
        out[f"stretch_step_{name}"] = peak
        out[f"stretch_where_{name}"] = np.asarray(found[f"where_{name}"][peak]).tolist()
    return out


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--design", nargs="+", default=[], help="names as designs.saved_designs gives them")
    parser.add_argument("--sizes", type=float, nargs="+", default=[2.5])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--keep-every", type=int, default=None,
                        help="keep every n-th configuration (default: all down to 2.5 mm, every 4th below)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--rerun", type=Path, nargs="+", help="saved mesh files to roll out again (with --dt)")
    parser.add_argument("--dt", type=float, nargs="+", default=[0.02, 0.01, 0.005])
    args = parser.parse_args()
    for path in args.rerun or []:
        for dt in args.dt:
            found = rerun(path, dt)
            inverted = np.where(found["det_min_all_nodes"] < 0.0)[0]
            first = "never" if inverted.size == 0 else f"t = {found['times'][inverted[0]]:.3f} s"
            print(f"{path} | dt {dt:g}: {found['steps']} steps, min node det {found['det_min_all_nodes'].min():+.3f}, "
                  f"inverted first at {first}, compression {found['nonlocal_compression'].min():.3f}, "
                  f"stretch {found['nonlocal_stretch'].max():.3f}, passes {int(found['passes'].sum())} "
                  f"(max {int(found['passes'].max())}), residual {float(found['residuals'].max()):.1e}, "
                  f"{found['seconds']:.0f} s", flush=True)
            (path.parent / "rerun").mkdir(exist_ok=True)
            np.savez_compressed(path.parent / "rerun" / f"{path.stem}_dt{dt:g}.npz", **found)
    if args.rerun:
        return
    saved = designs.saved_designs()
    for name in args.design:
        if name not in saved:
            parser.error(f"no saved design {name!r}; there are: {sorted(saved)}")
    for size in args.sizes:
        for name in args.design:
            directory = args.out / slug(name) / f"{size:g}"
            directory.mkdir(parents=True, exist_ok=True)
            for _ in range(args.repeats):
                index = len(list(directory.glob("mesh_*.npz")))
                keep_every = args.keep_every or (1 if size >= 2.5 else 4)
                try:
                    found = measure(saved[name], size, keep_every=keep_every)
                except Exception as error:  # a rollout that fails is a result: record it
                    row = {"design": name, "edge_length": size, "failed": f"{type(error).__name__}: {error}"}
                    print(f"{name} | {size:g} mm | FAILED: {row['failed'][:300]}", flush=True)
                    with open(directory / "failures.jsonl", "a") as handle:
                        handle.write(json.dumps(row) + "\n")
                    continue
                np.savez_compressed(directory / f"mesh_{index:03d}.npz", **found)
                row = {"design": name, "mesh": index, **summary(found)}
                with open(directory / "index.jsonl", "a") as handle:
                    handle.write(json.dumps(row) + "\n")
                print(f"{name} | {size:g} mm | mesh {index}: log det {row['log_det']:.3f}  "
                      f"stretch corner {row['stretch_corner']:.3f} quadrature {row['stretch_quadrature']:.3f} "
                      f"nodes {row['stretch_nodes']:.3f}  det min (all, quadrature) {row['det_min_all_quadrature']:.3f} "
                      f"nodes {row['det_min_all_nodes']:.3f}  Fy {row['usage'][1]:.3f}  nonlocal {row['nonlocal_stretch']:.3f} compression {row['nonlocal_compression']:.3f}  "
                      f"passes {row['passes']} (max {row['passes_max']})  residual {row['residual_max']:.1e}  "
                      f"{row['seconds_tangent'] + row['seconds_rollout']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
