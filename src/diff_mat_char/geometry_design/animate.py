"""Blender animations of the designed shapes under their trajectories.

    uv run python -m diff_mat_char.geometry_design.animate [--edge-length 1.6] [--out DIR]

For the three optimized designs of the demonstration (the bar under its best trajectory, the
optimized shape under Thrust 1's trajectory, the joint design) this meshes the shape, simulates
the motion, writes it with ``diff_vbd.export.export_simulation_npz`` and renders it with the
same Blender renderer, and the same options, as ``experiment_design.animate``; see that module
for where the renderer lives and how to point at it.

With ``--thrust4`` the designs are Thrust 4's instead (``designs.saved_designs``: the bar under
Thrust 1's and its own best trajectory, and each backend's shape and joint design, any backend
through its ``realize``), simulated on quadratic tets, by default at 2.5 mm. The neural SDF
designs are left out unless ``--with-neural`` is given: that route was abandoned and its joint
design breaks the stretch limit on fine meshes.

Output, per design: ``<out>/<design>.npz``, ``<out>/<design>.mp4``, ``<out>/<design>-frames/``
and ``<out>/<design>-anim.json``.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from diff_mat_char.experiment_design import animate as base
from diff_mat_char.geometry_design import demo_thrust2 as demo
from diff_mat_char.geometry_design import tetmesh
from diff_mat_char.geometry_design import optimize_geometry as geometry

DEFAULT_OUT = Path("runs") / "geometry_animations"

#: File name for each design that is rendered.
FILES = {
    demo.BAR_BEST: "bar_best_trajectory",
    demo.SHAPE: "optimized_shape",
    demo.JOINT: "joint_design",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--edge-length", type=float, default=None,
                        help="tet size of the meshes, mm (default 1.6, or 2.5 quadratic with --thrust4)")
    parser.add_argument("--thrust4", action="store_true", help="animate Thrust 4's saved designs (see above)")
    parser.add_argument("--with-neural", action="store_true", help="with --thrust4: include the neural SDF designs")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--designs", nargs="*", default=None, help=f"which to do, from {list(FILES.values())}")
    parser.add_argument("--look", nargs="*", default=["video"], help="renderer look presets or JSON files")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="renderer look parameters")
    parser.add_argument("--stride", type=int, default=1, help="render every n-th simulated frame")
    parser.add_argument("--fps", type=float, default=None, help="video frame rate (default: real time)")
    parser.add_argument("--azimuth", type=float, default=None, help="camera azimuth in degrees, the same for all")
    parser.add_argument("--elevation", type=float, default=None)
    parser.add_argument("--resume", action="store_true", help="keep frames already rendered")
    parser.add_argument("--render-only", action="store_true", help="render archives already in --out; no simulation")
    parser.add_argument("--renderer-src", type=Path, default=base.DEFAULT_RENDERER_SRC)
    parser.add_argument("--renderer-python", type=Path, default=base.DEFAULT_RENDERER_PYTHON)
    args = parser.parse_args()
    base.check_renderer(args.renderer_src, args.renderer_python)
    if args.thrust4:
        thrust4(args)
        return
    if args.edge_length is None:
        args.edge_length = 1.6

    chosen = list(FILES.values()) if args.designs is None else args.designs
    unknown = [name for name in chosen if name not in FILES.values()]
    if unknown:
        raise SystemExit(f"not a design: {unknown}; choose from {list(FILES.values())}")
    designs = {FILES[name]: design for name, design in demo.load_designs().items()
               if name in FILES and FILES[name] in chosen}
    archives = {name: args.out / f"{name}.npz" for name in designs}

    if not args.render_only:
        options = geometry.Options(edge_length=args.edge_length)
        for name, design in designs.items():
            built = tetmesh.build_specimen(design.config, design.params, edge_length=args.edge_length,
                                           grid_spacing=min(2.5, args.edge_length), dt=options.dt)
            measurement = base.export_motion(built.specimen, geometry._spline(design.control, options), archives[name])
            peak = np.abs(measurement.wrenches).max(axis=0)
            print(f"{name}: {len(measurement.times) + 1} frames in {archives[name]}  "
                  f"(peak |F| {peak[:3].max():.1f} N, peak |T| {peak[3:].max():.0f} N mm)", flush=True)

    for name in designs:
        command = base.render_command(
            archives[name], args.out, python=args.renderer_python, look=tuple(args.look), settings=tuple(args.set),
            stride=args.stride, fps=args.fps, azimuth=args.azimuth, elevation=args.elevation, resume=args.resume)
        print(f"rendering {name} ...", flush=True)
        subprocess.run(command, cwd=args.renderer_src, check=True)
        print(f"wrote {args.out / (name + '.mp4')}", flush=True)


def export_corner_motion(specimen, spline, path: Path):
    """``experiment_design.animate.export_motion`` for a mesh of ten-node tets.

    diff-vbd's exporter reads four-node tets only. The archive written here has the same
    fields, with the surface taken from the corner nodes (flat facets: the mid-edge nodes
    are not drawn) and ``tets`` holding the corners.
    """
    import json

    from diff_vbd.export.npz import build_export_metadata
    from diff_vbd.model import SimulationState
    from diff_mat_char.experiment_design import observations

    measurement = observations.measure(specimen, spline)
    run = measurement.run
    problem = specimen.problem
    positions = np.asarray(run.positions)
    corners = np.asarray(problem.mesh.tets)[:, :4].astype(np.int32)
    a, b, c, d = corners.T
    faces = np.concatenate([np.stack(f, axis=1) for f in ((a, c, b), (a, b, d), (a, d, c), (b, c, d))])
    _, first, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = faces[first[count == 1]]
    vertices = np.unique(boundary)
    lookup = np.full(positions.shape[1], -1, dtype=np.int32)
    lookup[vertices] = np.arange(vertices.size, dtype=np.int32)
    time = float(problem.solver.dt) * np.arange(positions.shape[0])
    history = SimulationState(position=positions, velocity=np.asarray(run.velocities), time=time)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, positions=positions[:, vertices, :], time=time, faces=lookup[boundary],
             rest_positions=np.asarray(problem.mesh.rest_positions)[vertices],
             surface_vertex_indices=vertices.astype(np.int32),
             tet_positions=np.asarray(problem.mesh.rest_positions), tets=corners,
             metadata_json=np.array(json.dumps(build_export_metadata(problem, history))))
    return measurement


def thrust4_designs(with_neural: bool = False) -> dict:
    """``{file name: ShapeDesign}`` of Thrust 4's saved designs."""
    from diff_mat_char.geometry_design import designs as saved

    found = {base.slug(name.replace(",", "")): shape for name, shape in saved.saved_designs().items()}
    return {name: shape for name, shape in found.items() if with_neural or not name.startswith("neural")}


def thrust4(args) -> None:
    from diff_mat_char.geometry_design import designs as saved

    options = saved.OPTIONS
    edge = 2.5 if args.edge_length is None else args.edge_length
    designs = thrust4_designs(args.with_neural)
    if args.designs is not None:
        unknown = [name for name in args.designs if name not in designs]
        if unknown:
            raise SystemExit(f"not a design: {unknown}; choose from {list(designs)}")
        designs = {name: designs[name] for name in args.designs}
    archives = {name: args.out / f"{name}.npz" for name in designs}
    if not args.render_only:
        for name, shape in designs.items():
            realization = shape.backend.realize(shape.design, edge_length=edge, quadratic=True, dt=options.dt)
            measurement = export_corner_motion(realization.specimen, geometry._spline(shape.control, options), archives[name])
            peak = np.abs(measurement.wrenches).max(axis=0)
            print(f"{name}: {len(measurement.times) + 1} frames in {archives[name]}  "
                  f"(peak |F| {peak[:3].max():.1f} N, peak |T| {peak[3:].max():.0f} N mm)", flush=True)
    for name in designs:
        command = base.render_command(
            archives[name], args.out, python=args.renderer_python, look=tuple(args.look), settings=tuple(args.set),
            stride=args.stride, fps=args.fps, azimuth=args.azimuth, elevation=args.elevation, resume=args.resume)
        print(f"rendering {name} ...", flush=True)
        subprocess.run(command, cwd=args.renderer_src, check=True)
        print(f"wrote {args.out / (name + '.mp4')}", flush=True)


if __name__ == "__main__":
    main()
