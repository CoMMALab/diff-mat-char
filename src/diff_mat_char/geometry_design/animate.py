"""Blender animations of the designed shapes under their trajectories.

    uv run python -m diff_mat_char.geometry_design.animate [--edge-length 1.6] [--out DIR]

For the three optimized designs of the demonstration (the bar under its best trajectory, the
optimized shape under Thrust 1's trajectory, the joint design) this meshes the shape, simulates
the motion, writes it with ``diff_vbd.export.export_simulation_npz`` and renders it with the
same Blender renderer, and the same options, as ``experiment_design.animate``; see that module
for where the renderer lives and how to point at it.

Output, per design: ``<out>/<design>.npz``, ``<out>/<design>.mp4``, ``<out>/<design>-frames/``
and ``<out>/<design>-anim.json``.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from diff_mat_char.experiment_design import animate as base
from diff_mat_char.geometry_design import demo, tetmesh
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
    parser.add_argument("--edge-length", type=float, default=1.6, help="tet size of the meshes, mm")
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


if __name__ == "__main__":
    main()
