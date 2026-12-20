"""Blender animations of the fixture motions in a design.

    uv run python -m diff_mat_char.experiment_design.animate [--mesh 1.6] [--out DIR] [--look video]

For every trajectory in the committed design (``assets/designs/beam_d_optimal.json``) this

1. simulates the motion and writes it with ``diff_vbd.export.export_simulation_npz``, the
   solver's Blender-oriented trajectory archive (surface, positions over time, metadata);
2. hands that archive to the existing Blender renderer, ``research.viz.render`` in ``anim``
   mode (BlenderToolbox, Cycles), which fits one fixed camera to the whole motion, renders every
   frame and encodes an H.264 video.

The renderer is not part of this repository or of the diff-vbd submodule. It lives in a diff-vbd
research tree with its own Blender environment; point ``--renderer-src`` (the directory holding
``research/viz``) and ``--renderer-python`` (an interpreter with ``bpy`` and ``blendertoolbox``)
at them, or set ``DMC_RENDERER_SRC`` and ``DMC_RENDERER_PYTHON``. The defaults are the paths that
renderer's README gives for this group's hosts.

Output, per motion: ``<out>/<motion>.npz`` (the archive), ``<out>/<motion>.mp4``,
``<out>/<motion>-frames/`` and ``<out>/<motion>-anim.json`` (camera and look, to reproduce it).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from diff_vbd.export import export_simulation_npz
from diff_vbd.model import SimulationState

from diff_mat_char.experiment_design import observations, optimize
from diff_mat_char.experiment_design.specimen import Specimen, load_beam
from diff_mat_char.experiment_design.trajectory import PoseSpline

DEFAULT_OUT = Path("runs") / "animations"
DEFAULT_RENDERER_SRC = Path(os.environ.get("DMC_RENDERER_SRC", "~/nedo-runs/viz/src")).expanduser()
DEFAULT_RENDERER_PYTHON = Path(os.environ.get("DMC_RENDERER_PYTHON", "~/nedo-runs/viz/env/bin/python")).expanduser()


def slug(name: str) -> str:
    return name.replace(" ", "_")


def export_motion(specimen: Specimen, spline: PoseSpline, path: Path) -> observations.Measurement:
    """Simulate one motion and write it, rest frame first, as diff-vbd's trajectory archive."""
    measurement = observations.measure(specimen, spline)
    run = measurement.run
    dt = float(specimen.problem.solver.dt)
    history = SimulationState(
        position=jnp.asarray(run.positions),
        velocity=jnp.asarray(run.velocities),
        time=jnp.asarray(dt * np.arange(run.positions.shape[0])),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    export_simulation_npz(path, specimen.problem, history)
    return measurement


def render_command(archive: Path, out: Path, *, python: Path, look: tuple[str, ...], settings: tuple[str, ...],
                   stride: int, fps: float | None, azimuth: float | None, elevation: float | None,
                   resume: bool) -> list[str]:
    """The ``research.viz.render`` invocation for one archive, in its animation mode."""
    command = [str(python), "-m", "research.viz.render", str(archive.resolve()), "--mode", "anim",
               "--out", str(out.resolve()), "--stride", str(stride), "--look", *look]
    if settings:
        command += ["--set", *settings]
    if fps is not None:
        command += ["--fps", str(fps)]
    if azimuth is not None:
        command += ["--azimuth", str(azimuth)]
    if elevation is not None:
        command += ["--elevation", str(elevation)]
    if resume:
        command.append("--resume")
    return command


def check_renderer(src: Path, python: Path) -> None:
    if not (src / "research" / "viz" / "render.py").exists():
        raise SystemExit(f"no Blender renderer at {src}/research/viz; pass --renderer-src or set DMC_RENDERER_SRC")
    if not python.exists():
        raise SystemExit(f"no renderer interpreter at {python}; pass --renderer-python or set DMC_RENDERER_PYTHON "
                         f"(it needs bpy and blendertoolbox; see research/viz/README.md)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", type=float, default=1.6,
                        help="tet edge length of the beam mesh, mm (the design itself was made on 5)")
    parser.add_argument("--design", type=Path, default=optimize.DESIGN_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--motions", nargs="*", default=None, help="names in the design to do (default: all)")
    parser.add_argument("--look", nargs="*", default=["video"], help="renderer look presets or JSON files")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="renderer look parameters")
    parser.add_argument("--stride", type=int, default=1, help="render every n-th simulated frame")
    parser.add_argument("--fps", type=float, default=None, help="video frame rate (default: real time)")
    parser.add_argument("--azimuth", type=float, default=None,
                        help="camera azimuth in degrees, the same for every motion (default: the renderer chooses per motion)")
    parser.add_argument("--elevation", type=float, default=None)
    parser.add_argument("--resume", action="store_true", help="keep frames already rendered")
    parser.add_argument("--render-only", action="store_true", help="render archives already in --out; no simulation")
    parser.add_argument("--renderer-src", type=Path, default=DEFAULT_RENDERER_SRC)
    parser.add_argument("--renderer-python", type=Path, default=DEFAULT_RENDERER_PYTHON)
    args = parser.parse_args()
    check_renderer(args.renderer_src, args.renderer_python)

    design = json.loads(args.design.read_text())
    controls = optimize.load_controls(args.design)
    names = list(controls) if args.motions is None else args.motions
    unknown = [name for name in names if name not in controls]
    if unknown:
        raise SystemExit(f"not in the design: {unknown}; it has {list(controls)}")
    archives = {name: args.out / f"{slug(name)}.npz" for name in names}

    if not args.render_only:
        problem = optimize.DesignProblem(load_beam(args.mesh, dt=design["dt_s"]), duration=design["duration_s"])
        for name in names:
            measurement = export_motion(problem.specimen, problem.spline(controls[name]), archives[name])
            peak = np.abs(measurement.wrenches).max(axis=0)
            print(f"{name}: {len(measurement.times) + 1} frames in {archives[name]}  "
                  f"(peak |F| {peak[:3].max():.1f} N, peak |T| {peak[3:].max():.0f} N mm)", flush=True)

    for name in names:
        command = render_command(
            archives[name], args.out, python=args.renderer_python, look=tuple(args.look), settings=tuple(args.set),
            stride=args.stride, fps=args.fps, azimuth=args.azimuth, elevation=args.elevation, resume=args.resume)
        print(f"rendering {name} ...", flush=True)
        subprocess.run(command, cwd=args.renderer_src, check=True)
        print(f"wrote {args.out / (slug(name) + '.mp4')}", flush=True)


if __name__ == "__main__":
    main()
