"""Co-design of the specimen's shape and the fixture's trajectory.

Two optimizers already exist, one per half of the design: ``optimize_geometry`` climbs
``log det`` in the neural field's weights by gradient, and Thrust 1's COBYQA
(``experiment_design.optimize.optimize_trajectory``) searches the pose spline's control points
without derivatives. The joint design alternates them: a trajectory phase on a mesh of the
current shape, then a geometry phase under the trajectory just found, and again.

The trajectory phase here differs from Thrust 1's in two ways, both because the result has to
hold on meshes other than the one it was found on:

* it also keeps the stretch limit (over the designable part of the specimen), which Thrust 1's
  problem does not know about;
* it aims a little inside the wrench and stretch limits (the same targets as the geometry
  phase), because a trajectory tuned to sit exactly on a limit on one mesh is over it on the
  next.

    uv run python -m diff_mat_char.geometry_design.codesign --rounds 2
    uv run python -m diff_mat_char.geometry_design.codesign --compare
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import jax
import numpy as np

from diff_mat_char.experiment_design import information, optimize, sensitivities
from diff_mat_char.geometry_design import constraints, sdf, tetmesh
from diff_mat_char.geometry_design import optimize_geometry as geometry

DESIGNS = geometry.DESIGNS
JOINT_PATH = DESIGNS / "joint_d_optimal.npz"
BAR_TRAJECTORY_PATH = DESIGNS / "bar_trajectory_d_optimal.json"

#: Names of the constraints a shape's trajectory problem reports, in order.
CONSTRAINT_NAMES = optimize.CONSTRAINT_NAMES + ("stretch",)


@dataclass
class ShapeDesignProblem(optimize.DesignProblem):
    """Thrust 1's trajectory problem on a specimen made from a field, with the stretch limit.

    ``usage`` of an evaluation has nine entries (``CONSTRAINT_NAMES``): the six wrench
    components and the stretch are measured against their *targets* (the limit times
    ``wrench_target``; ``stretch_target``), so ``feasible`` here means inside the targets. The
    hard limits themselves are checked on fresh meshes by ``optimize_geometry.assess``.
    """

    config: sdf.SDFConfig = field(default_factory=sdf.SDFConfig)
    wrench_target: float = 0.97
    stretch_target: float = 1.45

    def evaluate(self, control) -> optimize.Evaluation:
        control = np.reshape(np.asarray(control, dtype=np.float64), (self.control_points, 6)).copy()
        spline = self.spline(control)
        speed, acceleration = self.motion_usage(spline)
        try:
            result = sensitivities.tangent_sensitivities(self.specimen, spline, solver=self.solver)
            stretch = constraints.trajectory_stretch(self.specimen, spline, self.solver, config=self.config)
        except (RuntimeError, FloatingPointError):
            evaluation = optimize.Evaluation(control, float("-inf"), np.zeros((2, 2)),
                                             np.full(len(CONSTRAINT_NAMES), np.inf), np.zeros((0, 6)),
                                             simulated=False)
        else:
            info = information.fisher_information(result.jacobian, self.noise)
            wrench_use = constraints.wrench_usage(result.wrenches, self.limits.wrench) / self.wrench_target
            # The stretch is 1 at rest: measure the excess over 1 against the target's.
            stretch_use = (stretch - 1.0) / (self.stretch_target - 1.0)
            evaluation = optimize.Evaluation(control, information.log_det(info), info,
                                             np.concatenate([wrench_use, [speed, acceleration, stretch_use]]),
                                             result.wrenches)
        self.evaluations.append(evaluation)
        return evaluation


def optimize_shape_trajectory(config: sdf.SDFConfig, params, start, options: geometry.Options = geometry.Options(),
                              *, evaluations: int = 150, initial_radius: float = 0.1, log=print):
    """``(best, start)``: the best trajectory found for this shape, on one fresh mesh of it, inside
    every target, and the starting trajectory as evaluated on that same mesh.

    Starts from ``start`` (control points). If ``start`` is itself outside a target on this
    mesh, the search still runs: COBYQA moves towards feasibility first.
    """
    built = tetmesh.build_specimen(config, params, edge_length=options.edge_length,
                                   grid_spacing=min(2.5, options.edge_length), dt=options.dt,
                                   quadratic=options.quadratic)
    problem = ShapeDesignProblem(built.specimen, duration=options.duration, noise=options.noise, limits=options.rig,
                                 config=config, wrench_target=options.wrench_target,
                                 stretch_target=options.stretch_target)
    first = problem.evaluate(start)
    log(f"  trajectory phase: start log det {first.log_det:.3f}, largest use of a target "
        f"{first.usage.max():.3f} ({CONSTRAINT_NAMES[int(np.argmax(first.usage))]})")
    best = optimize.optimize_trajectory(problem, start, max_evaluations=evaluations, initial_radius=initial_radius)
    log(f"  trajectory phase: {len(problem.evaluations)} trajectories simulated; best inside the targets "
        f"log det {best.log_det:.3f}, largest use {best.usage.max():.3f} "
        f"({CONSTRAINT_NAMES[int(np.argmax(best.usage))]})")
    return best, first


@dataclass
class Design:
    """A shape and a trajectory."""

    config: sdf.SDFConfig
    params: list
    control: np.ndarray  # (n, 6)


def save_design(path, design: Design, record: dict | None = None) -> None:
    """The field's weights to ``path`` (``.npz``) and the control points, with ``record``, beside it (``.json``)."""
    path = Path(path)
    sdf.save(path, design.config, design.params)
    path.with_suffix(".json").write_text(json.dumps(
        {"control": np.asarray(design.control).tolist(), **(record or {})}, indent=1))


def load_design(path) -> Design:
    path = Path(path)
    config, params = sdf.load(path)
    control = np.asarray(json.loads(path.with_suffix(".json").read_text())["control"])
    return Design(config, params, control)


def codesign(design: Design, options: geometry.Options = geometry.Options(), *, rounds: int = 2,
             trajectory_evaluations: int = 120, geometry_evaluations: int = 50, geometry_first: bool = False,
             log=print, checkpoint=None) -> tuple[Design, list[dict]]:
    """Alternate trajectory and geometry phases, ``rounds`` times, ending with a trajectory phase.
    With ``geometry_first`` the first trajectory phase is left out (to continue a saved design).

    Returns the final design and one record per phase. Every phase starts from the last design
    that was inside every target, so the result is too. ``checkpoint(design, phases)`` is called
    after every phase.
    """
    phases: list[dict] = []

    def trajectory_phase(current: Design) -> Design:
        started = time.perf_counter()
        best, first = optimize_shape_trajectory(current.config, current.params, current.control, options,
                                                evaluations=trajectory_evaluations, log=log)
        phases.append({"phase": "trajectory", "start_log_det": first.log_det, "start_usage": first.usage.tolist(),
                       "log_det": best.log_det, "usage": best.usage.tolist(),
                       "seconds": time.perf_counter() - started})
        return Design(current.config, current.params, best.control)

    def geometry_phase(current: Design) -> Design:
        started = time.perf_counter()
        phase_options = dataclasses.replace(options, evaluations=geometry_evaluations, updates=geometry_evaluations)
        result = geometry.optimize_geometry(current.config, current.params, current.control, phase_options, log=log)
        phases.append({"phase": "geometry", "start_log_det": result.history[0]["log_det"],
                       "log_det": result.best["log_det"], "usage": result.best["usage"],
                       "stretch": result.best["stretch"], "volume": result.best["volume"],
                       "evaluations": len(result.history), "seconds": time.perf_counter() - started})
        return Design(current.config, result.params, current.control)

    order = [("trajectory", trajectory_phase), ("geometry", geometry_phase)] * rounds
    order.append(("trajectory", trajectory_phase))
    if geometry_first:  # the design given already has a trajectory tuned to its shape
        order = order[1:]
    for index, (name, phase) in enumerate(order):
        log(f"phase {index + 1} of {len(order)}: {name}")
        design = phase(design)
        if checkpoint is not None:
            checkpoint(design, phases)
    return design, phases


def compare_designs(designs: dict[str, Design], options: geometry.Options = geometry.Options(), *,
                    edge_length: float, repeats: int = 3, log=print) -> dict:
    """Every design on ``repeats`` fresh meshes of size ``edge_length``, against the hard limits.

    Per design: the per-mesh figures, the mean and standard deviation of ``log det`` and whether
    every mesh was inside every limit.
    """
    out = {}
    for name, design in designs.items():
        rows = []
        for index in range(repeats):
            result = geometry.assess(design.config, design.params, design.control, options, edge_length=edge_length)
            rows.append({"log_det": result.log_det, "usage": float(result.usage.max()), "stretch": result.stretch,
                         "vertices": result.vertices, "violations": result.violations,
                         "standard_errors": np.sqrt(np.diag(np.linalg.inv(result.information))).tolist(),
                         "volume": result.geometry.volume_fraction})
            log(f"  {edge_length:g} mm {name:28s} mesh {index}: log det {result.log_det:.3f}  use {rows[-1]['usage']:.3f}  "
                f"stretch {result.stretch:.3f}" + ("" if result.feasible else f"  VIOLATES: {'; '.join(result.violations)}"))
        values = np.array([row["log_det"] for row in rows])
        out[name] = {"meshes": rows, "mean": float(values.mean()),
                     "sd": float(values.std(ddof=1)) if repeats > 1 else float("nan"),
                     "low": float(values.min()), "high": float(values.max()),
                     "feasible": all(not row["violations"] for row in rows)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--trajectory-evaluations", type=int, default=120)
    parser.add_argument("--geometry-evaluations", type=int, default=50)
    parser.add_argument("--edge-length", type=float, default=2.5)
    parser.add_argument("--stretch-target", type=float, default=1.42)
    parser.add_argument("--start", type=Path, default=geometry.GEOMETRY_PATH,
                        help="saved geometry to start from (default: the geometry-only design)")
    parser.add_argument("--resume", action="store_true",
                        help="--start is a design saved by this script: continue it, geometry phase first")
    parser.add_argument("--bar-only", action="store_true",
                        help="do not co-design: optimize the trajectory alone, for the bar, and save it")
    parser.add_argument("--compare", action="store_true",
                        help="do not optimize: compare the saved designs on fresh meshes at 2.5 and 1.6 mm")
    parser.add_argument("--out", type=Path, default=JOINT_PATH)
    args = parser.parse_args()
    options = geometry.Options(edge_length=args.edge_length, stretch_target=args.stretch_target)
    thrust_1 = optimize.load_controls(optimize.DESIGN_PATH)["optimized"]
    config = sdf.SDFConfig()
    bar = sdf.init_params(config, jax.random.PRNGKey(0))

    if args.bar_only:
        best, _ = optimize_shape_trajectory(config, bar, thrust_1, options, evaluations=args.trajectory_evaluations)
        BAR_TRAJECTORY_PATH.write_text(json.dumps(
            {"control": best.control.tolist(), "log_det": best.log_det, "usage": best.usage.tolist(),
             "edge_length": args.edge_length, "constraints": list(CONSTRAINT_NAMES)}, indent=1))
        print(f"wrote {BAR_TRAJECTORY_PATH}")
        return

    if args.compare:
        shape_config, shape = sdf.load(geometry.GEOMETRY_PATH)
        joint = load_design(args.out)
        bar_control = np.asarray(json.loads(BAR_TRAJECTORY_PATH.read_text())["control"])
        designs = {
            "bar, Thrust 1 trajectory": Design(config, bar, thrust_1),
            "bar, its best trajectory": Design(config, bar, bar_control),
            "optimized shape, Thrust 1 trajectory": Design(shape_config, shape, thrust_1),
            "joint design": joint,
        }
        record = json.loads(args.out.with_suffix(".json").read_text())
        record["comparison"] = {}
        for size, repeats in ((2.5, 5), (1.6, 3)):
            result = compare_designs(designs, options, edge_length=size, repeats=repeats)
            for name, row in result.items():
                print(f"{size:g} mm  {name:38s} log det {row['mean']:.3f} +- {row['sd']:.3f}  "
                      f"inside every limit: {row['feasible']}")
            record["comparison"][f"{size:g}"] = result
            args.out.with_suffix(".json").write_text(json.dumps(record, indent=1))
        return

    start_config, start_params = sdf.load(args.start)
    start = Design(start_config, start_params, thrust_1)
    earlier = []
    if args.resume:  # a design saved by this script: its own trajectory, and its phases so far
        start = load_design(args.start)
        earlier = json.loads(args.start.with_suffix(".json").read_text()).get("phases", [])

    def checkpoint(design, phases):
        save_design(args.out, design, {"phases": earlier + phases, "edge_length": args.edge_length,
                                       "stretch_target": args.stretch_target})

    design, phases = codesign(start, options, rounds=args.rounds, trajectory_evaluations=args.trajectory_evaluations,
                              geometry_evaluations=args.geometry_evaluations, geometry_first=args.resume,
                              checkpoint=checkpoint)
    for phase in phases:
        print(f"{phase['phase']:10s} log det {phase['log_det']:.3f}  ({phase['seconds'] / 60:.0f} min)")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
