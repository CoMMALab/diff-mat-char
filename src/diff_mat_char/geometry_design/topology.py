"""Topology optimization of the density field for information.

    uv run python -m diff_mat_char.geometry_design.topology [--spacing 5] [--out assets/designs/t4_topology.npz]

Maximizes ``log det`` of the density model (``density``) under a trajectory, at the bar's volume,
with the projection sharpened in stages (continuation in ``beta``). What comes out is a density
field and a density-model ``log det``, labelled as such: a design's performance is measured only
on the solid reconstructed from the field.

The method is plain and its merit cannot go down inside a stage:

* merit = ``log det`` minus the rig's wrench-limit cost and the stretch cost of the elements of
  the designable part that are more than half full (the same costs, read on the same part of
  the specimen, as the shape optimizer);
* a step moves every design variable by at most ``move`` along the merit's gradient, then a
  uniform shift, found by bisection, puts the physical volume back on the bar's;
* a step that lowers the merit is not taken, and ``move`` is halved; a step that is taken lets
  it grow again. A stage ends after its iterations or when ``move`` falls below ``move_floor``.

Raising ``beta`` changes the physical field, so the merit is measured afresh at the start of
every stage; "non-decreasing" is a statement about each stage.

``--joint`` alternates (``joint``): from a saved field and its trajectory, the trajectory is
re-optimized on the density model of that field (``DensityTrajectoryProblem``), then the field
under the new trajectory through the last continuation stages, for a number of rounds.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from diff_mat_char.experiment_design import information, rollout, sensitivities
from diff_mat_char.experiment_design import optimize as trajectories
from diff_mat_char.geometry_design import constraints, density, information_gradient, sdf
from diff_mat_char.geometry_design import optimize_geometry as geometry

DEFAULT_OUT = Path("assets/designs/t4_topology.npz")


@dataclass(frozen=True)
class TopologyOptions:
    spacing: float = 5.0
    a_min: float = 1.0e-3
    exponent: float = 3.0
    filter_radius: float | None = None
    betas: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    iterations: int = 12  # per stage
    move: float = 0.1  # the largest change of a design variable in one step
    move_floor: float = 2.0e-3
    volume_tolerance: float = 1.0e-4  # of the bar's volume

    def density_options(self, beta: float, dt: float) -> density.DensityOptions:
        return density.DensityOptions(spacing=self.spacing, filter_radius=self.filter_radius, a_min=self.a_min,
                                      exponent=self.exponent, beta=beta, dt=dt)


def at_volume(mesh: density.Background, design: np.ndarray, options: density.DensityOptions, weights,
              tolerance: float = 1.0e-4) -> np.ndarray:
    """``design`` shifted uniformly (and clipped to [0, 1]) so that the physical volume is the bar's."""
    def volume(shift):
        return density.volume_fraction(mesh, density.physical_density(mesh, np.clip(design + shift, 0.0, 1.0), options, weights))

    low, high = -1.0, 1.0
    if not volume(low) <= 1.0 <= volume(high):
        raise RuntimeError(f"the bar's volume is not reachable: fractions {volume(low):.3f} to {volume(high):.3f}")
    for _ in range(60):
        middle = 0.5 * (low + high)
        if volume(middle) < 1.0:
            low = middle
        else:
            high = middle
        if high - low < 1e-12:
            break
    shifted = np.clip(design + 0.5 * (low + high), 0.0, 1.0)
    if abs(volume(0.5 * (low + high)) - 1.0) > tolerance:
        raise RuntimeError("the volume could not be put on the bar's to the tolerance")
    return np.where(mesh.designable, shifted, design)


def evaluate(mesh: density.Background, design: np.ndarray, control, options: density.DensityOptions, weights,
             limits: geometry.Options = geometry.Options()) -> dict:
    """The merit of ``design`` and its gradient in the design variables."""
    rho = density.physical_density(mesh, design, options, weights)
    body = density.specimen(mesh, rho, options)
    # The stretch limit is read where every other backend reads it: on the designable part
    # (``constraints.designable_tets``), and here only on elements that are more than half full.
    full = mesh.tets[(rho > 0.5) & constraints.designable_tets(mesh.config, mesh.points, mesh.tets)]
    gradient = information_gradient.log_det_shape_gradient(
        body, geometry._spline(control, limits),
        wrench_cost=constraints.wrench_limit_cost(limits.rig.wrench, limits.wrench_target, limits.wrench_weight),
        state_cost=constraints.stretch_cost(full, limits.stretch_target, limits.stretch_weight))
    positions = np.asarray(gradient.positions)[:, :len(mesh.points)]
    return {
        "merit": float(gradient.objective), "log_det": float(gradient.log_det),
        "wrench_cost": float(gradient.wrench_cost), "stretch_cost": float(gradient.state_cost),
        "gradient": density.design_gradient(mesh, design, gradient.factor_gradient, options, weights),
        "volume": density.volume_fraction(mesh, rho),
        "grey": float(((rho > 0.05) & (rho < 0.95))[mesh.designable].mean()),
        "usage": float(constraints.wrench_usage(gradient.wrenches, limits.rig.wrench).max()),
        "stretch": float(constraints.max_principal_stretch(mesh.points, full, positions)),
        "rho": rho,
    }


def optimize(control, options: TopologyOptions = TopologyOptions(), *, start: np.ndarray | None = None,
             limits: geometry.Options = geometry.Options(), log=print, checkpoint=None):
    """``(design, history)``: the density design after every continuation stage.

    Starts from the bar (``start`` overrides). ``history`` has one row per evaluation, with the
    stage's ``beta``, the merit, whether the step was taken, and the field's statistics.
    """
    mesh = density.background(sdf.SDFConfig(), options.spacing)
    weights = density.filter_matrix(mesh, options.density_options(1.0, limits.dt).radius)
    design = density.bar_density(mesh) if start is None else np.array(start, dtype=np.float64)
    history = []
    started = time.perf_counter()
    for stage, beta in enumerate(options.betas):
        stage_options = options.density_options(beta, limits.dt)
        design = at_volume(mesh, design, stage_options, weights, options.volume_tolerance)
        current = evaluate(mesh, design, control, stage_options, weights, limits)
        move = options.move

        def row(result, taken, step_move):
            entry = {key: result[key] for key in ("merit", "log_det", "wrench_cost", "stretch_cost", "volume", "grey",
                                                  "usage", "stretch")}
            entry.update(stage=stage, beta=beta, taken=taken, move=step_move, seconds=time.perf_counter() - started)
            history.append(entry)
            log(f"  beta {beta:5.1f}  {'start' if taken is None else 'taken' if taken else 'REFUSED'}  merit {result['merit']:.4f}  "
                f"log det (density model) {result['log_det']:.4f}  volume {result['volume']:.4f}  grey {result['grey']:.3f}  "
                f"use {result['usage']:.3f}  stretch {result['stretch']:.3f}  move {step_move:.4f}  {entry['seconds']:.0f} s")

        row(current, None, move)
        for _ in range(options.iterations):
            if move < options.move_floor:
                break
            gradient = np.where(mesh.designable, current["gradient"], 0.0)
            scale = np.abs(gradient).max()
            if scale == 0.0:
                break
            trial = np.where(mesh.designable, np.clip(design + move * gradient / scale, 0.0, 1.0), design)
            trial = at_volume(mesh, trial, stage_options, weights, options.volume_tolerance)
            result = evaluate(mesh, trial, control, stage_options, weights, limits)
            taken = result["merit"] > current["merit"]
            row(result, taken, move)
            if taken:
                design, current = trial, result
                move = min(options.move, 1.5 * move)
            else:
                move *= 0.5
        if checkpoint is not None:
            checkpoint(design, history, current)
    return design, history, current, mesh


@dataclass
class DensityTrajectoryProblem(trajectories.DesignProblem):
    """Thrust 1's trajectory problem on the density model of one field.

    ``usage`` has nine entries: the six wrench components against ``wrench_target`` of the
    limit, speed, acceleration, and the stretch of the full elements of the designable part
    against ``stretch_target`` (what ``evaluate`` charges). The measures of ``safety`` on the
    bonded faces are not read here: they are properties of the solid and are checked on it.
    """

    limited: np.ndarray | None = None  # corner tets on which the stretch is read
    corners: np.ndarray | None = None
    wrench_target: float = 0.97
    stretch_target: float = 1.45

    def evaluate(self, control) -> trajectories.Evaluation:
        control = np.reshape(np.asarray(control, dtype=np.float64), (self.control_points, 6)).copy()
        spline = self.spline(control)
        speed, acceleration = self.motion_usage(spline)
        try:
            body = self.specimen
            result = sensitivities.tangent_sensitivities(body, spline, solver=self.solver)
            rest = body.rest_positions
            run = rollout.roll_out(body, spline.targets(rest[body.moving_vertices], body.moving_center,
                                                        float(body.problem.solver.dt)), self.solver)
        except (RuntimeError, FloatingPointError):
            evaluation = trajectories.Evaluation(control, float("-inf"), np.zeros((2, 2)), np.full(9, np.inf),
                                             np.zeros((0, 6)), simulated=False)
        else:
            positions = np.asarray(run.positions)[:, :len(self.corners)]
            stretch = constraints.max_principal_stretch(self.corners, self.limited, positions)
            info = information.fisher_information(result.jacobian, self.noise)
            wrench_use = constraints.wrench_usage(result.wrenches, self.limits.wrench) / self.wrench_target
            evaluation = trajectories.Evaluation(
                control, information.log_det(info), info,
                np.concatenate([wrench_use, [speed, acceleration, (stretch - 1.0) / (self.stretch_target - 1.0)]]),
                result.wrenches)
        self.evaluations.append(evaluation)
        return evaluation


TRAJECTORY_NAMES = trajectories.CONSTRAINT_NAMES + ("stretch",)


def trajectory_for(mesh: density.Background, design: np.ndarray, start, options: density.DensityOptions, weights,
                   limits: geometry.Options = geometry.Options(), *, evaluations: int = 60,
                   initial_radius: float = 0.05, log=print):
    """``(best, first)``: the best trajectory found on the density model of ``design``, inside the
    targets, and ``start`` as evaluated on it. ``best`` is ``first`` if nothing better was found."""
    rho = density.physical_density(mesh, design, options, weights)
    full = mesh.tets[(rho > 0.5) & constraints.designable_tets(mesh.config, mesh.points, mesh.tets)]
    problem = DensityTrajectoryProblem(density.specimen(mesh, rho, options), duration=limits.duration,
                                       noise=limits.noise, limits=limits.rig, limited=full, corners=mesh.points,
                                       wrench_target=limits.wrench_target, stretch_target=limits.stretch_target)
    first = problem.evaluate(start)
    log(f"  trajectory phase: start log det (density model) {first.log_det:.4f}, largest use of a target "
        f"{first.usage.max():.3f} ({TRAJECTORY_NAMES[int(np.argmax(first.usage))]})")
    try:
        best = trajectories.optimize_trajectory(problem, start, max_evaluations=evaluations, initial_radius=initial_radius)
    except RuntimeError as error:  # nothing simulated was inside the targets
        log(f"  trajectory phase: {error}; the trajectory is kept")
        return first, first
    if first.usage.max() <= 1.0 and best.log_det <= first.log_det:
        best = first
    log(f"  trajectory phase: {len(problem.evaluations)} trajectories simulated; best inside the targets "
        f"log det (density model) {best.log_det:.4f}, largest use {best.usage.max():.3f} "
        f"({TRAJECTORY_NAMES[int(np.argmax(best.usage))]})")
    return best, first


def joint(design: np.ndarray, control, options: TopologyOptions = TopologyOptions(), *, rounds: int = 2,
          betas: tuple[float, ...] = (16.0, 32.0), evaluations: int = 60,
          limits: geometry.Options = geometry.Options(), log=print, checkpoint=None):
    """Alternate the trajectory and the density field. ``(design, control, history, final, mesh, rounds)``.

    Starts from a field that has been through the whole continuation (``optimize``) and the
    trajectory it was optimized under. A round re-optimizes the trajectory on the density model
    of the field at the last ``beta``, then the field under that trajectory through ``betas``
    (the end of the continuation again: the field stays near black-and-white). ``history`` is
    the field stages' history, with ``stage`` numbered across rounds so that
    ``monotone_within_stages`` reads it; ``rounds`` records each trajectory phase.
    """
    mesh = density.background(sdf.SDFConfig(), options.spacing)
    weights = density.filter_matrix(mesh, options.density_options(1.0, limits.dt).radius)
    last = options.density_options(options.betas[-1], limits.dt)
    stage_options = dataclasses.replace(options, betas=tuple(betas))
    design = np.array(design, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    history, record, final = [], [], None
    for index in range(rounds):
        log(f"round {index + 1} of {rounds}")
        best, first = trajectory_for(mesh, at_volume(mesh, design, last, weights, options.volume_tolerance), control,
                                     last, weights, limits, evaluations=evaluations, log=log)
        control = np.asarray(best.control)
        design, stages, final, _ = optimize(control, stage_options, start=design, limits=limits, log=log)
        for entry in stages:
            entry["stage"] += index * len(betas)
            entry["round"] = index
        history.extend(stages)
        record.append({"trajectory_start_log_det": float(first.log_det), "trajectory_start_use": float(first.usage.max()),
                       "trajectory_log_det": float(best.log_det), "trajectory_use": float(best.usage.max()),
                       "field_log_det": final["log_det"], "field_merit": final["merit"], "grey": final["grey"],
                       "control": control.tolist()})
        if checkpoint is not None:
            checkpoint(design, control, history, final)
    return design, control, history, final, mesh, record


def monotone_within_stages(history: list[dict]) -> bool:
    """Whether the merit of the steps that were taken never went down inside a stage."""
    last = {}
    for entry in history:
        if entry["taken"] is False:
            continue
        if entry["stage"] in last and entry["merit"] < last[entry["stage"]]:
            return False
        last[entry["stage"]] = entry["merit"]
    return True


def save(path, design: np.ndarray, options: TopologyOptions, control, history, final, mesh, **extra) -> None:
    path = Path(path)
    np.savez(path, design=design, rho=final["rho"], spacing=np.array(options.spacing))
    path.with_suffix(".json").write_text(json.dumps({
        "what": "a density field and the density MODEL's log det; not a design's performance",
        "options": asdict(options), "control": np.asarray(control).tolist(),
        "log_det_density_model": final["log_det"], "merit": final["merit"], "volume": final["volume"],
        "grey_fraction": final["grey"], "usage": final["usage"], "stretch_of_full_elements": final["stretch"],
        "variables": int(mesh.designable.sum()), "monotone_within_stages": monotone_within_stages(history),
        "history": history, **extra}, indent=1))


def main() -> None:
    from diff_mat_char.geometry_design import designs

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spacing", type=float, default=5.0)
    parser.add_argument("--a-min", type=float, default=1.0e-3)
    parser.add_argument("--iterations", type=int, default=12, help="per continuation stage")
    parser.add_argument("--betas", type=float, nargs="*", default=[1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--joint", action="store_true",
                        help="alternate with the trajectory, from the field saved at --start")
    parser.add_argument("--start", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--evaluations", type=int, default=60, help="trajectories per round")
    args = parser.parse_args()
    options = TopologyOptions(spacing=args.spacing, a_min=args.a_min, iterations=args.iterations,
                              betas=tuple(args.betas))
    if args.joint:
        out = args.out if args.out != DEFAULT_OUT else DEFAULT_OUT.with_name("t4_topology_joint.npz")
        saved = json.loads(args.start.with_suffix(".json").read_text())
        started = time.perf_counter()
        grid = density.background(sdf.SDFConfig(), options.spacing)

        def keep(design, control, history, current):
            save(out.with_name(out.stem + "_partial.npz"), design, options, control, history, current, grid)

        design, control, history, final, mesh, rounds = joint(
            np.load(args.start)["design"], saved["control"], options, rounds=args.rounds,
            evaluations=args.evaluations, checkpoint=keep)
        save(out, design, options, control, history, final, mesh, rounds=rounds, started_from=str(args.start),
             started_from_log_det_density_model=saved["log_det_density_model"],
             seconds=time.perf_counter() - started)
        print(f"wrote {out}: density-model log det {final['log_det']:.3f} (start {saved['log_det_density_model']:.3f}), "
              f"volume {final['volume']:.4f}, grey fraction {final['grey']:.3f}, merit non-decreasing within stages: "
              f"{monotone_within_stages(history)}")
        return
    control = designs.load_bar_trajectory()

    def checkpoint(design, history, current):
        save(args.out.with_name(args.out.stem + "_partial.npz"), design, options, control, history, current,
             density.background(sdf.SDFConfig(), options.spacing))

    design, history, final, mesh = optimize(control, options, checkpoint=checkpoint)
    save(args.out, design, options, control, history, final, mesh)
    print(f"wrote {args.out}: density-model log det {final['log_det']:.3f}, volume {final['volume']:.4f}, "
          f"grey fraction {final['grey']:.3f}, merit non-decreasing within stages: {monotone_within_stages(history)}")


if __name__ == "__main__":
    main()
