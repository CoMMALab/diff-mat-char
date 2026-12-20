"""Choosing the fixture trajectory that tells the most about the material.

The design variables are the control points of a ``PoseSpline``; the objective is the D-optimal
criterion, ``log det`` of the Fisher information of the wrench trajectory about ``(mu, lam)``;
the constraints are what the rig can take. Every evaluation is one linearized rollout, and the
outer loop needs no derivative of it with respect to the trajectory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from scipy.optimize import Bounds, NonlinearConstraint, minimize

from diff_mat_char.experiment_design import information, sensitivities
from diff_mat_char.experiment_design.observations import MINI40_SI_40_2, N_MM_PER_N_M, SensorNoise
from diff_mat_char.experiment_design.specimen import Specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline


@dataclass(frozen=True)
class Limits:
    """What a trajectory must stay inside. Forces in N, torques in N*mm, speeds in mm/s."""

    force: tuple[float, float, float]  # |Fx|, |Fy|, |Fz| at the sensor
    torque: tuple[float, float, float]  # |Tx|, |Ty|, |Tz| at the sensor
    speed: float  # of the fixture's reference point
    acceleration: float

    @property
    def wrench(self) -> np.ndarray:
        return np.array(self.force + self.torque)


#: The rig's limits (``~/fi-comp-design/real_world_rig/rig_config.yaml``). Wrench: its
#: ``safety.force_limit``, 15 / 15 / 25 N and 1 N*m per axis. Motion: its ``contact`` limits,
#: 0.02 m/s and 0.05 m/s^2, the ones it uses whenever the sensor is in the load path; the
#: free-space limits (2 m/s, 2 m/s^2) do not apply with a specimen attached.
RIG_LIMITS = Limits(
    force=(15.0, 15.0, 25.0),
    torque=(1.0 * N_MM_PER_N_M,) * 3,
    speed=20.0,
    acceleration=50.0,
)

CONSTRAINT_NAMES = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz", "speed", "acceleration")


class Evaluation(NamedTuple):
    """One trajectory, simulated and scored."""

    control: np.ndarray  # (n, 6)
    log_det: float
    information: np.ndarray  # (2, 2)
    #: Largest use of each limit over the trajectory, as a fraction of it; ``CONSTRAINT_NAMES`` order.
    usage: np.ndarray  # (8,)
    wrenches: np.ndarray  # (K, 6)
    #: False when the rollout itself failed (the solver did not converge); nothing else is then valid.
    simulated: bool = True

    @property
    def feasible(self) -> bool:
        return self.simulated and bool(np.all(self.usage <= 1.0))


@dataclass
class DesignProblem:
    """A specimen, a time budget and the rig's limits: everything but the trajectory."""

    specimen: Specimen
    duration: float
    control_points: int = 3
    noise: SensorNoise = MINI40_SI_40_2
    limits: Limits = RIG_LIMITS
    #: Box on every control point: (translation x, y, z in mm; rotation x, y, z in rad). The pose
    #: stays inside the convex hull of the control points, so this bounds the pose itself. It keeps
    #: the search where the mesh and the model are trusted; the rig's limits are the constraints.
    lower: np.ndarray = field(default_factory=lambda: np.array([-8.0, -8.0, -2.0, -0.5, -0.5, -0.8]))
    upper: np.ndarray = field(default_factory=lambda: np.array([8.0, 8.0, 4.0, 0.5, 0.5, 0.8]))
    solver: object = None
    evaluations: list = field(default_factory=list)

    def spline(self, control) -> PoseSpline:
        return PoseSpline(jnp.asarray(np.reshape(control, (self.control_points, 6))), self.duration)

    def motion_usage(self, spline: PoseSpline) -> tuple[float, float]:
        """Largest speed and acceleration of the fixture's reference point, as fractions of the limits."""
        dt = float(self.specimen.problem.solver.dt)
        times = np.concatenate([[0.0], spline.step_times(dt)])
        translation = np.asarray(spline.poses(times))[:, :3]
        velocity = np.diff(translation, axis=0) / dt
        acceleration = np.diff(np.vstack([np.zeros(3), velocity]), axis=0) / dt
        return (float(np.linalg.norm(velocity, axis=1).max()) / self.limits.speed,
                float(np.linalg.norm(acceleration, axis=1).max()) / self.limits.acceleration)

    def evaluate(self, control) -> Evaluation:
        """Simulate the trajectory with these control points and score it. Every call is recorded."""
        control = np.reshape(np.asarray(control, dtype=np.float64), (self.control_points, 6)).copy()
        spline = self.spline(control)
        speed, acceleration = self.motion_usage(spline)
        try:
            result = sensitivities.tangent_sensitivities(self.specimen, spline, solver=self.solver)
        except (RuntimeError, FloatingPointError):
            evaluation = Evaluation(control, float("-inf"), np.zeros((2, 2)),
                                    np.full(len(CONSTRAINT_NAMES), np.inf), np.zeros((0, 6)), simulated=False)
        else:
            info = information.fisher_information(result.jacobian, self.noise)
            wrench_usage = np.abs(result.wrenches).max(axis=0) / self.limits.wrench
            evaluation = Evaluation(control, information.log_det(info), info,
                                    np.concatenate([wrench_usage, [speed, acceleration]]), result.wrenches)
        self.evaluations.append(evaluation)
        return evaluation

    def best_feasible(self) -> Evaluation | None:
        feasible = [e for e in self.evaluations if e.feasible]
        return max(feasible, key=lambda e: e.log_det) if feasible else None


def manual_baselines(control_points: int = 3) -> dict[str, np.ndarray]:
    """Trajectories a person would try first, as control points: ramp to one pose and hold it.

    Both stay well inside the rig's limits on the beam (the pull uses 83% of the axial force
    limit), so they are fair comparisons, not strawmen held back by an arbitrary amplitude.
    """
    hold = lambda pose: np.tile(np.asarray(pose, dtype=np.float64), (control_points, 1))  # noqa: E731
    return {
        "axial pull": hold([0.0, 0.0, 3.0, 0.0, 0.0, 0.0]),
        "pull with twist": hold([0.0, 0.0, 3.0, 0.0, 0.0, 0.6]),
    }


def save_design(path, problem: DesignProblem, evaluations: dict[str, Evaluation]) -> None:
    """Write named trajectories and their scores as JSON (control points, log det, limit usage)."""
    beta = sensitivities.material_parameters(problem.specimen)
    record = {
        "duration_s": problem.duration,
        "dt_s": float(problem.specimen.problem.solver.dt),
        "vertices": int(problem.specimen.rest_positions.shape[0]),
        "parameters": {"mu": beta[0], "lam": beta[1]},
        "noise_sigma": np.asarray(problem.noise.sigma).tolist(),
        "limits": {"force_N": list(problem.limits.force), "torque_Nmm": list(problem.limits.torque),
                   "speed_mm_s": problem.limits.speed, "acceleration_mm_s2": problem.limits.acceleration},
        "trajectories": {
            name: {
                "control": e.control.tolist(),
                "log_det": e.log_det,
                "standard_errors": information.standard_errors(e.information).tolist(),
                "usage": dict(zip(CONSTRAINT_NAMES, e.usage.tolist())),
                "feasible": e.feasible,
            }
            for name, e in evaluations.items()
        },
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(record, indent=2) + "\n")


def load_controls(path) -> dict[str, np.ndarray]:
    """The control points of every trajectory in a ``save_design`` file."""
    record = json.loads(Path(path).read_text())
    return {name: np.asarray(entry["control"]) for name, entry in record["trajectories"].items()}


def optimize_trajectory(problem: DesignProblem, start, *, max_evaluations: int = 300,
                        initial_radius: float = 0.15, verbose: bool = False) -> Evaluation:
    """Maximize ``log det`` of the information over the control points, inside the limits.

    ``max_evaluations`` is the budget given to the optimizer; it has been seen to run up to a
    quarter past it before stopping.

    COBYQA: a derivative-free trust-region method that models the objective and the constraints
    from the simulations it has run. It works in the unit box (each control-point component
    scaled by its bounds), so one trust-region radius suits millimetres and radians alike. The
    method may probe infeasible trajectories on the way; what is returned is the best trajectory
    that was actually simulated and found inside every limit, never an extrapolated one.
    """
    lower = np.tile(problem.lower, problem.control_points)
    span = np.tile(problem.upper - problem.lower, problem.control_points)
    to_control = lambda unit: lower + span * np.clip(unit, 0.0, 1.0)  # noqa: E731
    cache: dict = {}

    def evaluated(unit) -> Evaluation:
        key = np.asarray(unit).tobytes()
        if key not in cache:
            cache[key] = problem.evaluate(to_control(unit))
            if verbose:
                e = cache[key]
                print(f"  eval {len(problem.evaluations):4d}: log det {e.log_det:9.4f}  "
                      f"max usage {e.usage.max():6.3f} ({CONSTRAINT_NAMES[int(np.argmax(e.usage))]})", flush=True)
        return cache[key]

    # A failed simulation has no score; give the optimizer a poor finite one so it backs away.
    floor = evaluated((np.reshape(start, -1) - lower) / span).log_det - 50.0
    objective = lambda unit: -max(evaluated(unit).log_det, floor)  # noqa: E731
    usage = lambda unit: np.minimum(evaluated(unit).usage, 10.0)  # noqa: E731
    minimize(
        objective, (np.reshape(start, -1) - lower) / span, method="COBYQA",
        bounds=Bounds(np.zeros_like(lower), np.ones_like(lower)),
        constraints=[NonlinearConstraint(usage, -np.inf, 1.0)],
        options={"maxfev": max_evaluations, "initial_tr_radius": initial_radius, "final_tr_radius": 1e-3},
    )
    best = problem.best_feasible()
    if best is None:
        raise RuntimeError("no simulated trajectory was inside the limits; start from a feasible one")
    return best


DESIGN_PATH = Path(__file__).resolve().parents[3] / "assets" / "designs" / "beam_d_optimal.json"


def main() -> None:
    import argparse

    from diff_mat_char.experiment_design.specimen import load_beam

    parser = argparse.ArgumentParser(description="Optimize the beam's fixture trajectory for D-optimality.")
    parser.add_argument("--mesh", type=float, default=5.0, help="tet edge length of the beam mesh, mm")
    parser.add_argument("--duration", type=float, default=2.0, help="trajectory length, s")
    parser.add_argument("--dt", type=float, default=2.0e-2, help="time step, s")
    parser.add_argument("--evaluations", type=int, default=300, help="optimizer budget, in simulated trajectories")
    parser.add_argument("--start", type=Path, default=None,
                        help="a design file whose 'optimized' trajectory to start from (default: pull with twist)")
    parser.add_argument("--out", type=Path, default=DESIGN_PATH)
    args = parser.parse_args()

    problem = DesignProblem(load_beam(args.mesh, dt=args.dt), duration=args.duration)
    baselines = manual_baselines(problem.control_points)
    scored = {name: problem.evaluate(control) for name, control in baselines.items()}
    start = load_controls(args.start)["optimized"] if args.start else baselines["pull with twist"]
    scored["optimized"] = optimize_trajectory(problem, start, max_evaluations=args.evaluations, verbose=True)
    save_design(args.out, problem, scored)
    for name, e in scored.items():
        errors = information.standard_errors(e.information)
        print(f"{name:16s} log det {e.log_det:8.4f}  se(mu) {errors[0]:.2e}  se(lam) {errors[1]:.2e}  "
              f"largest limit use {e.usage.max():.3f} ({CONSTRAINT_NAMES[int(np.argmax(e.usage))]})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
