"""What the force/torque sensor on the driven fixture reads: a six-axis wrench per time step.

The wrench is ``(Fx, Fy, Fz, Tx, Ty, Tz)``: the force (N) and torque (N*mm, the unit system's
own) that the specimen exerts on the fixture, taken about the centre of the driven face and
expressed in the sensor frame. That frame has its origin at the face centre, x and y parallel
to the face and z along the bar at rest, and it moves with the fixture.

Only the specimen is modelled. A real sensor also carries the fixture plate between itself and
the specimen, whose weight and inertia change with the pose; that has to be compensated in the
measured data before it is compared with these wrenches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from diff_vbd.setup.problem_builder import initial_state
from diff_vbd.solver.reactions import reaction_forces

from diff_mat_char.experiment_design import rollout
from diff_mat_char.experiment_design.specimen import Specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline, rotation_matrix

N_MM_PER_N_M = 1000.0


@dataclass(frozen=True)
class SensorNoise:
    """Independent Gaussian noise per wrench axis. ``sigma`` is ``(6,)``: N for forces, N*mm for torques."""

    sigma: np.ndarray

    @property
    def covariance(self) -> np.ndarray:
        return np.diag(np.asarray(self.sigma, dtype=np.float64) ** 2)

    @property
    def precision(self) -> np.ndarray:
        return np.diag(1.0 / np.asarray(self.sigma, dtype=np.float64) ** 2)

    def sample(self, rng: np.random.Generator, shape=()) -> np.ndarray:
        return rng.normal(size=tuple(shape) + (6,)) * np.asarray(self.sigma)


#: Placeholder until the rig's noise floor is measured: one resolution step of the ATI Mini40
#: SI-40-2 per axis (1/100 N in Fx and Fy, 1/50 N in Fz, 1/4000 N*m in each torque).
MINI40_SI_40_2 = SensorNoise(np.array([0.01, 0.01, 0.02, 0.25, 0.25, 0.25]))


def body_reactions(specimen: Specimen, run: rollout.Rollout) -> np.ndarray:
    """Constraint reactions on the body at the end of every step, ``(K, V, 3)``.

    The full residual of the implicit-Euler step: elastic force plus the discrete inertia force
    against the step's inertial target, which carries gravity. Zero at free vertices of a
    converged step.
    """
    problem = specimen.problem
    dt = problem.solver.dt
    acceleration = problem.solver.external_acceleration
    out = []
    for k in range(1, run.positions.shape[0]):
        previous = jnp.asarray(run.positions[k - 1])
        target = previous + dt * jnp.asarray(run.velocities[k - 1]) + dt**2 * acceleration
        state = initial_state(problem, position=run.positions[k], velocity=run.velocities[k])
        out.append(np.asarray(reaction_forces(problem, state, previous_position=previous, inertial_target=target)))
    return np.stack(out)


def world_wrenches(reactions, positions, vertices, centers) -> np.ndarray:
    """Wrench the body exerts on whatever holds ``vertices``, about ``centers``, in world axes.

    ``reactions`` and ``positions`` are ``(K, V, 3)``, ``centers`` is ``(K, 3)`` or ``(3,)``.
    The reactions are forces on the body, so the wrench on the holder is their negative.
    """
    force_on_body = reactions[:, vertices]
    arms = positions[:, vertices] - np.reshape(centers, (-1, 1, 3))
    force = -force_on_body.sum(axis=1)
    torque = -np.cross(arms, force_on_body).sum(axis=1)
    return np.concatenate([force, torque], axis=1)


def to_sensor_frame(specimen: Specimen, reactions, positions, poses) -> np.ndarray:
    """Body reactions ``(K, V, 3)`` to sensor readings ``(K, 6)``, for the fixture ``poses`` ``(K, 6)``.

    Linear in ``reactions``: the driven vertices are where the pose puts them whatever the
    material, so the same map takes the derivative of the reactions to that of the reading.
    """
    poses = np.asarray(poses)
    centers = specimen.moving_center + poses[:, :3]
    world = world_wrenches(np.asarray(reactions), positions, specimen.moving_vertices, centers)
    rotations = np.asarray(rotation_matrix(poses[:, 3:]))  # sensor axes as columns, in world axes
    force = np.einsum("kji,kj->ki", rotations, world[:, :3])
    torque = np.einsum("kji,kj->ki", rotations, world[:, 3:])
    return np.concatenate([force, torque], axis=1)


def to_sensor_frame_transpose(specimen: Specimen, wrench_bars, positions, poses) -> np.ndarray:
    """The transpose of ``to_sensor_frame``: cotangents of readings ``(K, 6)`` to cotangents of
    the body reactions ``(K, V, 3)``. Non-zero on the driven face only."""
    poses = np.asarray(poses)
    wrench_bars = np.asarray(wrench_bars)
    vertices = specimen.moving_vertices
    centers = specimen.moving_center + poses[:, :3]
    rotations = np.asarray(rotation_matrix(poses[:, 3:]))
    force = np.einsum("kij,kj->ki", rotations, wrench_bars[:, :3])  # back to world axes
    torque = np.einsum("kij,kj->ki", rotations, wrench_bars[:, 3:])
    arms = positions[:, vertices] - centers[:, None, :]
    out = np.zeros(positions.shape)
    # reading = -(sum r, sum arm x r): so r_bar = -(force_bar + torque_bar x arm).
    out[:, vertices] = -(force[:, None, :] + np.cross(torque[:, None, :], arms))
    return out


def sensor_wrenches(specimen: Specimen, run: rollout.Rollout, poses) -> np.ndarray:
    """The sensor reading at the end of every step, ``(K, 6)``, for the fixture ``poses`` ``(K, 6)``."""
    return to_sensor_frame(specimen, body_reactions(specimen, run), run.positions[1:], poses)


class Measurement(NamedTuple):
    """A simulated experiment: the fixture trajectory and what the sensor reads along it."""

    times: np.ndarray  # (K,) end-of-step times, s
    poses: np.ndarray  # (K, 6)
    wrenches: np.ndarray  # (K, 6) sensor frame, N and N*mm
    run: rollout.Rollout


def measure(specimen: Specimen, spline: PoseSpline, solver=None, *, observer=None) -> Measurement:
    """Drive the fixture along ``spline`` from rest and read the sensor at every step."""
    dt = float(specimen.problem.solver.dt)
    times = spline.step_times(dt)
    poses = np.asarray(spline.poses(times))
    rest = specimen.rest_positions
    targets = np.asarray(spline.targets(rest[specimen.moving_vertices], specimen.moving_center, dt))
    run = rollout.roll_out(specimen, targets, solver, observer=observer)
    return Measurement(times, poses, sensor_wrenches(specimen, run, poses), run)
