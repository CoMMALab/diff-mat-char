"""Step 3: six-DoF boundary motion."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import rollout, specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline, rigid_targets, rotation_matrix

CONTROL = np.array(
    [[1.0, -0.5, 2.0, 0.05, -0.08, 0.20],
     [2.0, 1.5, 3.0, -0.10, 0.06, 0.35],
     [-1.0, 0.5, 1.0, 0.04, 0.02, -0.15]]
)


def test_rotation_matrix_is_a_rotation_and_matches_known_cases():
    vectors = np.array([[0.0, 0.0, 0.0], [1e-9, -2e-9, 1e-9], [0.3, -0.2, 0.5], [0.0, 0.0, np.pi / 2]])
    rotations = np.asarray(rotation_matrix(vectors))
    for rotation in rotations:
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-14)
        assert np.isclose(np.linalg.det(rotation), 1.0, atol=1e-14)
    np.testing.assert_allclose(rotations[0], np.eye(3), atol=0)
    np.testing.assert_allclose(rotations[3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-15)
    # The rotation vector is the axis: it is left where it is.
    np.testing.assert_allclose(rotations[2] @ vectors[2], vectors[2], atol=1e-15)
    # Smooth through zero: the derivative there is the generator, not NaN.
    jacobian = np.asarray(jax.jacfwd(rotation_matrix)(jnp.zeros(3)))
    assert np.all(np.isfinite(jacobian))
    np.testing.assert_allclose(jacobian[:, :, 2], [[0, -1, 0], [1, 0, 0], [0, 0, 0]], atol=1e-15)


def test_rigid_targets_preserve_distances_and_carry_the_centre_by_the_translation():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(7, 3)) * 10.0
    center = np.array([0.0, 0.0, 80.0])
    poses = np.array([[0.0] * 6, [1.0, 2.0, -3.0, 0.2, -0.1, 0.4]])
    moved = np.asarray(rigid_targets(poses, np.vstack([points, center]), center))
    np.testing.assert_allclose(moved[0, :-1], points, atol=1e-13)
    np.testing.assert_allclose(moved[1, -1], center + poses[1, :3], atol=1e-13)
    before = np.linalg.norm(points[:, None] - points[None], axis=-1)
    after = np.linalg.norm(moved[1, :-1, None] - moved[1, None, :-1], axis=-1)
    np.testing.assert_allclose(after, before, atol=1e-12)


def test_pose_spline_starts_and_ends_at_rest():
    spline = PoseSpline(jnp.asarray(CONTROL), duration=2.0)
    times = np.linspace(0.0, 2.0, 2001)
    poses = np.asarray(spline.poses(times))
    np.testing.assert_allclose(poses[0], 0.0, atol=1e-15)
    np.testing.assert_allclose(poses[-1], CONTROL[-1], atol=1e-13)
    velocity = np.gradient(poses, times, axis=0)
    assert np.abs(velocity[0]).max() < 1e-5 and np.abs(velocity[-1]).max() < 1e-2
    # Inside the convex hull of the control points (and the zero start), component by component.
    hull = np.vstack([np.zeros(6), CONTROL])
    assert np.all(poses <= hull.max(axis=0) + 1e-12) and np.all(poses >= hull.min(axis=0) - 1e-12)
    # C2: no jumps in the second difference across segment joins.
    second = np.diff(poses, 2, axis=0)
    assert np.abs(np.diff(second, axis=0)).max() < 1e-4
    np.testing.assert_allclose(spline.step_times(0.01), 0.01 * np.arange(1, 201))
    np.testing.assert_allclose(np.asarray(spline.poses(np.array([-1.0, 5.0]))), [np.zeros(6), CONTROL[-1]], atol=1e-13)


@pytest.mark.cuda
def test_driven_vertices_follow_the_rigid_transform_through_the_solver():
    """Through newton_mk, the driven face is where the pose puts it and moves at the discrete velocity."""
    beam = specimen.load_beam(5.0, dt=1.0e-2)
    dt = float(beam.problem.solver.dt)
    rest = beam.rest_positions
    spline = PoseSpline(jnp.asarray(CONTROL), duration=0.6)
    targets = np.asarray(spline.targets(rest[beam.moving_vertices], beam.moving_center, dt))
    assert targets.shape == (60, beam.moving_vertices.size, 3)

    run = rollout.roll_out(beam, targets)

    # Independent statement of the rigid transform, in NumPy, pose by pose.
    poses = np.asarray(spline.poses(spline.step_times(dt)))
    arms = rest[beam.moving_vertices] - beam.moving_center
    for k, pose in enumerate(poses):
        angle = np.linalg.norm(pose[3:])
        axis = pose[3:] / angle
        cross = np.cross(axis, arms)
        rotated = arms * np.cos(angle) + cross * np.sin(angle) + np.outer(arms @ axis, axis) * (1 - np.cos(angle))
        expected = beam.moving_center + pose[:3] + rotated
        np.testing.assert_allclose(run.positions[k + 1][beam.moving_vertices], expected, atol=1e-12)

    driven = run.positions[:, beam.moving_vertices]
    np.testing.assert_allclose(
        run.velocities[1:, beam.moving_vertices], np.diff(driven, axis=0) / dt, atol=1e-10)
    # The base never moves, and the free vertices do.
    np.testing.assert_array_equal(run.positions[:, beam.base_vertices], np.broadcast_to(
        rest[beam.base_vertices], (61,) + rest[beam.base_vertices].shape))
    assert np.abs(run.positions[-1] - rest).max() > 1.0
