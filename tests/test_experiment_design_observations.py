"""Step 4: the six-axis wrench at the driven fixture."""

import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import observations as obs
from diff_mat_char.experiment_design import rollout, specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline, rotation_matrix

CONTROL = np.array(
    [[1.0, -0.5, 2.0, 0.05, -0.08, 0.20],
     [2.0, 1.5, 3.0, -0.10, 0.06, 0.35],
     [-1.0, 0.5, 1.0, 0.04, 0.02, -0.15]]
)


def test_world_wrench_of_a_known_force_field():
    """Two vertices, forces known: the wrench is the negative resultant and moment about the centre."""
    positions = np.array([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [5.0, 5.0, 5.0]]])
    reactions = np.array([[[0.0, 3.0, 0.0], [0.0, 0.0, -1.0], [9.0, 9.0, 9.0]]])
    wrench = obs.world_wrenches(reactions, positions, np.array([0, 1]), np.zeros(3))
    np.testing.assert_allclose(wrench[0, :3], [0.0, -3.0, 1.0])
    # -( (1,0,0) x (0,3,0) + (0,2,0) x (0,0,-1) ) = -( (0,0,3) + (-2,0,0) )
    np.testing.assert_allclose(wrench[0, 3:], [2.0, 0.0, -3.0])
    # Moving the reference point shifts the torque by -(old - new) x F, the usual transport rule.
    shifted = obs.world_wrenches(reactions, positions, np.array([0, 1]), np.array([0.0, 0.0, 4.0]))
    np.testing.assert_allclose(
        shifted[0, 3:], wrench[0, 3:] - np.cross(np.array([0.0, 0.0, 4.0]), wrench[0, :3]))


def test_sensor_noise_is_one_swappable_object():
    noise = obs.MINI40_SI_40_2
    np.testing.assert_allclose(np.diag(noise.covariance), [1e-4, 1e-4, 4e-4, 0.0625, 0.0625, 0.0625])
    np.testing.assert_allclose(noise.precision @ noise.covariance, np.eye(6))
    draws = noise.sample(np.random.default_rng(0), (20000,))
    np.testing.assert_allclose(draws.std(axis=0), noise.sigma, rtol=0.03)


@pytest.fixture(scope="module")
def dynamic_run():
    """A fast six-DoF motion under gravity on the coarse beam: inertia and weight both matter."""
    beam = specimen.load_beam(5.0, dt=2.0e-3)
    spline = PoseSpline(jnp.asarray(CONTROL), duration=0.12)
    return beam, obs.measure(beam, spline)


@pytest.mark.cuda
def test_momentum_balance_between_the_two_ends(dynamic_run):
    """The two ends' reactions equal the body's rate of change of momentum minus its weight.

    The elastic forces are internal: they cancel in the resultant and in the moment. So the
    gradient of the step's potential, summed over every vertex, is ``sum m (a - g)``, and its
    moment is ``sum x cross m (a - g)``, with ``a`` the discrete acceleration. That identity is
    exact, converged or not, and it ties the reactions (which come from the elastic gradient)
    to masses and kinematics alone.

    At a converged step the free vertices carry nothing, so the two ends alone balance the
    inertia and the weight. How nearly depends on the solver: the ends are off by exactly what
    is left on the free vertices, and the rollout bounds that (``rollout.RESIDUAL_FLOOR``).
    """
    beam, measurement = dynamic_run
    run, problem = measurement.run, beam.problem
    dt = float(problem.solver.dt)
    mass = np.asarray(problem.topology.mass)
    gravity = np.asarray(problem.solver.external_acceleration)  # per vertex, (V, 3)
    assert gravity.shape == (len(mass), 3)
    reactions = obs.body_reactions(beam, run)
    held = np.concatenate([beam.base_vertices, beam.moving_vertices])
    free = np.setdiff1d(np.arange(len(mass)), held)
    positions = run.positions[1:]

    acceleration = np.diff(run.velocities, axis=0) / dt  # (K, V, 3)
    inertial = mass[None, :, None] * (acceleration - gravity)
    force_scale = np.abs(reactions).max()
    moment_scale = np.abs(np.cross(positions, reactions)).max()

    # The identity over all vertices: round-off.
    np.testing.assert_allclose(reactions.sum(axis=1), inertial.sum(axis=1), rtol=0, atol=1e-11 * force_scale * len(mass))
    np.testing.assert_allclose(
        np.cross(positions, reactions).sum(axis=1), np.cross(positions, inertial).sum(axis=1),
        rtol=0, atol=1e-11 * moment_scale * len(mass))

    # Convergence: what is left on the free vertices, against the rollout's own bound.
    leftover = reactions[:, free]
    rms = np.sqrt((leftover**2).sum(axis=(1, 2)) / (3 * len(mass)))
    assert rms.max() <= rollout.RESIDUAL_FLOOR
    assert np.abs(leftover).max() < 1e-6 * force_scale

    # So the two ends balance inertia and weight, to within that leftover and no worse.
    force = reactions[:, held].sum(axis=1)
    slack = np.abs(leftover).sum(axis=(1, 2))[:, None] + 1e-11 * force_scale * len(mass)
    assert np.all(np.abs(force - inertial.sum(axis=1)) <= slack)
    assert np.abs(force - inertial.sum(axis=1)).max() < 1e-5 * np.abs(force).max()
    moment = np.cross(positions[:, held], reactions[:, held]).sum(axis=1)
    expected = np.cross(positions, inertial).sum(axis=1)
    assert np.abs(moment - expected).max() < 1e-5 * np.abs(moment).max()

    # Inertia and gravity are both visible in this run, not lost in the tolerance.
    weight = mass.sum() * np.linalg.norm(gravity[0])
    momentum_rate = (mass[None, :, None] * acceleration).sum(axis=1)
    assert np.abs(momentum_rate).max() > 0.05 * weight
    assert weight > 1e3 * 1e-5 * np.abs(force).max()


@pytest.mark.cuda
def test_sensor_frame_is_the_world_wrench_seen_from_the_fixture(dynamic_run):
    beam, measurement = dynamic_run
    run, poses = measurement.run, measurement.poses
    reactions = obs.body_reactions(beam, run)
    world = obs.world_wrenches(
        reactions, run.positions[1:], beam.moving_vertices, beam.moving_center + poses[:, :3])
    rotations = np.asarray(rotation_matrix(poses[:, 3:]))
    for k in (0, len(poses) // 2, len(poses) - 1):
        np.testing.assert_allclose(rotations[k] @ measurement.wrenches[k, :3], world[k, :3], atol=1e-12)
        np.testing.assert_allclose(rotations[k] @ measurement.wrenches[k, 3:], world[k, 3:], atol=1e-10)
    assert measurement.wrenches.shape == (len(measurement.times), 6)


@pytest.mark.cuda
def test_static_readings_have_the_right_signs_and_sizes():
    """At rest under gravity the fixture carries part of the weight; stretched, the bar pulls it back."""
    beam = specimen.load_beam(5.0, dt=1.0e-2)
    rest = beam.rest_positions
    weight = float(np.asarray(beam.problem.topology.mass).sum()) * 9810.0
    assert np.isclose(weight, 1.07e-9 * 32000.0 * 9810.0, rtol=1e-12)

    hold = np.broadcast_to(rest[beam.moving_vertices], (150,) + rest[beam.moving_vertices].shape)
    run = rollout.roll_out(beam, hold)
    wrench = obs.sensor_wrenches(beam, run, np.zeros((150, 6)))[-1]
    base = obs.world_wrenches(obs.body_reactions(beam, run)[-1:], run.positions[-1:], beam.base_vertices, np.zeros(3))[0]
    # Settled: the two ends carry the whole weight between them, roughly half each, pushing down.
    np.testing.assert_allclose(wrench[2] + base[2], -weight, rtol=1e-6)
    assert -0.6 * weight < wrench[2] < -0.4 * weight
    assert np.abs(wrench[[0, 1]]).max() < 1e-3 * weight and np.abs(wrench[3:]).max() < 1e-3 * weight * 10.0

    # A 4 mm stretch, held: the bar pulls the fixture towards the base, far harder than its weight.
    ramp = np.concatenate([np.linspace(0.0, 4.0, 101)[1:], np.full(100, 4.0)])
    moving = rest[beam.moving_vertices][None] + ramp[:, None, None] * np.array([0.0, 0.0, 1.0])
    poses = np.zeros((200, 6))
    poses[:, 2] = ramp
    stretched = obs.sensor_wrenches(beam, rollout.roll_out(beam, moving), poses)[-1]
    assert stretched[2] < -20.0 and np.abs(stretched[[0, 1]]).max() < 0.05
