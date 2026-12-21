"""Thrust 2, step 5: gradient of log det with respect to shape (the mixed material-geometry adjoint)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import information, observations, sensitivities, specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline, rotation_matrix
from diff_mat_char.geometry_design import information_gradient, mesh_motion, sdf, tetmesh

CONFIG = sdf.SDFConfig()
BAR = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
CONTROL = np.array(
    [[1.0, -0.5, 2.0, 0.05, -0.08, 0.20],
     [2.0, 1.5, 3.0, -0.10, 0.06, 0.35],
     [-1.0, 0.5, 1.0, 0.04, 0.02, -0.15]]
)
SEEDS = (7, 8, 9, 10, 11)


def _direction(seed):
    key = jax.random.PRNGKey(seed)
    return [(jax.random.normal(jax.random.fold_in(key, 2 * i), w.shape),
             jax.random.normal(jax.random.fold_in(key, 2 * i + 1), b.shape)) for i, (w, b) in enumerate(BAR)]


def _add(params, direction, step):
    return [(w + step * dw, b + step * db) for (w, b), (dw, db) in zip(params, direction)]


def _dot(a, b):
    return sum(float(jnp.vdot(w, dw) + jnp.vdot(c, dc)) for (w, c), (dw, dc) in zip(a, b))


def _setting(size, dt):
    """A specimen whose field is 0.25 mm off the bar, and the motion map of its mesh there."""
    beam = specimen.load_beam(size, dt=dt)
    points, tets = beam.rest_positions, np.asarray(beam.problem.mesh.tets)
    boundary = np.unique(tetmesh.boundary_triangles(tets))
    at_bar = mesh_motion.MeshMotion(CONFIG, BAR, points, tets, boundary)
    first = _direction(3)
    params = _add(BAR, first, 0.25 / np.abs(at_bar.jvp(BAR, first)[boundary]).max())
    motion = mesh_motion.MeshMotion(CONFIG, params, at_bar.positions(params), tets, boundary)
    return beam, params, motion


def _unit_direction(motion, params, seed):
    """A change of the weights scaled to move some node by 1 mm per unit, and its nodal image."""
    direction = _direction(seed)
    nodal = motion.jvp(params, direction)
    size = np.abs(nodal).max()
    return [(w / size, b / size) for w, b in direction], nodal / size


def _log_det(beam, motion, params, spline):
    result = sensitivities.tangent_sensitivities(beam.with_rest_positions(motion.positions(params)), spline)
    return information.log_det(information.fisher_information(result.jacobian, observations.MINI40_SI_40_2))


def test_to_sensor_frame_transpose_is_the_transpose():
    beam = specimen.load_beam(5.0)
    rng = np.random.default_rng(0)
    steps, count = 4, beam.rest_positions.shape[0]
    poses = rng.normal(size=(steps, 6)) * np.array([2.0, 2.0, 2.0, 0.3, 0.3, 0.3])
    positions = np.broadcast_to(beam.rest_positions, (steps, count, 3)).copy()
    arms = beam.rest_positions[beam.moving_vertices] - beam.moving_center
    positions[:, beam.moving_vertices] = (beam.moving_center + poses[:, None, :3]
                                          + np.einsum("kij,mj->kmi", np.asarray(rotation_matrix(poses[:, 3:])), arms))
    reactions, bars = rng.normal(size=(steps, count, 3)), rng.normal(size=(steps, 6))
    left = (observations.to_sensor_frame(beam, reactions, positions, poses) * bars).sum()
    pulled = observations.to_sensor_frame_transpose(beam, bars, positions, poses)
    np.testing.assert_allclose(left, (reactions * pulled).sum(), rtol=1e-12)
    others = np.setdiff1d(np.arange(count), beam.moving_vertices)
    assert np.all(pulled[:, others] == 0.0)


@pytest.mark.cuda
@pytest.mark.parametrize("steps", [10, 100])
def test_gradient_matches_finite_differences_along_five_field_directions(steps):
    """A few-step rollout, then the full 100 steps of 2 s at 50 Hz. Under gravity.

    The reference is a central difference of log det, itself from tangent sensitivities on the
    moved meshes, at 1e-3 mm of boundary motion. Measured: 1e-8 to 2.3e-5; held to 2e-4.
    """
    beam, params, motion = _setting(5.0, dt=2.0e-2 if steps == 100 else 2.0e-3)
    spline = PoseSpline(jnp.asarray(CONTROL), duration=steps * float(beam.problem.solver.dt))
    gradient, weights = information_gradient.log_det_field_gradient(motion, params, beam, spline)
    assert gradient.jacobian.shape == (steps, 6, 2) and gradient.rest_gradient.shape == beam.rest_positions.shape
    assert np.isclose(gradient.log_det, _log_det(beam, motion, params, spline), atol=1e-6)
    held = np.concatenate([beam.base_vertices, beam.moving_vertices])
    step = 1.0e-3
    seen = []
    for seed in SEEDS:
        direction, nodal = _unit_direction(motion, params, seed)
        assert np.abs(nodal[held]).max() == 0.0  # the mounting faces do not move
        adjoint = float((gradient.rest_gradient * nodal).sum())
        np.testing.assert_allclose(_dot(weights, direction), adjoint, rtol=1e-9)  # the same through the weights
        numeric = (_log_det(beam, motion, _add(params, direction, step), spline)
                   - _log_det(beam, motion, _add(params, direction, -step), spline)) / (2.0 * step)
        assert abs(adjoint - numeric) < 2.0e-4 * abs(numeric), seed
        seen.append(adjoint)
    assert min(np.abs(seen)) > 0.01  # real slopes: a millimetre changes log det by tenths


@pytest.mark.cuda
def test_two_mesh_resolutions_agree_on_the_sign_and_rough_size_of_every_directional_derivative():
    spline_of = lambda beam: PoseSpline(jnp.asarray(CONTROL), duration=2.0)  # noqa: E731
    slopes = {}
    for size in (5.0, 2.5):
        beam, params, motion = _setting(size, dt=2.0e-2)
        gradient = information_gradient.log_det_shape_gradient(
            beam.with_rest_positions(motion.positions(params)), spline_of(beam))
        slopes[size] = np.array([float((gradient.rest_gradient * _unit_direction(motion, params, seed)[1]).sum())
                                 for seed in SEEDS])
    assert np.all(np.sign(slopes[5.0]) == np.sign(slopes[2.5]))
    ratio = slopes[2.5] / slopes[5.0]
    assert np.all((ratio > 0.5) & (ratio < 2.0))  # measured: 0.88 to 0.94


@pytest.mark.cuda
def test_plain_gradient_ascent_increases_log_det_at_every_step():
    """Three steps along the gradient in the weights, each moving the boundary by at most 0.4 mm."""
    beam, params, motion = _setting(5.0, dt=2.0e-2)
    spline = PoseSpline(jnp.asarray(CONTROL), duration=2.0)
    values = []
    for _ in range(3):
        gradient, weights = information_gradient.log_det_field_gradient(motion, params, beam, spline)
        values.append(gradient.log_det)
        reach = np.abs(motion.jvp(params, weights)).max()
        before = motion.positions(params)
        for _ in range(30):  # shrink until this update moves no node more than 0.4 mm
            trial = _add(params, weights, 0.4 / reach)
            if np.linalg.norm(motion.positions(trial) - before, axis=1).max() <= 0.4:
                break
            reach *= 2.0
        params = trial
    values.append(_log_det(beam, motion, params, spline))
    assert np.all(np.diff(values) > 0.0), values
    assert values[-1] - values[0] > 0.05


@pytest.mark.cuda
def test_wrench_and_stretch_costs_ride_the_same_reverse_pass():
    """The two mechanical costs, each made active, differentiate correctly along field directions.

    Each cost's share of the gradient (with it, minus without) against a central difference of
    the cost's own value over rollouts on the moved meshes.
    """
    from diff_mat_char.experiment_design import optimize
    from diff_mat_char.geometry_design import constraints

    beam, params, motion = _setting(5.0, dt=2.0e-2)
    spline = PoseSpline(jnp.asarray(CONTROL), duration=2.0)
    tets = np.asarray(beam.problem.mesh.tets)
    at = lambda p, **costs: information_gradient.log_det_shape_gradient(  # noqa: E731
        beam.with_rest_positions(motion.positions(p)), spline, **costs)
    plain = at(params)
    limits = optimize.RIG_LIMITS.wrench
    usage = constraints.wrench_usage(plain.wrenches, limits).max()
    stretch = constraints.max_principal_stretch(motion.positions(params), tets, plain.positions)
    assert np.isclose(plain.objective, plain.log_det) and plain.wrench_cost == 0.0 and plain.state_cost == 0.0
    # Targets at half the use the trajectory actually makes of each limit, so both are active.
    costs = {
        "wrench_cost": constraints.wrench_limit_cost(limits, target=0.5 * usage, weight=100.0),
        "state_cost": constraints.stretch_cost(tets, target=1.0 + 0.5 * (stretch - 1.0), weight=100.0),
    }
    step = 1.0e-3
    for name, cost in costs.items():
        with_cost = at(params, **{name: cost})
        value = with_cost.wrench_cost + with_cost.state_cost
        assert value > 1e-3 and np.isclose(with_cost.objective, with_cost.log_det - value)
        share = with_cost.rest_gradient - plain.rest_gradient
        for seed in SEEDS[:2]:
            direction, nodal = _unit_direction(motion, params, seed)
            adjoint = float((share * nodal).sum())
            ends = [at(_add(params, direction, sign * step), **{name: cost}) for sign in (1.0, -1.0)]
            numeric = -((ends[0].wrench_cost + ends[0].state_cost)
                        - (ends[1].wrench_cost + ends[1].state_cost)) / (2.0 * step)
            print(f"{name}, seed {seed}: value {value:.4f}, adjoint {adjoint:+.6f}, finite difference {numeric:+.6f}")
            assert abs(adjoint - numeric) < 1.0e-3 * abs(numeric), (name, seed)


# ---- quadratic (10-node) tets: Thrust 3 ----------------------------------------------------

def _quadratic_setting(size, dt):
    """``_setting`` on quadratic tets: the mesh's geometry and its motion are those of the corners."""
    beam = specimen.load_beam(size, dt=dt, quadratic=True)
    points, tets = beam.rest_positions[: beam.corner_count], beam.corner_tets
    boundary = np.unique(tetmesh.boundary_triangles(tets))
    at_bar = mesh_motion.MeshMotion(CONFIG, BAR, points, tets, boundary)
    first = _direction(3)
    params = _add(BAR, first, 0.25 / np.abs(at_bar.jvp(BAR, first)[boundary]).max())
    motion = mesh_motion.MeshMotion(CONFIG, params, at_bar.positions(params), tets, boundary)
    return beam, params, motion


def test_folding_onto_corners_is_the_transpose_of_spreading_from_them():
    beam = specimen.load_beam(5.0, quadratic=True)
    rng = np.random.default_rng(1)
    nodal = rng.normal(size=beam.rest_positions.shape)
    corner = rng.normal(size=(beam.corner_count, 3))
    folded = information_gradient.fold_onto_corners(beam, nodal)
    spread = information_gradient.spread_from_corners(beam, corner)
    assert folded.shape == corner.shape and spread.shape == nodal.shape
    np.testing.assert_allclose((folded * corner).sum(), (nodal * spread).sum(), rtol=1e-12)
    # Spreading puts every mid-edge node at the average of its corners: the midpoint rule itself.
    np.testing.assert_allclose(information_gradient.spread_from_corners(beam, beam.rest_positions[: beam.corner_count]),
                               beam.rest_positions, atol=1e-12)
    linear = specimen.load_beam(5.0)
    same = rng.normal(size=linear.rest_positions.shape)
    assert information_gradient.fold_onto_corners(linear, same) is same


@pytest.mark.cuda
def test_on_quadratic_tets_the_gradient_matches_finite_differences_on_the_same_mesh():
    """As for linear tets: the adjoint against a central difference of log det on the moved mesh,
    along field directions. Measured 4e-8 to 1.9e-5 (10 steps); held to the linear test's 2e-4."""
    beam, params, motion = _quadratic_setting(5.0, dt=2.0e-3)
    spline = PoseSpline(jnp.asarray(CONTROL), duration=10 * float(beam.problem.solver.dt))
    gradient, weights = information_gradient.log_det_field_gradient(motion, params, beam, spline)
    assert gradient.rest_gradient.shape == (beam.corner_count, 3)  # on the corners: the mesh's geometry
    step = 1.0e-3
    for seed in SEEDS[:3]:
        direction, nodal = _unit_direction(motion, params, seed)
        adjoint = float((gradient.rest_gradient * nodal).sum())
        np.testing.assert_allclose(_dot(weights, direction), adjoint, rtol=1e-9)
        numeric = (_log_det(beam, motion, _add(params, direction, step), spline)
                   - _log_det(beam, motion, _add(params, direction, -step), spline)) / (2.0 * step)
        assert abs(adjoint - numeric) < 2.0e-4 * abs(numeric), seed
