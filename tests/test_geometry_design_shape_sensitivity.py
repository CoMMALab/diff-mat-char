"""Thrust 2, step 4: the wrench's derivative with respect to the specimen's undeformed shape."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import observations, specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline
from diff_mat_char.geometry_design import mesh_motion, sdf, shape_sensitivity, tetmesh

CONFIG = sdf.SDFConfig()
BAR = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
CONTROL = np.array(
    [[1.0, -0.5, 2.0, 0.05, -0.08, 0.20],
     [2.0, 1.5, 3.0, -0.10, 0.06, 0.35],
     [-1.0, 0.5, 1.0, 0.04, 0.02, -0.15]]
)


def _direction(seed):
    key = jax.random.PRNGKey(seed)
    return [(jax.random.normal(jax.random.fold_in(key, 2 * i), w.shape),
             jax.random.normal(jax.random.fold_in(key, 2 * i + 1), b.shape)) for i, (w, b) in enumerate(BAR)]


def _add(params, direction, step):
    return [(w + step * dw, b + step * db) for (w, b), (dw, db) in zip(params, direction)]


@pytest.fixture(scope="module")
def setting():
    """A specimen whose field is 0.25 mm off the bar (so nothing sits on the bar's kink), its
    motion map, and a design direction scaled to move the boundary by at most 1 mm per unit."""
    beam = specimen.load_beam(5.0, dt=2.0e-3)
    points, tets = beam.rest_positions, np.asarray(beam.problem.mesh.tets)
    boundary = np.unique(tetmesh.boundary_triangles(tets))
    at_bar = mesh_motion.MeshMotion(CONFIG, BAR, points, tets, boundary)
    first = _direction(3)
    params = _add(BAR, first, 0.25 / np.abs(at_bar.jvp(BAR, first)[boundary]).max())
    moved = at_bar.positions(params)
    motion = mesh_motion.MeshMotion(CONFIG, params, moved, tets, boundary)
    direction = _direction(7)
    size = np.abs(motion.jvp(params, direction)).max()
    direction = [(w / size, b / size) for w, b in direction]
    return beam, params, motion, direction


def test_with_rest_positions_rebuilds_a_consistent_specimen():
    beam = specimen.load_beam(5.0, dt=2.0e-3)
    points = beam.rest_positions.copy()
    interior = np.setdiff1d(np.arange(len(points)), np.concatenate([beam.base_vertices, beam.moving_vertices]))
    points[interior] *= np.array([1.02, 1.0, 1.0])  # 2% wider in x away from the faces
    rebuilt = beam.with_rest_positions(points)
    np.testing.assert_array_equal(rebuilt.base_vertices, beam.base_vertices)
    np.testing.assert_array_equal(rebuilt.moving_vertices, beam.moving_vertices)
    np.testing.assert_array_equal(rebuilt.moving_center, beam.moving_center)
    assert float(rebuilt.problem.solver.dt) == float(beam.problem.solver.dt)
    np.testing.assert_array_equal(np.asarray(rebuilt.problem.solver.external_acceleration),
                                  np.asarray(beam.problem.solver.external_acceleration))
    # The masses follow the new volumes.
    before, after = (float(np.asarray(s.problem.topology.mass).sum()) for s in (beam, rebuilt))
    assert 1.005 < after / before < 1.02


def test_a_direction_that_moves_a_mounting_face_is_refused(setting):
    beam, _, _, _ = setting
    direction = np.zeros_like(beam.rest_positions)
    direction[beam.moving_vertices[0]] = [0.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="moves a held face"):
        shape_sensitivity.wrench_shape_tangent(beam, PoseSpline(jnp.asarray(CONTROL), 0.12), direction)


@pytest.mark.cuda
def test_wrench_derivative_along_a_field_direction_matches_finite_differences_of_rollouts(setting):
    """Dynamic six-DoF rollout under gravity; the direction is a change of the field's weights.

    The reference is a central difference of whole rollouts on the moved meshes. Its error falls
    as the step squared until the solver's noise takes over near 1e-4 (Thrust 1's finding), and
    the tangent is held to 5e-4 of each wrench axis's own largest derivative at the two smallest
    steps. Measured: 2.4e-4 and 1.3e-4.
    """
    beam, params, motion, direction = setting
    spline = PoseSpline(jnp.asarray(CONTROL), duration=0.12)
    base = beam.with_rest_positions(motion.positions(params))
    d_rest = motion.jvp(params, direction)
    assert np.isclose(np.abs(d_rest).max(), 1.0)
    wrenches, d_wrenches = shape_sensitivity.wrench_shape_tangent(base, spline, d_rest)
    assert d_wrenches.shape == wrenches.shape == (60, 6)
    scale = np.abs(d_wrenches).max(axis=0)
    assert np.all(scale > 0.0)

    errors = {}
    for step in (1.0e-2, 3.0e-3, 1.0e-3):
        sides = [observations.measure(beam.with_rest_positions(motion.positions(_add(params, direction, s))),
                                      spline).wrenches for s in (step, -step)]
        numeric = (sides[0] - sides[1]) / (2.0 * step)
        errors[step] = float((np.abs(numeric - d_wrenches).max(axis=0) / scale).max())
    assert errors[3.0e-3] < 5.0e-4 and errors[1.0e-3] < 5.0e-4
    assert errors[1.0e-2] > 5.0 * errors[3.0e-3]  # the reference's own truncation error, shrinking
    # A real effect, not noise: a millimetre of boundary motion changes the wrench by percents.
    assert (scale / np.abs(wrenches).max(axis=0)).max() > 0.02
