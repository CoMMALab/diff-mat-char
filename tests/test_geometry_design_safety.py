"""Thrust 4, step 2b: safety measures that converge under refinement."""

import numpy as np
import pytest

from diff_mat_char.experiment_design import specimen as specimen_module
from diff_mat_char.geometry_design import safety


@pytest.fixture(scope="module", params=[False, True], ids=["linear", "quadratic"])
def bar(request):
    return specimen_module.load_beam(5.0, quadratic=request.param)


def _affine(points, matrix):
    return points @ matrix.T + np.array([0.3, -0.2, 0.1])


MATRIX = np.array([[1.10, 0.05, 0.00], [0.00, 0.95, 0.02], [0.03, 0.00, 1.20]])


def test_the_element_mean_gradient_is_exact_for_an_affine_map(bar):
    rest, tets = bar.rest_positions, np.asarray(bar.problem.mesh.tets)
    weights = safety.mean_gradient_weights(rest, tets)
    gradients = safety.mean_deformation_gradients(weights, tets, _affine(rest, MATRIX))
    np.testing.assert_allclose(gradients, np.broadcast_to(MATRIX, gradients.shape), atol=1e-12)


def test_on_ten_node_tets_the_mean_gradient_of_a_quadratic_field_is_its_gradient_at_the_centroid():
    bar = specimen_module.load_beam(5.0, quadratic=True)
    rest, tets = bar.rest_positions, np.asarray(bar.problem.mesh.tets)
    # x = X + q(X): q quadratic, so grad q is linear and its element mean is its centroid value.
    moved = rest + 1e-3 * np.stack([rest[:, 0] * rest[:, 2], rest[:, 1] ** 2, rest[:, 0] * rest[:, 1]], axis=1)
    centroid = rest[tets[:, :4]].mean(axis=1)
    x, y, z = centroid.T
    expected = np.broadcast_to(np.eye(3), (len(tets), 3, 3)).copy()
    expected[:, 0, 0] += 1e-3 * z
    expected[:, 0, 2] += 1e-3 * x
    expected[:, 1, 1] += 2e-3 * y
    expected[:, 2, 0] += 1e-3 * y
    expected[:, 2, 1] += 1e-3 * x
    weights = safety.mean_gradient_weights(rest, tets)
    np.testing.assert_allclose(safety.mean_deformation_gradients(weights, tets, moved), expected, atol=1e-12)


def test_an_average_is_an_average():
    rng = np.random.default_rng(0)
    points, measures = rng.uniform(0.0, 10.0, size=(300, 3)), rng.uniform(0.5, 2.0, size=300)
    operator = safety.averaging_operator(points, measures, 2.0)
    np.testing.assert_allclose(np.asarray(operator.sum(axis=1)).ravel(), 1.0, atol=1e-12)
    np.testing.assert_allclose(operator @ np.full(300, 3.7), 3.7, atol=1e-12)
    # Row 0 is the measure-weighted mean of the points within the radius.
    near = np.linalg.norm(points - points[0], axis=1) <= 2.0
    values = rng.normal(size=300)
    assert (operator @ values)[0] == pytest.approx(np.sum(measures[near] * values[near]) / measures[near].sum())


def test_a_homogeneous_deformation_gives_its_own_stretch_and_traction(bar):
    """No averaging artefact: under an affine map the nonlocal stretch is the map's largest
    principal stretch, and away from the face's rim the averaged traction is ``P N`` of that
    map. (At the rim an affine map also loads the side faces, which a real specimen's free
    sides do not, so nodes within the radius of the rim are left out here.)"""
    import jax
    import jax.numpy as jnp
    from diff_vbd.solver.materials import energy_density

    measures = safety.SafetyMeasures(bar)
    moved = _affine(bar.rest_positions, MATRIX)
    assert measures.stretch(moved) == pytest.approx(np.linalg.svd(MATRIX, compute_uv=False)[0], abs=1e-10)
    assert measures.compression(moved) == pytest.approx(np.linalg.svd(MATRIX, compute_uv=False)[-1], abs=1e-10)
    assert measures.compression(bar.rest_positions) == pytest.approx(1.0, abs=1e-12)
    stress = np.asarray(jax.grad(lambda f: energy_density(bar.problem.material, f))(jnp.asarray(MATRIX)))
    found = measures.face_tractions(moved)
    for (traction, normal), (nodes, *_), expected in zip(found, measures.faces, ((0, 0, -1.0), (0, 0, 1.0))):
        np.testing.assert_allclose(normal, expected, atol=1e-12)
        points = bar.rest_positions[nodes]
        inside = np.max(np.abs(points[:, :2]), axis=1) < 10.0 - measures.radius - 1e-9
        assert inside.sum() >= 1
        np.testing.assert_allclose(traction[inside], np.broadcast_to(stress @ normal, (inside.sum(), 3)), atol=1e-9)
    # Stretched along z: both faces are pulled off their fixtures.
    assert measures.tractions(moved)[0] > 0.0


def test_at_rest_nothing_is_stretched_or_pulled(bar):
    measures = safety.SafetyMeasures(bar)
    found = measures.over(bar.rest_positions[None])
    assert found.stretch == pytest.approx(1.0, abs=1e-12)
    assert abs(found.peel) < 1e-10 and found.shear < 1e-10 and found.traction < 1e-10
    assert found.radius == safety.RADIUS == 5.0


def test_the_measures_are_hard_limits_of_an_assessment():
    from diff_mat_char.geometry_design import constraints, optimize_geometry

    options = optimize_geometry.Options()
    # The bond is treated as rigid by default; the test judges under the limits with a bond strength.
    assert (options.hard_limits.max_nonlocal_stretch, options.hard_limits.max_peel, options.hard_limits.max_shear) == (2.5, np.inf, np.inf)
    options = optimize_geometry.Options(limits=constraints.BONDED)
    limits = options.hard_limits
    assert (limits.max_nonlocal_stretch, limits.max_peel, limits.max_shear) == (1.5, 0.65, 0.65)
    good = constraints.GeometryReport(0.0, 5.0, 1.0, 8.0, 1, True, 0.005)
    inside = np.full(8, 0.5)
    safe = safety.Safety(stretch=1.38, peel=0.56, shear=0.54, traction=0.79)  # the bar, its best trajectory, 2.5 mm
    assert optimize_geometry._violations(good, inside, 1.4, options, safe) == []
    for change, word in (({"stretch": 1.51}, "nonlocal stretch"), ({"peel": 0.66}, "peel"), ({"shear": 0.66}, "shear")):
        import dataclasses

        found = optimize_geometry._violations(good, inside, 1.4, options, dataclasses.replace(safe, **change))
        assert len(found) == 1 and word in found[0]
    # Without the measures (inside the optimizer's own evaluations) nothing is judged on them.
    assert optimize_geometry._violations(good, inside, 1.4, options) == []
