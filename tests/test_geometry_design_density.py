"""Thrust 4, steps 7 and 8: the density design problem on a fixed background mesh."""

import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import information, observations, sensitivities
from diff_mat_char.experiment_design.trajectory import PoseSpline
from diff_mat_char.geometry_design import density, information_gradient, sdf

CONFIG = sdf.SDFConfig()
CONTROL = np.array(
    [[1.0, -0.5, 2.0, 0.05, -0.08, 0.20],
     [2.0, 1.5, 3.0, -0.10, 0.06, 0.35],
     [-1.0, 0.5, 1.0, 0.04, 0.02, -0.15]]
)


@pytest.fixture(scope="module")
def mesh():
    return density.background(CONFIG, 5.0)


def test_the_background_mesh_fills_the_envelope_and_the_bar_is_a_union_of_its_elements(mesh):
    assert np.isclose(mesh.volumes.sum(), CONFIG.envelope**2 * CONFIG.length)
    assert np.isclose(mesh.bar_volume, CONFIG.bar_volume)
    assert mesh.volumes.min() > 0.0 and np.allclose(mesh.volumes, mesh.volumes[0])
    # Positive orientation, and every element wholly inside or wholly outside the bar.
    corners = mesh.points[mesh.tets]
    assert np.all(np.linalg.det(corners[:, 1:] - corners[:, :1]) > 0.0)
    inside = (np.abs(corners[..., 0]) <= 10.0 + 1e-9) & (np.abs(corners[..., 1]) <= 10.0 + 1e-9)
    assert np.all(inside.all(axis=1) == mesh.in_bar)
    alone = density.background(CONFIG, 5.0, envelope=False)
    assert len(alone.tets) == mesh.in_bar.sum() and np.isclose(alone.volumes.sum(), CONFIG.bar_volume)


def test_the_mount_zones_are_fixed_and_the_held_faces_are_the_bars(mesh):
    z = mesh.centroids[:, 2]
    mount = (z < CONFIG.mount_zone) | (z > CONFIG.length - CONFIG.mount_zone)
    assert np.all((mesh.solid | mesh.void) == mount) and not np.any(mesh.solid & mesh.void)
    assert np.all(mesh.solid == (mount & mesh.in_bar))
    for nodes, plane in ((mesh.base_nodes, 0.0), (mesh.moving_nodes, CONFIG.length)):
        held = mesh.points[nodes]
        assert np.all(held[:, 2] == plane) and np.abs(held[:, :2]).max() == 10.0
        assert len(nodes) == 25  # the 5 x 5 grid nodes of the bar's 20 mm face at 5 mm
    design = np.random.default_rng(0).uniform(size=len(mesh.tets))
    rho = density.physical_density(mesh, design, density.DensityOptions(beta=4.0))
    assert np.all(rho[mesh.solid] == 1.0) and np.all(rho[mesh.void] == 0.0)
    assert rho[mesh.designable].min() >= 0.0 and rho[mesh.designable].max() <= 1.0


def test_a_grid_that_misses_the_bars_faces_is_refused():
    for spacing in (10.0 / 3.0, 10.0, 4.0):
        with pytest.raises(ValueError):
            density.background(CONFIG, spacing)


def test_filter_projection_and_interpolation(mesh):
    options = density.DensityOptions()
    weights = density.filter_matrix(mesh, options.radius)
    assert np.allclose(np.asarray(weights.sum(axis=1)).ravel(), 1.0) and weights.min() >= 0.0
    for beta in (1.0, 8.0, 64.0):
        assert np.allclose(density.project(np.array([0.0, 1.0]), beta, 0.5), [0.0, 1.0])
    assert np.isclose(density.project(np.array([0.5]), 64.0, 0.5)[0], 0.5)
    sharp = density.project(np.array([0.4, 0.6]), 64.0, 0.5)
    assert sharp[0] < 0.01 and sharp[1] > 0.99
    assert np.allclose(density.interpolate(np.array([0.0, 1.0]), options), [options.a_min, 1.0])
    assert np.isclose(density.volume_fraction(mesh, density.bar_density(mesh)), 1.0)
    assert density.volume_fraction(mesh, density.perforated_density(mesh)) < 1.0


def test_the_chain_to_the_design_variables_matches_finite_differences(mesh):
    """Interpolation, projection and filter, for a linear functional of the factors and for the volume."""
    options = density.DensityOptions(beta=3.0, a_min=1e-2)
    weights = density.filter_matrix(mesh, options.radius)
    rng = np.random.default_rng(1)
    design = rng.uniform(0.2, 0.8, size=len(mesh.tets))
    functional = rng.normal(size=len(mesh.tets))
    direction = rng.normal(size=len(mesh.tets))

    def value(x):
        return float(functional @ density.interpolate(density.physical_density(mesh, x, options, weights), options))

    def volume(x):
        return density.volume_fraction(mesh, density.physical_density(mesh, x, options, weights))

    step = 1.0e-6
    for function, gradient in ((value, density.design_gradient(mesh, design, functional, options, weights)),
                               (volume, density.volume_gradient(mesh, design, options, weights))):
        numeric = (function(design + step * direction) - function(design - step * direction)) / (2.0 * step)
        np.testing.assert_allclose(gradient @ direction, numeric, rtol=1e-7)
        assert np.all(gradient[mesh.solid | mesh.void] == 0.0)


@pytest.mark.cuda
def test_unit_factors_give_the_plain_specimens_information(mesh):
    spline = PoseSpline(jnp.asarray(CONTROL), duration=10 * 2.0e-3)
    options = density.DensityOptions(dt=2.0e-3)
    plain = density.specimen(mesh, None, options)
    ones = plain.with_factors(np.ones(len(mesh.tets)))
    assert ones.material_parameters == plain.material_parameters
    np.testing.assert_allclose(np.asarray(ones.problem.topology.mass), np.asarray(plain.problem.topology.mass), rtol=1e-13)
    a = sensitivities.tangent_sensitivities(plain, spline)
    b = sensitivities.tangent_sensitivities(ones, spline)
    np.testing.assert_allclose(b.wrenches, a.wrenches, atol=1e-8 * np.abs(a.wrenches).max())
    np.testing.assert_allclose(b.jacobian, a.jacobian, atol=1e-7 * np.abs(a.jacobian).max())


@pytest.mark.cuda
def test_the_tangent_with_factors_matches_finite_differences_in_the_nominal_moduli(mesh):
    spline = PoseSpline(jnp.asarray(CONTROL), duration=10 * 2.0e-3)
    options = density.DensityOptions(dt=2.0e-3, a_min=1e-2, beta=2.0)
    body = density.specimen(mesh, density.physical_density(mesh, density.bar_density(mesh), options), options)
    forward = sensitivities.tangent_sensitivities(body, spline)
    reference = sensitivities.finite_difference_sensitivities(body, spline)
    scale = np.abs(reference.jacobian).max(axis=(0, 1))
    # Measured 2.1e-6 (mu) and 1.6e-5 (lam) of the largest entry, at the central difference's 3e-3 step.
    assert np.abs(forward.jacobian - reference.jacobian).max(axis=(0, 1)).max() / scale.max() < 1.0e-4


@pytest.mark.cuda
def test_the_gradient_of_log_det_in_the_design_variables_matches_finite_differences(mesh):
    """The rollout's reverse pass with per-tet factors, then interpolation, projection and filter.

    Ten steps, a half-grey field (the bar filtered and projected at beta = 2). Measured against a
    central difference of log det at 1e-3 of design change: 2e-7 to 4e-7 on four directions (and
    8e-10 to 4e-7 on the full 100 steps); held to the 2e-4 of the shape gradient's own test.
    """
    options = density.DensityOptions(dt=2.0e-3, a_min=1e-2, beta=2.0)
    weights = density.filter_matrix(mesh, options.radius)
    spline = PoseSpline(jnp.asarray(CONTROL), duration=10 * options.dt)
    rng = np.random.default_rng(0)
    bar = density.bar_density(mesh)

    def log_det(design):
        body = density.specimen(mesh, density.physical_density(mesh, design, options, weights), options)
        result = sensitivities.tangent_sensitivities(body, spline)
        return information.log_det(information.fisher_information(result.jacobian, observations.MINI40_SI_40_2))

    step = 1.0e-3
    for _ in range(2):
        # Into the interior of [0, 1], so that the clip does not flatten one side of the difference.
        direction = np.where(bar > 0.5, -1.0, 1.0) * np.abs(rng.normal(size=len(bar))) * mesh.designable
        design = bar + 2.0 * step * direction
        body = density.specimen(mesh, density.physical_density(mesh, design, options, weights), options)
        gradient = information_gradient.log_det_shape_gradient(body, spline)
        assert gradient.factor_gradient.shape == (len(mesh.tets),)
        assert np.isclose(gradient.log_det, log_det(design), atol=1e-6)
        adjoint = float(density.design_gradient(mesh, design, gradient.factor_gradient, options, weights) @ direction)
        numeric = (log_det(design + step * direction) - log_det(design - step * direction)) / (2.0 * step)
        assert abs(adjoint - numeric) < 2.0e-4 * abs(numeric)
        assert abs(adjoint) > 0.1
