"""Thrust 2, step 1: the residual neural signed-distance field."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.geometry_design import sdf

CONFIG = sdf.SDFConfig()


def _points(count=4000, seed=0, margin=8.0):
    """Random points in a box a little larger than the envelope."""
    rng = np.random.default_rng(seed)
    low, high = CONFIG.envelope_bounds
    return jnp.asarray(rng.uniform(low - margin, high + margin, size=(count, 3)))


def _random_params(seed=1, scale=1.0):
    """Weights with a non-zero last layer: a genuinely different shape."""
    params = sdf.init_params(CONFIG, jax.random.PRNGKey(seed))
    weight, bias = params[-1]
    weight = scale * jax.random.normal(jax.random.PRNGKey(seed + 100), weight.shape)
    return params[:-1] + [(weight, bias + 0.3 * scale)]


def test_box_sdf_is_the_exact_distance_to_the_bar():
    np.testing.assert_allclose(sdf.box_sdf(CONFIG, jnp.array([0.0, 0.0, 40.0])), -10.0)  # centre: 10 mm deep
    np.testing.assert_allclose(sdf.box_sdf(CONFIG, jnp.array([13.0, 0.0, 40.0])), 3.0)  # off a side face
    np.testing.assert_allclose(sdf.box_sdf(CONFIG, jnp.array([13.0, 14.0, 40.0])), 5.0)  # off an edge: 3-4-5
    np.testing.assert_allclose(sdf.box_sdf(CONFIG, jnp.array([12.0, 13.0, 84.0])), np.sqrt(4 + 9 + 16))  # a corner
    np.testing.assert_allclose(sdf.box_sdf(CONFIG, jnp.array([0.0, 9.0, 2.0])), -1.0)  # nearest face wins inside
    # Against brute force: the distance to the nearest of many points on the bar's surface.
    rng = np.random.default_rng(3)
    surface = rng.uniform(-1.0, 1.0, size=(400_000, 3))
    axis = rng.integers(0, 3, size=len(surface))
    surface[np.arange(len(surface)), axis] = np.sign(surface[np.arange(len(surface)), axis])
    surface = CONFIG.center + surface * CONFIG.half_extents
    queries = np.asarray(_points(40, seed=4))
    brute = np.array([np.linalg.norm(surface - q, axis=1).min() for q in queries])
    np.testing.assert_allclose(np.abs(np.asarray(sdf.box_sdf(CONFIG, jnp.asarray(queries)))), brute, atol=0.15)


def test_at_initialization_the_field_is_the_bar_exactly():
    params = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
    points = _points()
    np.testing.assert_array_equal(np.asarray(sdf.phi(CONFIG, params, points)), np.asarray(sdf.box_sdf(CONFIG, points)))
    # Exactly the bar, but not stuck there: the last layer has a gradient.
    gradient = jax.grad(lambda p: jnp.sum(sdf.phi(CONFIG, p, points) ** 2))(params)
    assert float(jnp.abs(gradient[-1][0]).max()) > 0.0


def test_volume_of_the_bar():
    """Within 0.5% of 20 x 20 x 80 = 32000 mm^3 (the check), and converging with the grid."""
    params = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
    assert CONFIG.bar_volume == 32000.0
    value = float(sdf.volume(CONFIG, params))
    assert abs(value / 32000.0 - 1.0) < 0.005
    coarse = float(sdf.volume(CONFIG, params, spacing=2.0))
    fine = float(sdf.volume(CONFIG, params, spacing=0.25))
    assert abs(fine - 32000.0) <= abs(coarse - 32000.0) + 1e-9
    # Differentiable in the weights, and a residual that pushes the surface out adds volume.
    grown = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
    grown = grown[:-1] + [(grown[-1][0], grown[-1][1] - 1.0)]  # f = -1 mm everywhere: phi drops, the body grows
    assert float(sdf.volume(CONFIG, grown)) > value + 100.0
    gradient = jax.grad(lambda p: sdf.volume(CONFIG, p))(params)
    assert float(gradient[-1][1][0]) < 0.0  # raising the last bias raises phi and shrinks the body


def test_gradient_norm_is_one_away_from_the_medial_axis():
    """The bar's distance field has unit gradient wherever one face, edge or corner is nearest."""
    params = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
    points = _points(6000, seed=5)
    q = np.abs(np.asarray(points) - CONFIG.center) - CONFIG.half_extents
    inside = np.all(q < 0.0, axis=1)
    ordered = np.sort(q, axis=1)
    # Inside, the medial axis is where the two nearest faces tie; outside, the field is smooth
    # except on the planes through the faces, where a component of q changes sign.
    away = np.where(inside, ordered[:, 2] - ordered[:, 1] > 0.05, np.abs(q).min(axis=1) > 0.05)
    assert away.sum() > 5000
    norms = np.linalg.norm(np.asarray(sdf.phi_gradient(CONFIG, params, points)), axis=1)
    np.testing.assert_allclose(norms[away], 1.0, atol=1e-12)
    assert float(sdf.eikonal_loss(CONFIG, params, points[away])) < 1e-24
    # On the surface the gradient is the outward normal.
    np.testing.assert_allclose(
        np.asarray(sdf.phi_gradient(CONFIG, params, jnp.array([[10.0, 1.0, 40.0], [2.0, -10.0, 30.0]]))),
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], atol=1e-12)


def test_a_random_residual_leaves_both_mounting_regions_unchanged():
    params = _random_params()
    rng = np.random.default_rng(6)
    low, high = CONFIG.envelope_bounds
    for z_range in ((-5.0, CONFIG.mount_zone), (CONFIG.length - CONFIG.mount_zone, CONFIG.length + 5.0)):
        points = rng.uniform(low - 8.0, high + 8.0, size=(3000, 3))
        points[:, 2] = rng.uniform(*z_range, size=3000)
        points = jnp.asarray(points)
        np.testing.assert_array_equal(
            np.asarray(sdf.phi(CONFIG, params, points)), np.asarray(sdf.box_sdf(CONFIG, points)))
        # The gradient too: the surface there keeps its normals.
        np.testing.assert_array_equal(
            np.asarray(sdf.phi_gradient(CONFIG, params, points[:200])),
            np.asarray(sdf.phi_gradient(CONFIG, sdf.init_params(CONFIG, jax.random.PRNGKey(0)), points[:200])))
    # Mid-span the same weights do change the field, so the test above is not vacuous.
    middle = jnp.asarray(rng.uniform([-12, -12, 25], [12, 12, 55], size=(500, 3)))
    assert float(jnp.abs(sdf.phi(CONFIG, params, middle) - sdf.box_sdf(CONFIG, middle)).max()) > 0.1
    assert float(sdf.eikonal_loss(CONFIG, params, middle)) > 1e-6


def test_the_mask_is_smooth_and_reaches_one():
    z = jnp.linspace(-5.0, 85.0, 9001)
    points = jnp.stack([jnp.zeros_like(z), jnp.zeros_like(z), z], axis=1)
    mask = np.asarray(sdf.mount_mask(CONFIG, points))
    assert mask.min() == 0.0 and mask.max() == 1.0
    assert np.all(mask[(np.asarray(z) <= 10.0) | (np.asarray(z) >= 70.0)] == 0.0)
    assert np.all(mask[(np.asarray(z) >= 20.0) & (np.asarray(z) <= 60.0)] == 1.0)
    # No jumps in the value or in the first two derivatives: each changes between samples by no
    # more than the next derivative allows. For the quintic step over a 10 mm transition those
    # are at most 1.875 / 10, 5.774 / 10^2 and 60 / 10^3 per mm.
    step = float(z[1] - z[0])
    first = np.diff(mask) / step
    second = np.diff(first) / step
    assert np.abs(np.diff(mask)).max() <= 1.01 * 0.1875 * step
    assert np.abs(np.diff(first)).max() <= 1.01 * 0.05774 * step
    assert np.abs(np.diff(second)).max() <= 1.05 * 0.060 * step
    assert np.abs(first).max() > 0.18  # and it does rise


def test_save_and_load_round_trip(tmp_path):
    config = sdf.SDFConfig(hidden=(8, 5), mount_zone=12.0)
    params = sdf.init_params(config, jax.random.PRNGKey(2))
    params = params[:-1] + [(params[-1][0] + 0.7, params[-1][1] - 0.2)]
    sdf.save(tmp_path / "nested" / "field.npz", config, params)
    loaded_config, loaded = sdf.load(tmp_path / "nested" / "field.npz")
    assert loaded_config == config
    assert [w.shape for w, _ in loaded] == [(8, 3), (5, 8), (1, 5)]
    points = _points(500)
    np.testing.assert_array_equal(
        np.asarray(sdf.phi(config, params, points)), np.asarray(sdf.phi(loaded_config, loaded, points)))


@pytest.mark.parametrize("spacing", [1.0, 0.5])
def test_volume_matches_a_shape_with_a_known_volume(spacing):
    """A uniform offset in the masked region: compare against a fine Monte Carlo count of phi < 0."""
    params = _random_params(seed=3, scale=0.05)
    estimate = float(sdf.volume(CONFIG, params, spacing=spacing))
    low, high = CONFIG.envelope_bounds
    samples = jnp.asarray(np.random.default_rng(7).uniform(low, high, size=(2_000_000, 3)))
    fraction = float(jnp.mean(sdf.phi(CONFIG, params, samples) < 0.0))
    reference = fraction * float(np.prod(high - low))
    assert abs(estimate / reference - 1.0) < 0.01
