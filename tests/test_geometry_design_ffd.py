"""Thrust 4, step 4: the free-form-deformation backend."""

import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import information, sensitivities, specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline
from diff_mat_char.geometry_design import backend as backends
from diff_mat_char.geometry_design import ffd, information_gradient, optimize_geometry, tetmesh

BACKEND = ffd.FreeFormDeformation()
needs_ftetwild = pytest.mark.skipif(not tetmesh.FTETWILD.exists(), reason="needs the fTetWild binary")


class _Bar:
    """A committed mesh of the bar, as a realization takes it."""

    def __init__(self, size, **options):
        self.specimen = specimen.load_beam(size, **options)
        self.points = self.specimen.rest_positions[: self.specimen.corner_count]
        self.tets = self.specimen.corner_tets
        self.boundary_vertices = np.unique(tetmesh.boundary_triangles(self.tets))


def _design(seed, size=0.4, rough=False):
    """A random design scaled to a displacement gradient of ``size``; ``rough`` alternates the
    sign from one control layer to the next along the axis."""
    rng = np.random.default_rng(seed)
    design = rng.normal(size=BACKEND.size)
    if rough:
        layers = np.array([1, -1] * 3)[None, None, :, None]
        design = (np.abs(design.reshape(BACKEND.shape)) * layers * rng.choice([-1, 1], size=(4, 4, 1, 3))).reshape(-1)
    return design * size / BACKEND.gradient_size(design)


def test_the_lattice_is_four_by_four_by_ten_with_two_layers_fixed_at_each_end():
    lattice = BACKEND.lattice
    assert (lattice.across, lattice.along, lattice.fixed) == (4, 10, 2)
    assert BACKEND.shape == (4, 4, 6, 3) and BACKEND.size == 288
    # Mid-span the free control points carry everything: moving them all by one vector moves a
    # point by that vector. In a mounting zone they carry nothing.
    weights = np.asarray(BACKEND._weights(np.array([[0.0, 0.0, 40.0], [3.0, -7.0, 40.0], [0.0, 0.0, 10.0], [4.0, 4.0, 3.0]])))
    np.testing.assert_allclose(weights.sum(axis=1), [1.0, 1.0, 0.0, 0.0], atol=1e-14)


def test_zero_is_the_bar():
    bar = _Bar(5.0)
    np.testing.assert_array_equal(np.asarray(BACKEND.transform(jnp.asarray(bar.points), jnp.zeros(BACKEND.size))), bar.points)
    report = BACKEND.report(BACKEND.bar())
    assert report.violations() == [] and report.volume_fraction == pytest.approx(1.0, abs=1e-12)
    assert report.minimum_feature == pytest.approx(20.0) and BACKEND.out_of_range(BACKEND.bar()) == ""


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_mounting_zones_move_by_nothing_and_the_join_is_smooth(seed):
    bar = _Bar(5.0)
    design = _design(seed)
    moved = np.asarray(BACKEND.transform(jnp.asarray(bar.points), jnp.asarray(design)))
    zone = BACKEND.frame.mount_zone
    held = (bar.points[:, 2] <= zone) | (bar.points[:, 2] >= BACKEND.frame.length - zone)
    assert held.sum() > 50
    np.testing.assert_array_equal(moved[held], bar.points[held])  # exactly
    assert np.abs(moved - bar.points).max() > 0.5
    # Two fixed layers: the displacement gradient vanishes where the lattice meets a zone.
    at_join = np.array([[3.0, -4.0, zone], [-7.0, 2.0, BACKEND.frame.length - zone]])
    gradients = np.asarray(BACKEND._gradients(BACKEND._gradient_weights(at_join), design))
    assert np.abs(gradients).max() < 1e-12


@pytest.mark.parametrize("seed", [0, 1])
def test_the_maps_jacobian_matches_finite_differences(seed):
    """The map is linear in the design: its Jacobian is constant and a difference quotient is
    exact to rounding."""
    realization = backends.MapRealization(BACKEND, BACKEND.bar(), _Bar(5.0))
    design = _design(seed)
    jacobian = realization.motion_jacobian(design)
    assert jacobian.shape == (3 * len(realization.boundary), BACKEND.size)
    np.testing.assert_array_equal(jacobian, realization.motion_jacobian(BACKEND.bar()))  # constant
    rng = np.random.default_rng(seed)
    step = 1.0e-3
    for _ in range(5):
        direction = rng.normal(size=BACKEND.size)
        numeric = (realization.nodes(design + step * direction, check=False)
                   - realization.nodes(design - step * direction, check=False))[realization.boundary].reshape(-1) / (2 * step)
        np.testing.assert_allclose(jacobian @ direction, numeric, atol=1e-10)
    cotangent, direction = rng.normal(size=realization.reference.shape), rng.normal(size=BACKEND.size)
    pushed = (realization.nodes(design + direction, check=False) - realization.nodes(design, check=False))
    assert realization.pull(design, cotangent) @ direction == pytest.approx((cotangent * pushed).sum(), rel=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_volume_is_the_integral_of_the_maps_determinant(seed):
    design = _design(seed)
    fraction, gradient = BACKEND.volume(design)
    direction = np.random.default_rng(seed).normal(size=BACKEND.size)
    step = 1.0e-5
    numeric = (BACKEND.volume(design + step * direction)[0] - BACKEND.volume(design - step * direction)[0]) / (2 * step)
    assert gradient @ direction == pytest.approx(numeric, rel=1e-7)
    # A fine mesh carried by the map has that volume.
    bar = _Bar(1.6)
    moved = np.asarray(BACKEND.transform(jnp.asarray(bar.points), jnp.asarray(design)))
    mesh = tetmesh.tet_volumes(moved, bar.tets).sum() / tetmesh.tet_volumes(bar.points, bar.tets).sum()
    assert mesh == pytest.approx(fraction, abs=2.0e-4)
    # The determinant itself is positive everywhere in the accepted range.
    assert BACKEND.local_volume(bar.points, design).min() > 0.3


@pytest.mark.parametrize("size", [5.0, 2.5])
def test_no_element_inverts_anywhere_in_the_accepted_range(size):
    """Twenty designs at the edge of the accepted displacement gradient (0.5), random and
    alternating from layer to layer: every element keeps at least a fifth of the volume the
    map gives it (measured 0.55 at worst). At 1.0 the map itself folds and the design is
    refused."""
    realization = backends.MapRealization(BACKEND, BACKEND.bar(), _Bar(size))
    for seed in range(20):
        design = _design(seed, size=0.999 * BACKEND.range.gradient, rough=bool(seed % 2))
        if BACKEND.out_of_range(design):
            continue  # at this gradient a control point left the displacement bound
        assert realization.volume_ratio(design) > 0.2
        realization.nodes(design)  # accepted
    folded = _design(3, size=1.0, rough=True)
    assert "gradient" in BACKEND.out_of_range(folded) or "displaced" in BACKEND.out_of_range(folded)
    with pytest.raises(backends.MotionError):
        realization.nodes(folded)


def test_the_checks_and_penalties_see_a_thin_or_oversized_design():
    options = optimize_geometry.Options()
    penalty = BACKEND.penalties(options)
    value, gradient = penalty(BACKEND.bar())
    assert value == 0.0 and np.all(np.isfinite(gradient))
    # Pull the two x faces together mid-span: the outer columns of control points move inwards.
    squeeze = np.zeros(BACKEND.shape)
    # (8.5 mm each: past the 6 mm the range accepts, which alone keeps a squeezed wall at 8 mm.)
    squeeze[0, :, :, 0], squeeze[-1, :, :, 0] = 8.5, -8.5
    squeeze[1, :, :, 0], squeeze[-2, :, :, 0] = 2.8, -2.8
    report = BACKEND.report(squeeze.reshape(-1))
    assert report.minimum_feature < 4.0 and any("feature" in violation for violation in report.violations())
    value, gradient = penalty(squeeze.reshape(-1))
    assert value > 0.0 and gradient.shape == (BACKEND.size,) and np.all(np.isfinite(gradient))
    assert gradient.reshape(BACKEND.shape)[0, :, :, 0].max() > 0.0  # the penalty wants the face back out
    bulge = -0.7 * squeeze  # the same faces pushed out 6 mm, past the 30 mm envelope
    report = BACKEND.report(bulge.reshape(-1))
    assert report.envelope_margin < 0.0 and any("envelope" in violation for violation in report.violations())
    assert BACKEND.out_of_range(bulge.reshape(-1)) != ""


@pytest.mark.cuda
def test_the_information_gradient_in_the_design_variables_matches_finite_differences():
    """As the neural backend's test: the adjoint, pulled back through the map, against a central
    difference of log det on the same mesh. Held to the same 2e-4."""
    bar = _Bar(5.0, dt=2.0e-3, quadratic=True)
    design = _design(4, size=0.2)
    realization = backends.MapRealization(BACKEND, design, bar)
    control = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.4, -0.3, 0.6, 0.01, -0.012, 0.015]])
    spline = PoseSpline(jnp.asarray(control), duration=10 * 2.0e-3)

    def log_det(at):
        moved = realization.specimen.with_rest_positions(realization.nodes(at))
        return information.log_det(information.fisher_information(
            sensitivities.tangent_sensitivities(moved, spline).jacobian, optimize_geometry.Options().noise))

    found = information_gradient.log_det_shape_gradient(realization.specimen, spline)
    gradient = realization.pull(design, found.rest_gradient)
    assert gradient.shape == (BACKEND.size,)
    step = 1.0e-3
    for seed in (0, 1, 2):
        direction = np.random.default_rng(seed).normal(size=BACKEND.size)
        direction /= np.abs(realization.motion_jacobian(design) @ direction).max()  # 1 mm of boundary motion
        numeric = (log_det(design + step * direction) - log_det(design - step * direction)) / (2.0 * step)
        assert abs(gradient @ direction - numeric) < 2.0e-4 * abs(numeric), seed


@needs_ftetwild
@pytest.mark.cuda
def test_the_shared_optimizer_drives_the_backend_at_equal_volume():
    """Five evaluations on a quadratic 5 mm mesh: the optimizer the neural field uses, unchanged,
    climbs with the lattice, never remeshes for travel, and keeps the bar's volume."""
    options = optimize_geometry.Options(edge_length=5.0, quadratic=True, updates=4, evaluations=5, equal_volume=True)
    control = optimize_geometry.optimize.load_controls(optimize_geometry.optimize.DESIGN_PATH)["optimized"]
    result = optimize_geometry.optimize_shape(BACKEND, BACKEND.bar(), control, options, log=lambda *_: None)
    history = result.history
    assert {row["mesh"] for row in history} == {1}  # a map needs no remeshing
    accepted = [row for row in history if row["accepted"] and row["note"] == "trial"]
    assert accepted and accepted[-1]["merit"] > history[0]["merit"]
    assert all(abs(row["volume"] - 1.0) < 0.25 * options.volume_tolerance for row in history)
    assert result.best["violations"] == [] and np.abs(result.design).max() > 0.0
