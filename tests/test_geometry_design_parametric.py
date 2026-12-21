"""Thrust 4, step 3: the spline cross-section backend."""

import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import information, sensitivities, specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline
from diff_mat_char.geometry_design import backend as backends
from diff_mat_char.geometry_design import information_gradient, optimize_geometry, parametric, tetmesh

BACKEND = parametric.SectionSpline()
SCALE = np.repeat([4.0, 4.0, 3.0, 3.0, 0.5], BACKEND.controls)  # mm, mm, mm, mm, rad
needs_ftetwild = pytest.mark.skipif(not tetmesh.FTETWILD.exists(), reason="needs the fTetWild binary")


class _Bar:
    """A committed mesh of the bar, as a realization takes it."""

    def __init__(self, size, **options):
        self.specimen = specimen.load_beam(size, **options)
        self.points = self.specimen.rest_positions[: self.specimen.corner_count]
        self.tets = self.specimen.corner_tets
        self.boundary_vertices = np.unique(tetmesh.boundary_triangles(self.tets))


def _design(seed, rate=0.4):
    """A random design, scaled until its section changes by ``rate`` mm per mm along the axis."""
    design = np.random.default_rng(seed).normal(size=BACKEND.size) * SCALE
    for _ in range(6):
        design = design * rate / BACKEND.shear(design)
    return design


def test_there_are_forty_variables_and_zero_is_the_bar():
    assert BACKEND.size == 40 and 20 <= BACKEND.size <= 50
    bar = _Bar(5.0)
    np.testing.assert_array_equal(np.asarray(BACKEND.transform(jnp.asarray(bar.points), jnp.zeros(40))), bar.points)
    report = BACKEND.report(BACKEND.bar())
    assert report.violations() == [] and report.volume_fraction == pytest.approx(1.0, abs=1e-12)
    assert BACKEND.out_of_range(BACKEND.bar()) == ""


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_mounting_zones_move_by_nothing(seed):
    bar = _Bar(5.0)
    moved = np.asarray(BACKEND.transform(jnp.asarray(bar.points), jnp.asarray(_design(seed))))
    zone = BACKEND.frame.mount_zone
    held = (bar.points[:, 2] <= zone) | (bar.points[:, 2] >= BACKEND.frame.length - zone)
    assert held.sum() > 50
    np.testing.assert_array_equal(moved[held], bar.points[held])  # exactly, not to rounding
    np.testing.assert_array_equal(moved[:, 2], bar.points[:, 2])  # heights are never moved
    assert np.abs(moved - bar.points).max() > 0.5


def test_a_taper_is_a_special_case():
    """``a = b = w(z)``, nothing else: every cross-section is a square of half-width ``w``."""
    control = np.zeros((5, BACKEND.controls))
    control[0] = control[1] = np.linspace(-3.0, 2.0, BACKEND.controls)
    profile = BACKEND.profile(control.reshape(-1))
    np.testing.assert_allclose(profile["a"], profile["b"], atol=1e-12)
    assert np.all(profile["cx"] == 0.0) and np.all(profile["psi"] == 0.0)
    assert profile["a"][0] == profile["a"][-1] == 10.0  # the mounting faces are the bar's
    middle = np.abs(profile["z"] - 40.0).argmin()
    assert 7.0 < profile["a"][middle] < 12.0 and profile["a"].min() < 8.5
    bar = _Bar(5.0)
    moved = np.asarray(BACKEND.transform(jnp.asarray(bar.points), jnp.asarray(control.reshape(-1))))
    side = np.abs(bar.points[:, 0]) == 10.0  # nodes on the two x faces stay at x = +- w(z)
    np.testing.assert_allclose(np.abs(moved[side, 0]), np.interp(bar.points[side, 2], profile["z"], profile["a"]), atol=1e-3)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_maps_jacobian_matches_finite_differences(seed):
    """The map is linear in the half-widths and offsets and smooth in the twist: a central
    difference is exact to rounding for the former and to its own truncation for the latter."""
    realization = backends.MapRealization(BACKEND, BACKEND.bar(), _Bar(5.0))
    design = _design(seed)
    jacobian = realization.motion_jacobian(design)
    assert jacobian.shape == (3 * len(realization.boundary), BACKEND.size)
    step = 1.0e-5
    for column in range(BACKEND.size):
        bump = np.zeros(BACKEND.size)
        bump[column] = step
        numeric = (realization.nodes(design + bump, check=False) - realization.nodes(design - bump, check=False)
                   )[realization.boundary].reshape(-1) / (2.0 * step)
        np.testing.assert_allclose(jacobian[:, column], numeric, atol=1e-9)
    # The pull-back is the transpose of the Jacobian of all nodes.
    rng = np.random.default_rng(seed)
    cotangent, direction = rng.normal(size=realization.reference.shape), rng.normal(size=BACKEND.size)
    pushed = (realization.nodes(design + step * direction, check=False)
              - realization.nodes(design - step * direction, check=False)) / (2.0 * step)
    assert realization.pull(design, cotangent) @ direction == pytest.approx((cotangent * pushed).sum(), rel=1e-8)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_volume_is_the_integral_of_the_cross_section(seed):
    design = _design(seed)
    fraction, gradient = BACKEND.volume(design)
    direction = np.random.default_rng(seed).normal(size=BACKEND.size)
    step = 1.0e-5
    numeric = (BACKEND.volume(design + step * direction)[0] - BACKEND.volume(design - step * direction)[0]) / (2 * step)
    assert gradient @ direction == pytest.approx(numeric, rel=1e-8)
    # A mesh carried by the map has that volume, up to what straight edges miss of the map.
    bar = _Bar(2.5)
    moved = np.asarray(BACKEND.transform(jnp.asarray(bar.points), jnp.asarray(design)))
    mesh = tetmesh.tet_volumes(moved, bar.tets).sum() / tetmesh.tet_volumes(bar.points, bar.tets).sum()
    assert mesh == pytest.approx(fraction, abs=2.0e-3)


@pytest.mark.parametrize("size", [5.0, 2.5])
def test_no_element_inverts_anywhere_in_the_accepted_range(size):
    """Twenty designs at the edge of the accepted rate of change (0.5 mm per mm), random and
    alternating: every element keeps at least a fifth of the volume the map gives it (measured
    0.39 at worst). At twice that rate elements invert, and the design is refused."""
    realization = backends.MapRealization(BACKEND, BACKEND.bar(), _Bar(size))
    rng = np.random.default_rng(3)
    for trial in range(20):
        design = rng.normal(size=BACKEND.size) * SCALE
        if trial % 2:
            signs = (rng.choice([-1, 1], size=(5, 1)) * np.array([1, -1] * 4)[None, :]).reshape(-1)
            design = signs * SCALE * rng.uniform(0.3, 1.0, size=BACKEND.size)
        for _ in range(6):
            design = design * BACKEND.range.shear / BACKEND.shear(design)
        design *= 0.999
        if BACKEND.out_of_range(design):
            continue  # at this rate the design left the box of half-widths, offsets or twist
        assert realization.volume_ratio(design) > 0.2
        realization.nodes(design)  # accepted
    too_sharp = _design(5, rate=1.0)
    assert "per mm" in BACKEND.out_of_range(too_sharp)
    with pytest.raises(backends.MotionError):
        realization.nodes(too_sharp)


def test_the_checks_and_penalties_see_a_thin_or_oversized_design():
    options = optimize_geometry.Options()
    penalty = BACKEND.penalties(options)
    assert penalty(BACKEND.bar())[0] == 0.0
    thin = np.zeros((5, BACKEND.controls))
    thin[0] = -8.5  # a = 1.5 mm mid-span: a 3 mm wall
    report = BACKEND.report(thin.reshape(-1))
    assert report.minimum_feature == pytest.approx(3.0, abs=1e-6)
    assert any("feature" in violation for violation in report.violations())
    value, gradient = penalty(thin.reshape(-1))
    assert value > 0.0 and gradient.shape == (BACKEND.size,) and gradient[:BACKEND.controls].min() < 0.0
    wide = np.zeros((5, BACKEND.controls))
    wide[0] = wide[1] = 5.5  # 31 mm across: outside the 30 mm envelope
    report = BACKEND.report(wide.reshape(-1))
    assert report.envelope_margin < 0.0 and any("envelope" in violation for violation in report.violations())
    assert BACKEND.out_of_range(wide.reshape(-1)) != ""


@pytest.mark.cuda
def test_the_information_gradient_in_the_design_variables_matches_finite_differences():
    """As the neural backend's test: the adjoint, pulled back through the map, against a central
    difference of log det on the same mesh. Held to the same 2e-4."""
    bar = _Bar(5.0, dt=2.0e-3, quadratic=True)
    design = _design(4, rate=0.25)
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
        direction = np.random.default_rng(seed).normal(size=BACKEND.size) * SCALE
        direction /= np.abs(realization.motion_jacobian(design) @ direction).max()  # 1 mm of boundary motion
        numeric = (log_det(design + step * direction) - log_det(design - step * direction)) / (2.0 * step)
        assert abs(gradient @ direction - numeric) < 2.0e-4 * abs(numeric), seed


@needs_ftetwild
@pytest.mark.cuda
def test_the_shared_optimizer_drives_the_backend_at_equal_volume():
    """Five evaluations on a quadratic 5 mm mesh: the optimizer the neural field uses, unchanged,
    climbs with the spline sections, never remeshes for travel, and keeps the bar's volume."""
    options = optimize_geometry.Options(edge_length=5.0, quadratic=True, updates=4, evaluations=5, equal_volume=True)
    control = optimize_geometry.optimize.load_controls(optimize_geometry.optimize.DESIGN_PATH)["optimized"]
    result = optimize_geometry.optimize_shape(BACKEND, BACKEND.bar(), control, options, log=lambda *_: None)
    history = result.history
    assert {row["mesh"] for row in history} == {1}  # a map needs no remeshing
    accepted = [row for row in history if row["accepted"] and row["note"] == "trial"]
    assert accepted and accepted[-1]["merit"] > history[0]["merit"]
    assert all(abs(row["volume"] - 1.0) < 0.25 * options.volume_tolerance for row in history)
    assert result.best["violations"] == [] and np.abs(result.design).max() > 0.0


def test_the_mounting_mask_is_the_fields_own():
    from diff_mat_char.geometry_design import sdf

    z = np.linspace(0.0, BACKEND.frame.length, 161)
    points = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
    np.testing.assert_allclose(BACKEND._mask(z), np.asarray(sdf.mount_mask(BACKEND.frame, jnp.asarray(points))), atol=1e-15)
