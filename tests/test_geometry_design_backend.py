"""Thrust 4, step 1: the interface between the shape optimizer and a geometry representation."""

import inspect

import jax
import numpy as np
import pytest

from diff_mat_char.geometry_design import backend as backends
from diff_mat_char.geometry_design import constraints, mesh_motion, optimize_geometry, sdf

CONFIG = sdf.SDFConfig()
BAR = sdf.init_params(CONFIG, jax.random.PRNGKey(0))


def test_design_variables_are_the_weights_flattened_and_back():
    backend = backends.NeuralSDF(CONFIG)
    design = backend.design_of(BAR)
    assert design.ndim == 1 and design.size == backend.size
    np.testing.assert_array_equal(design, backend.bar())
    for (w, b), (v, c) in zip(BAR, backend.native(design)):
        np.testing.assert_array_equal(np.asarray(w), np.asarray(v))
        np.testing.assert_array_equal(np.asarray(b), np.asarray(c))


def test_the_report_is_the_fields_mesh_free_check():
    backend = backends.NeuralSDF(CONFIG)
    assert backend.report(backend.bar()) == constraints.check_geometry(constraints.field_of(CONFIG, BAR), CONFIG)
    assert backend.report(backend.bar()).violations() == []


def test_the_bar_pays_no_penalty_and_the_gradient_is_in_the_design_variables():
    backend = backends.NeuralSDF(CONFIG)
    penalty = backend.penalties(optimize_geometry.Options())
    value, gradient = penalty(backend.bar())
    assert gradient.shape == (backend.size,) and np.all(np.isfinite(gradient))
    assert 0.0 <= value < 1.0e-3  # only the Eikonal term's rounding
    # A fattened shape leaves the volume band's inner edge and pays for it.
    fat = backend.design_of([(w, b) for w, b in BAR[:-1]] + [(BAR[-1][0], BAR[-1][1] - 2.0)])
    assert penalty(fat)[0] > value


def test_a_mesh_that_cannot_follow_raises_the_backends_own_error():
    assert issubclass(backends.MotionError, RuntimeError)
    assert not issubclass(backends.MotionError, mesh_motion.MeshMotionError)
    source = inspect.getsource(backends.NeuralSDFRealization.nodes)
    assert "MeshMotionError" in source and "MotionError(" in source


def test_the_shared_optimizer_names_no_representation():
    """``optimize_shape``, ``assess_design`` and ``validate`` reach the shape only through the
    backend: no field, mesher or mesh-motion call in them."""
    for function in (optimize_geometry.optimize_shape, optimize_geometry.assess_design, optimize_geometry.validate):
        source = inspect.getsource(function)
        for name in ("sdf.", "tetmesh.", "mesh_motion", "extraction", "field_of", "ravel_pytree"):
            assert name not in source, (function.__name__, name)


# ---- step 2a: equal volume ------------------------------------------------------------------

def test_the_bar_measures_exactly_its_own_volume_and_the_gradient_is_right():
    backend = backends.NeuralSDF(CONFIG)
    bar = backend.bar()
    fraction, gradient = backend.volume(bar)
    assert fraction == pytest.approx(1.0, abs=1e-12)
    direction = 1.0e-4 * np.random.default_rng(0).normal(size=bar.size)
    measured = 0.5 * (backend.volume(bar + direction)[0] - backend.volume(bar - direction)[0])
    assert measured == pytest.approx(gradient @ direction, rel=1e-6)


def test_equal_volume_narrows_the_band_to_the_bars_volume_and_keeps_the_other_limits():
    plain = optimize_geometry.Options()
    assert plain.hard_limits == plain.limits
    equal = optimize_geometry.Options(equal_volume=True)
    limits = equal.hard_limits
    assert (limits.volume_low, limits.volume_high) == (1.0 - equal.volume_tolerance, 1.0 + equal.volume_tolerance)
    assert equal.volume_tolerance == 0.005
    assert (limits.minimum_feature, limits.max_stretch) == (plain.limits.minimum_feature, plain.limits.max_stretch)
    # A design 1% over the bar's volume is a violation there and not in the 110% band.
    over = constraints.GeometryReport(0.0, 5.0, 1.01, 8.0, 1, True, 0.005)
    inside = np.full(8, 0.5)
    assert optimize_geometry._violations(over, inside, 1.4, plain) == []
    assert len(optimize_geometry._violations(over, inside, 1.4, equal)) == 1


def test_a_step_in_the_volume_tangent_put_back_on_the_surface_keeps_the_bars_volume():
    """The two operations of equal-volume mode, with the identity as metric: a direction with
    its volume-changing part removed changes the volume only to second order, and two Newton
    steps along the volume gradient remove what is left."""
    backend = backends.NeuralSDF(CONFIG)
    bar = backend.bar()
    _, normal = backend.volume(bar)
    step = np.random.default_rng(1).normal(size=bar.size)
    step = 0.05 * step / np.linalg.norm(step)
    drift_plain = abs(backend.volume(bar + step)[0] - 1.0)
    tangent = step - (normal @ step) / (normal @ normal) * normal
    trial = bar + tangent
    drift_tangent = abs(backend.volume(trial)[0] - 1.0)
    for _ in range(2):
        fraction, gradient = backend.volume(trial)
        trial = trial - (fraction - 1.0) / (gradient @ normal) * normal
    assert drift_tangent < drift_plain
    assert abs(backend.volume(trial)[0] - 1.0) < 1.0e-6
