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
