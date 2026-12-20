"""Step 5: finite-difference sensitivities of the wrench trajectory to (mu, lam)."""

import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import sensitivities as sens
from diff_mat_char.experiment_design import specimen
from diff_mat_char.experiment_design.observations import MINI40_SI_40_2
from diff_mat_char.experiment_design.trajectory import PoseSpline

CONTROL = np.array(
    [[1.0, -0.5, 2.0, 0.05, -0.08, 0.20],
     [2.0, 1.5, 3.0, -0.10, 0.06, 0.35],
     [-1.0, 0.5, 1.0, 0.04, 0.02, -0.15]]
)


def _entrywise_change(a, b, scale):
    """Largest change of any entry, each measured against its own (axis, parameter) scale."""
    return (np.abs(a - b).max(axis=0) / scale).max()


def _weighted_change(a, b):
    """Largest change in noise units, per parameter: the quantity the Fisher information is built from."""
    sigma = MINI40_SI_40_2.sigma[None, :, None]
    scale = np.abs(b / sigma).max(axis=(0, 1))
    return (np.abs((a - b) / sigma).max(axis=(0, 1)) / scale).max()


@pytest.mark.cuda
def test_sensitivities_are_converged_in_the_step_over_a_decade():
    """Dynamic six-DoF motion under gravity: relative steps 1e-2, 3e-3 and 1e-3 agree.

    Two measures. Weighted by the sensor noise, per parameter (what the information matrix
    sees): within 1e-4. Entry by entry, each of the twelve (axis, parameter) pairs against its
    own largest value, so that the weak lam sensitivities count as much as the mu ones: within
    5e-4. Measured: 2e-5 to 4e-5, and 4e-5 to 1e-4. The floor is the solver's run-to-run noise.
    """
    beam = specimen.load_beam(5.0, dt=2.0e-3)
    spline = PoseSpline(jnp.asarray(CONTROL), duration=0.12)
    steps = (3.0e-2, 1.0e-2, 3.0e-3, 1.0e-3)
    results = [sens.finite_difference_sensitivities(beam, spline, relative_step=h) for h in steps]
    jacobians = [r.jacobian for r in results]
    assert jacobians[0].shape == (60, 6, 2)
    scale = np.abs(jacobians[2]).max(axis=0)
    assert np.all(scale > 0.0)

    # The decade 1e-2 .. 1e-3: converged.
    for a, b in ((1, 2), (2, 3), (1, 3)):
        assert _weighted_change(jacobians[a], jacobians[b]) < 1.0e-4
        assert _entrywise_change(jacobians[a], jacobians[b], scale) < 5.0e-4
    # Above it the truncation error is visible and shrinking, as a central difference should.
    assert _weighted_change(jacobians[0], jacobians[1]) > 3.0 * _weighted_change(jacobians[1], jacobians[2])
    # The nominal trajectory does not depend on the step.
    np.testing.assert_allclose(
        results[0].wrenches, results[3].wrenches, rtol=0, atol=1e-6 * np.abs(results[0].wrenches).max())
    assert sens.RELATIVE_STEP == steps[2]


@pytest.mark.cuda
def test_static_wrench_is_homogeneous_of_degree_one_in_the_moduli():
    """Without inertia or gravity, scaling (mu, lam) together scales the wrench: S . beta = w.

    The energy is linear in the moduli, so the equilibrium shape depends only on their ratio
    and the forces scale with them. Euler's identity then ties the sensitivities to the wrench
    itself, with no finite difference on the right-hand side.
    """
    beam = specimen.load_beam(5.0, dt=1.0, gravity=(0.0, 0.0, 0.0))
    spline = PoseSpline(jnp.asarray(CONTROL), duration=40.0)
    result = sens.finite_difference_sensitivities(beam, spline)
    np.testing.assert_allclose(
        result.jacobian @ result.parameters, result.wrenches, rtol=0, atol=1e-4 * np.abs(result.wrenches).max())
    np.testing.assert_allclose(result.parameters, specimen.lame_parameters(1.31, 0.45))


@pytest.mark.cuda
def test_tangent_sensitivities_match_the_finite_difference_reference():
    """Dynamic six-DoF motion under gravity: the solver's tangent against central differences.

    The reference is good to about 1e-4 entry by entry (see the convergence test); the two are
    held to 2e-4 there and to 5e-5 in noise-weighted terms. Measured: 1e-5 and 4e-6.
    """
    beam = specimen.load_beam(5.0, dt=2.0e-3)
    spline = PoseSpline(jnp.asarray(CONTROL), duration=0.12)
    by_tangent = sens.tangent_sensitivities(beam, spline)
    reference = sens.finite_difference_sensitivities(beam, spline)
    assert by_tangent.jacobian.shape == reference.jacobian.shape == (60, 6, 2)
    scale = np.abs(reference.jacobian).max(axis=0)
    assert _entrywise_change(by_tangent.jacobian, reference.jacobian, scale) < 2.0e-4
    assert _weighted_change(by_tangent.jacobian, reference.jacobian) < 5.0e-5
    np.testing.assert_allclose(
        by_tangent.wrenches, reference.wrenches, rtol=0, atol=1e-7 * np.abs(reference.wrenches).max())
    np.testing.assert_array_equal(by_tangent.parameters, reference.parameters)
    # The tangent is as repeatable as the rollout itself, which finite differences are not.
    again = sens.tangent_sensitivities(beam, spline)
    assert _entrywise_change(again.jacobian, by_tangent.jacobian, scale) < 1.0e-7


@pytest.mark.cuda
def test_tangent_sensitivities_satisfy_the_euler_identity_without_any_finite_difference():
    """Static, gravity off: S . beta = w, to 1e-6 of the largest wrench component (measured 1e-7)."""
    beam = specimen.load_beam(5.0, dt=1.0, gravity=(0.0, 0.0, 0.0))
    spline = PoseSpline(jnp.asarray(CONTROL), duration=40.0)
    result = sens.tangent_sensitivities(beam, spline)
    np.testing.assert_allclose(
        result.jacobian @ result.parameters, result.wrenches, rtol=0, atol=1e-6 * np.abs(result.wrenches).max())
