"""Step 6: Fisher information and parameter recovery."""

import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import estimate, information, specimen
from diff_mat_char.experiment_design.observations import MINI40_SI_40_2, SensorNoise
from diff_mat_char.experiment_design.sensitivities import Sensitivities
from diff_mat_char.experiment_design.trajectory import PoseSpline

CONTROL = np.array(
    [[1.0, -0.5, 2.0, 0.05, -0.08, 0.20],
     [2.0, 1.5, 3.0, -0.10, 0.06, 0.35],
     [-1.0, 0.5, 1.0, 0.04, 0.02, -0.15]]
)


def test_information_matrix_is_symmetric_positive_semidefinite():
    rng = np.random.default_rng(0)
    for _ in range(20):
        jacobian = rng.normal(size=(rng.integers(1, 30), 6, 2)) * rng.lognormal(size=(1, 6, 2), sigma=3.0)
        info = information.fisher_information(jacobian, MINI40_SI_40_2)
        np.testing.assert_array_equal(info, info.T)
        assert np.all(np.linalg.eigvalsh(info) >= -1e-12 * np.abs(info).max())
    # The definition, entry by entry.
    jacobian = rng.normal(size=(5, 6, 2))
    expected = sum(s.T @ MINI40_SI_40_2.precision @ s for s in jacobian)
    np.testing.assert_allclose(information.fisher_information(jacobian, MINI40_SI_40_2), expected, rtol=1e-13)


def test_one_sensitivity_direction_gives_a_singular_matrix_and_no_d_optimal_value():
    """If every row of S is a multiple of one direction in parameter space, one combination is unobservable."""
    rng = np.random.default_rng(1)
    jacobian = rng.normal(size=(12, 6, 1)) * np.array([[[2.0, -1.0]]])
    info = information.fisher_information(jacobian, MINI40_SI_40_2)
    assert np.all(np.linalg.eigvalsh(info) >= -1e-9 * np.abs(info).max())
    assert information.log_det(info) < np.log(1e-9 * np.abs(info).max() ** 2)
    assert information.log_det(np.zeros((2, 2))) == float("-inf")


def test_information_is_additive_and_scales_with_noise():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(7, 6, 2)), rng.normal(size=(4, 6, 2))
    whole = information.fisher_information(np.concatenate([a, b]), MINI40_SI_40_2)
    np.testing.assert_allclose(
        whole, information.fisher_information(a, MINI40_SI_40_2) + information.fisher_information(b, MINI40_SI_40_2))
    quieter = SensorNoise(MINI40_SI_40_2.sigma / 2.0)
    np.testing.assert_allclose(information.fisher_information(a, quieter), 4.0 * information.fisher_information(a, MINI40_SI_40_2))
    np.testing.assert_allclose(
        information.standard_errors(whole) ** 2, np.diag(np.linalg.inv(whole)), rtol=1e-12)


class _LinearModel:
    """wrench = A beta: Gauss-Newton must land on the weighted least-squares solution in one step."""

    def __init__(self, matrix):
        self.matrix = matrix

    def wrenches(self, beta):
        return self.matrix @ np.asarray(beta)

    def linearize(self, beta):
        return Sensitivities(self.wrenches(beta), self.matrix, np.asarray(beta, dtype=np.float64))


def test_gauss_newton_solves_a_linear_model_exactly():
    rng = np.random.default_rng(3)
    matrix = rng.normal(size=(15, 6, 2))
    model = _LinearModel(matrix)
    truth = np.array([0.45, 4.0])
    measured = model.wrenches(truth) + MINI40_SI_40_2.sample(rng, (15,))
    weights = np.tile(1.0 / MINI40_SI_40_2.sigma**2, 15)
    design = matrix.reshape(-1, 2)
    expected = np.linalg.solve(design.T @ (weights[:, None] * design), design.T @ (weights * measured.ravel()))
    for refresh in (True, False):
        result = estimate.estimate_parameters(model, measured, MINI40_SI_40_2, [1.0, 1.0], refresh_jacobian=refresh)
        np.testing.assert_allclose(result.parameters, expected, rtol=1e-10)
        assert result.converged and result.iterations == 2  # the second step is zero and ends it
    with pytest.raises(ValueError):
        estimate.estimate_parameters(model, measured, MINI40_SI_40_2, [1.0, 1.0], linearization=model.linearize(truth))


@pytest.fixture(scope="module")
def beam_model():
    beam = specimen.load_beam(5.0, dt=2.0e-3)
    return estimate.WrenchModel(beam, PoseSpline(jnp.asarray(CONTROL), duration=0.12))


@pytest.mark.cuda
def test_noise_free_recovery_from_a_wrong_start(beam_model):
    """Full Gauss-Newton from 20% above and 30% below the truth finds it."""
    truth = np.array(specimen.lame_parameters(1.31, 0.45))
    exact = beam_model.wrenches(truth)
    result = estimate.estimate_parameters(beam_model, exact, MINI40_SI_40_2, truth * np.array([1.2, 0.7]))
    assert result.converged
    errors = information.standard_errors(result.information)
    assert np.all(np.abs(result.parameters - truth) < 1e-3 * errors)
    # The information matrix of a real trajectory: symmetric, positive definite, strongly anisotropic.
    np.testing.assert_array_equal(result.information, result.information.T)
    eigenvalues = np.linalg.eigvalsh(result.information)
    assert eigenvalues[0] > 0.0 and eigenvalues[1] / eigenvalues[0] > 1e3


@pytest.mark.cuda
@pytest.mark.slow
def test_monte_carlo_recovery_matches_the_cramer_rao_bound(beam_model):
    """150 noisy experiments: the spread of the estimates is the bound, within sampling error.

    Sampling error of a variance from N draws is sqrt(2 / (N - 1)) of it; three of those is the
    acceptance band (0.35 here). The mean error is held to three standard errors of the mean, and
    the normalized squared error, chi-square with 2 degrees of freedom, to three of its own.
    """
    samples = 150
    truth = np.array(specimen.lame_parameters(1.31, 0.45))
    run = estimate.monte_carlo(beam_model, MINI40_SI_40_2, truth, samples, np.random.default_rng(7))
    bound = information.cramer_rao_bound(run.information)
    band = 3.0 * np.sqrt(2.0 / (samples - 1))
    np.testing.assert_allclose(np.diag(run.covariance) / np.diag(bound), 1.0, atol=band)
    assert np.all(np.abs(run.errors.mean(axis=0)) < 3.0 * np.sqrt(np.diag(bound) / samples))
    normalized = np.einsum("ni,ij,nj->n", run.errors, run.information, run.errors)
    assert abs(normalized.mean() - 2.0) < 3.0 * 2.0 / np.sqrt(samples)
    correlation = bound[0, 1] / np.sqrt(bound[0, 0] * bound[1, 1])
    assert abs(np.corrcoef(run.errors.T)[0, 1] - correlation) < 3.0 * (1.0 - correlation**2) / np.sqrt(samples)
