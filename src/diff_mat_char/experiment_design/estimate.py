"""Recovering the material parameters from a measured wrench trajectory.

Weighted nonlinear least squares, solved by Gauss-Newton: with ``r = measured - wrench(beta)``,

    beta <- beta + (S^T W S)^-1 S^T W r,        W = Sigma^-1 at every step

For Gaussian noise this is the maximum-likelihood estimate, and ``S^T W S`` is the Fisher
information of ``information.fisher_information``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple

import numpy as np

from diff_mat_char.experiment_design import information, observations, sensitivities
from diff_mat_char.experiment_design.observations import SensorNoise
from diff_mat_char.experiment_design.specimen import Specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline


@dataclass(frozen=True)
class WrenchModel:
    """The forward model of one experiment: parameters in, wrench trajectory (and sensitivities) out.

    ``sensitivity_function(specimen, spline, solver=...)`` returns a ``Sensitivities``; the
    default is the solver's tangent, and ``sensitivities.finite_difference_sensitivities`` is the
    slower independent alternative.
    """

    specimen: Specimen
    spline: PoseSpline
    solver: object = None
    sensitivity_function: Callable = sensitivities.tangent_sensitivities

    def wrenches(self, beta) -> np.ndarray:
        return observations.measure(self.specimen.with_material(*beta), self.spline, self.solver).wrenches

    def linearize(self, beta) -> sensitivities.Sensitivities:
        return self.sensitivity_function(self.specimen.with_material(*beta), self.spline, solver=self.solver)


class Estimate(NamedTuple):
    parameters: np.ndarray  # (P,)
    information: np.ndarray  # (P, P) at the Jacobian last used
    iterations: int
    converged: bool
    last_step: np.ndarray  # (P,) the final update, for judging convergence


def gauss_newton_step(jacobian, residual, noise: SensorNoise) -> tuple[np.ndarray, np.ndarray]:
    """One update ``(S^T W S)^-1 S^T W r`` and the information matrix it used."""
    weight = 1.0 / np.asarray(noise.sigma) ** 2
    info = information.fisher_information(jacobian, noise)
    gradient = np.einsum("kaj,a,ka->j", jacobian, weight, residual)
    return np.linalg.solve(info, gradient), info


def estimate_parameters(model: WrenchModel, measured, noise: SensorNoise, start, *,
                        linearization: sensitivities.Sensitivities | None = None,
                        refresh_jacobian: bool = True, tolerance: float = 1.0e-3,
                        max_iterations: int = 20) -> Estimate:
    """Gauss-Newton from ``start``.

    Stops when every component of an update is below ``tolerance`` Cramer-Rao standard errors:
    the estimate has then stopped moving on the scale of its own uncertainty.

    ``linearization`` is the model linearized at ``start``, if the caller already has it (many
    estimates from one start share it). With ``refresh_jacobian=False`` the Jacobian of the
    first iteration is kept and each later iteration costs one rollout instead of a full
    linearization; the iteration then converges to the root of ``S0^T W r(beta) = 0``, which
    differs from the least-squares minimizer only at second order in the distance moved.
    """
    measured = np.asarray(measured)
    beta = np.asarray(start, dtype=np.float64).copy()
    current = model.linearize(beta) if linearization is None else linearization
    if not np.allclose(current.parameters, beta, rtol=1e-12, atol=0.0):
        raise ValueError("linearization was not made at start")
    wrenches, jacobian = current.wrenches, current.jacobian
    step = np.full_like(beta, np.inf)
    info = None
    for iteration in range(1, max_iterations + 1):
        step, info = gauss_newton_step(jacobian, measured - wrenches, noise)
        beta = beta + step
        if np.all(np.abs(step) < tolerance * information.standard_errors(info)):
            return Estimate(beta, info, iteration, True, step)
        if refresh_jacobian:
            current = model.linearize(beta)
            wrenches, jacobian = current.wrenches, current.jacobian
        else:
            wrenches = model.wrenches(beta)
    return Estimate(beta, info, max_iterations, False, step)


class MonteCarlo(NamedTuple):
    """Repeated recovery from independently noised copies of one noise-free trajectory."""

    truth: np.ndarray  # (P,)
    estimates: np.ndarray  # (N, P)
    information: np.ndarray  # (P, P) at the truth
    iterations: np.ndarray  # (N,)

    @property
    def errors(self) -> np.ndarray:
        return self.estimates - self.truth

    @property
    def covariance(self) -> np.ndarray:
        return np.cov(self.errors, rowvar=False, ddof=1)


def monte_carlo(model: WrenchModel, noise: SensorNoise, truth, samples: int,
                rng: np.random.Generator, *, refresh_jacobian: bool = False) -> MonteCarlo:
    """Simulate ``samples`` noisy experiments at ``truth`` and recover the parameters from each.

    Every recovery starts at the truth and shares the linearization there, so by default each
    one costs a rollout or two (see ``estimate_parameters`` on ``refresh_jacobian``).
    """
    truth = np.asarray(truth, dtype=np.float64)
    linearization = model.linearize(truth)
    info = information.fisher_information(linearization.jacobian, noise)
    estimates, iterations = [], []
    for _ in range(samples):
        measured = linearization.wrenches + noise.sample(rng, (linearization.wrenches.shape[0],))
        result = estimate_parameters(model, measured, noise, truth, linearization=linearization,
                                     refresh_jacobian=refresh_jacobian)
        if not result.converged:
            raise RuntimeError("a Monte Carlo recovery did not converge")
        estimates.append(result.parameters)
        iterations.append(result.iterations)
    return MonteCarlo(truth, np.asarray(estimates), info, np.asarray(iterations))
