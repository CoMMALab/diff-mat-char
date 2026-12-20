"""Fisher information of a wrench trajectory about the material parameters.

With independent Gaussian sensor noise of covariance ``Sigma`` at every time step, and
``S_k = d wrench_k / d beta``, the information the whole trajectory carries about ``beta`` is

    I = sum_k S_k^T Sigma^-1 S_k

Its inverse is the Cramer-Rao bound: no unbiased estimate of ``beta`` from that trajectory has
a smaller covariance. The D-optimal criterion is ``log det I``, the (negative, up to a constant)
log-volume of that bound's confidence ellipsoid.
"""

from __future__ import annotations

import numpy as np

from diff_mat_char.experiment_design.observations import SensorNoise


def fisher_information(jacobian, noise: SensorNoise) -> np.ndarray:
    """``(P, P)`` information matrix from sensitivities ``(K, 6, P)``."""
    jacobian = np.asarray(jacobian, dtype=np.float64)
    if jacobian.ndim != 3 or jacobian.shape[1] != 6:
        raise ValueError(f"jacobian must have shape (K, 6, P), got {jacobian.shape}")
    whitened = jacobian / np.asarray(noise.sigma)[None, :, None]
    information = np.einsum("kaj,kal->jl", whitened, whitened)
    return 0.5 * (information + information.T)  # symmetric to the last bit


def log_det(information) -> float:
    """The D-optimal criterion. ``-inf`` when the information matrix is singular."""
    sign, value = np.linalg.slogdet(np.asarray(information))
    return float(value) if sign > 0 else float("-inf")


def cramer_rao_bound(information) -> np.ndarray:
    """Covariance lower bound of an unbiased estimate: the inverse information matrix."""
    return np.linalg.inv(np.asarray(information))


def standard_errors(information) -> np.ndarray:
    """Smallest achievable standard deviation of each parameter."""
    return np.sqrt(np.diag(cramer_rao_bound(information)))
