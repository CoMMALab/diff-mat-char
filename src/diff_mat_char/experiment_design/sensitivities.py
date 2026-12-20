"""Sensitivity of the wrench trajectory to the material parameters ``beta = (mu, lam)``.

``S[k, a, j] = d wrench[k, a] / d beta[j]``: one 6 x 2 block per time step. This module computes
it by central finite differences of whole rollouts, which needs nothing from the solver beyond
forward steps. It is slow (four extra rollouts) and is the reference the implicit tangent is
checked against.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from diff_mat_char.experiment_design import observations
from diff_mat_char.experiment_design.specimen import Specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline

#: Relative parameter step of the central difference, in the middle of the plateau measured on
#: the beam. Above 1e-2 the truncation error shows (it falls as the step squared); below 1e-3
#: the solver's run-to-run noise of about 1e-9 in the wrench, divided by the step, takes over.
#: Between them the result moves by 2e-5 to 4e-5 in noise-weighted terms, and no entry by more
#: than 1e-4 of its own largest value. That is the accuracy of this reference.
RELATIVE_STEP = 3.0e-3


class Sensitivities(NamedTuple):
    wrenches: np.ndarray  # (K, 6) at the nominal parameters
    jacobian: np.ndarray  # (K, 6, 2): columns are d/d mu and d/d lam
    parameters: np.ndarray  # (2,) the nominal (mu, lam)


def material_parameters(specimen: Specimen) -> np.ndarray:
    material = specimen.problem.material
    return np.array([float(material.mu), float(material.lam)])


def finite_difference_sensitivities(specimen: Specimen, spline: PoseSpline, *,
                                    relative_step: float = RELATIVE_STEP, solver=None) -> Sensitivities:
    """Central differences of the simulated wrench trajectory in ``mu`` and ``lam``."""
    beta = material_parameters(specimen)
    nominal = observations.measure(specimen, spline, solver).wrenches
    columns = []
    for j in range(2):
        step = relative_step * beta[j]
        sides = []
        for sign in (+1.0, -1.0):
            shifted = beta.copy()
            shifted[j] += sign * step
            sides.append(observations.measure(specimen.with_material(*shifted), spline, solver).wrenches)
        columns.append((sides[0] - sides[1]) / (2.0 * step))
    return Sensitivities(nominal, np.stack(columns, axis=-1), beta)
