"""Sensitivity of the wrench trajectory to the material parameters ``beta = (mu, lam)``.

``S[k, a, j] = d wrench[k, a] / d beta[j]``: one 6 x 2 block per time step. Two ways to it:

* ``tangent_sensitivities``: one rollout, with the solver's forward derivative of each step
  (``diff_vbd.solver.newton_mk.tangent``) carried along it. Two linear solves per step. This is
  the one to use.
* ``finite_difference_sensitivities``: central differences of whole rollouts, which needs
  nothing from the solver beyond forward steps. Four extra rollouts, and limited to about 1e-4
  by the solver's run-to-run noise. It is the independent reference the tangent is checked against.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.newton_mk import tangent

from diff_mat_char.experiment_design import observations, rollout
from diff_mat_char.experiment_design.specimen import Specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline

#: Relative parameter step of the central difference, in the middle of the plateau measured on
#: the beam. Above 1e-2 the truncation error shows (it falls as the step squared); below 1e-3
#: the solver's run-to-run noise of about 1e-9 in the wrench, divided by the step, takes over.
#: Between them the result moves by 2e-5 to 4e-5 in noise-weighted terms, and no entry by more
#: than 1e-4 of its own largest value. That is the accuracy of this reference.
RELATIVE_STEP = 3.0e-3


#: How far above its reference residual a step may end and still be linearized. diff-vbd's own
#: default is 1e-6. A few steps in a hundred leave the Newton loop through the solver's stall exit
#: (the line search cannot resolve energy differences that small) and end between 1e-6 and 1e-5
#: of the reference; refusing them would refuse most rollouts. At 1e-4 the implicit rule's error
#: is 1e-6 to 1e-5 (measured in diff-vbd for the adjoint), below what the sensitivities are used
#: at, and the whole-trajectory checks against finite differences and Euler's identity hold.
TANGENT_TRUST_RATIO = 1.0e-4


class Sensitivities(NamedTuple):
    wrenches: np.ndarray  # (K, 6) at the nominal parameters
    jacobian: np.ndarray  # (K, 6, 2): columns are d/d mu and d/d lam
    parameters: np.ndarray  # (2,) the nominal (mu, lam)


def material_parameters(specimen: Specimen) -> np.ndarray:
    return np.array(specimen.material_parameters)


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


def tangent_sensitivities(specimen: Specimen, spline: PoseSpline, *, solver=None) -> Sensitivities:
    """The same sensitivities from the solver's forward derivative, propagated through the rollout.

    At every step the converged state is linearized once and pushed along ``d mu`` and ``d lam``,
    each starting from that parameter's position and velocity sensitivities of the step before.
    The fixture's motion does not depend on the material, so its tangent is zero, and the sensor
    reading is linear in the constraint reactions: their derivative maps to the reading's by the
    same change of frame.
    """
    material = specimen.problem.material
    # The derivative with respect to a nominal modulus: one for a uniform material; under
    # per-tet factors every tet's modulus is the nominal one times its factor.
    one = jnp.ones_like(material.mu) if specimen.factors is None else jnp.asarray(specimen.factors, material.mu.dtype)
    seeds = ({"d_mu": one}, {"d_lam": one})
    carried = [None, None]  # per parameter: (d position, d velocity) of the previous step
    d_reactions = ([], [])

    def observer(solver_, problem, state, result):
        lin = tangent.linearize_step(solver_, problem, state, result, resolved_ratio=TANGENT_TRUST_RATIO,
                                     resolved_absolute=rollout.STOP_ABSOLUTE)
        for j, seed in enumerate(seeds):
            previous = {} if carried[j] is None else {
                "d_previous_position": carried[j][0], "d_previous_velocity": carried[j][1]}
            pushed = lin.tangent(**seed, **previous)
            carried[j] = (pushed.position, pushed.velocity)
            d_reactions[j].append(np.asarray(pushed.reaction))

    measurement = observations.measure(specimen, spline, solver, observer=observer)
    positions = measurement.run.positions[1:]
    columns = [
        observations.to_sensor_frame(specimen, np.stack(d_reaction), positions, measurement.poses)
        for d_reaction in d_reactions
    ]
    return Sensitivities(measurement.wrenches, np.stack(columns, axis=-1), material_parameters(specimen))
