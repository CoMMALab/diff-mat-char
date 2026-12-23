"""Gradient of the information objective with respect to the specimen's undeformed shape.

The objective is ``log det`` of the Fisher information of the wrench trajectory about the material
parameters. It is built from sensitivities, ``d wrench / d (mu, lam)``, so its derivative with
respect to the shape is a second derivative of the simulation. It is computed forward over the
two material parameters and reverse over everything else:

1. **Forward.** One rollout, carrying the two material tangents through every step, as in
   ``experiment_design.sensitivities``. That gives the sensitivities, the information matrix and
   ``log det``. Every step's state and tangents are kept.
2. **Seed.** ``d log det / d S_k = 2 Sigma^-1 S_k I^-1``, pulled back through the (linear) change
   of frame to cotangents of each step's reaction tangents on the driven face.
3. **Reverse.** Backwards over the steps, ``diff_vbd``'s ``StepLinearization.pull`` turns the
   cotangents of a step's state and tangents into those of the step before, and adds that step's
   direct dependence on the rest positions. The rollout starts from the rest state, so what is
   left on the first step's starting position is a gradient on the rest positions too.

The result is ``d log det / d nodal rest coordinates``; ``MeshMotion.vjp`` takes it to the neural
field's weights. Nothing here knows how the mesh was made.

The same reverse pass carries two optional costs, subtracted from ``log det``, so that the
mechanical limits can sit in the objective: ``wrench_cost``, a JAX scalar of the wrench
trajectory (the rig's force and torque limits), and ``state_cost``, a scalar of the deformed
positions and the rest positions (the stretch limit) that returns its own gradients.
"""

from __future__ import annotations

import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.newton_mk import tangent

from diff_mat_char.experiment_design import information, observations, rollout, sensitivities
from diff_mat_char.experiment_design.observations import MINI40_SI_40_2, SensorNoise
from diff_mat_char.experiment_design.specimen import Specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline


class ShapeGradient(NamedTuple):
    log_det: float
    information: np.ndarray  # (2, 2)
    wrenches: np.ndarray  # (K, 6)
    jacobian: np.ndarray  # (K, 6, 2) d wrench / d (mu, lam)
    #: d objective / d rest positions of the element corners, (V, 3) (all nodes of a linear mesh).
    #: Zero derivative directions (held faces) included as computed.
    rest_gradient: np.ndarray
    forward_seconds: float
    reverse_seconds: float
    #: ``log det - wrench cost - state cost``: what ``rest_gradient`` is the gradient of.
    objective: float = float("nan")
    wrench_cost: float = 0.0
    state_cost: float = 0.0
    #: Deformed positions at the end of every step, ``(K, V, 3)``.
    positions: np.ndarray | None = None
    #: A specimen with per-tet factors only: d objective / d factor of every tet, ``(T,)``.
    #: A factor scales its tet's stiffness and mass, and with them the direction of the
    #: tangents with respect to the nominal moduli.
    factor_gradient: np.ndarray | None = None


def _linearize(solver, problem, state, result):
    return tangent.linearize_step(solver, problem, state, result,
                                  resolved_ratio=sensitivities.TANGENT_TRUST_RATIO,
                                  resolved_absolute=rollout.STOP_ABSOLUTE)


def log_det_shape_gradient(specimen: Specimen, spline: PoseSpline, *, noise: SensorNoise = MINI40_SI_40_2,
                           solver=None, wrench_cost=None, state_cost=None) -> ShapeGradient:
    """``log det`` of the information about ``(mu, lam)`` and its gradient in the nodal rest coordinates.

    ``wrench_cost(wrenches (K, 6)) -> scalar`` (JAX) and ``state_cost(positions (K, V, 3), rest
    (V, 3)) -> (value, d value / d positions, d value / d rest)`` (NumPy) are subtracted from
    ``log det``; ``rest_gradient`` is then the gradient of ``objective``.
    """
    material = specimen.problem.material
    with_factors = specimen.factors is not None
    # The tangent with respect to a nominal modulus: under per-tet factors, each tet's own factor.
    one = jnp.asarray(specimen.factors, material.mu.dtype) if with_factors else jnp.ones_like(material.mu)
    seeds = ({"d_mu": one}, {"d_lam": one})
    count = len(seeds)

    # ---- forward: states, tangents and reaction tangents of every step
    started = time.perf_counter()
    steps = []  # per step: (state before, result, [TangentDirection per parameter])
    carried = [None] * count
    d_reactions = [[] for _ in range(count)]

    def observer(solver_, problem, state, result):
        lin = _linearize(solver_, problem, state, result)
        directions = []
        for j, seed in enumerate(seeds):
            previous = {} if carried[j] is None else {
                "d_previous_position": carried[j][0], "d_previous_velocity": carried[j][1]}
            pushed = lin.tangent(**seed, **previous)
            directions.append(tangent.TangentDirection(position=pushed.position, **seed, **previous))
            carried[j] = (pushed.position, pushed.velocity)
            d_reactions[j].append(np.asarray(pushed.reaction))
        steps.append((solver_, problem, state, result, directions))

    measurement = observations.measure(specimen, spline, solver, observer=observer)
    positions = measurement.run.positions[1:]
    jacobian = np.stack(
        [observations.to_sensor_frame(specimen, np.stack(d), positions, measurement.poses) for d in d_reactions],
        axis=-1)
    info = information.fisher_information(jacobian, noise)
    log_det = information.log_det(info)
    forward_seconds = time.perf_counter() - started

    # ---- seed: d log det / d S_k = 2 Sigma^-1 S_k I^-1, pulled back to the reactions
    started = time.perf_counter()
    weight = 1.0 / np.asarray(noise.sigma) ** 2
    jacobian_bar = 2.0 * weight[None, :, None] * jacobian @ np.linalg.inv(info)  # (K, 6, 2)
    reaction_bars = [observations.to_sensor_frame_transpose(specimen, jacobian_bar[:, :, j], positions,
                                                            measurement.poses) for j in range(count)]

    # ---- the optional costs: cotangents of the wrenches (so of the reactions) and of the states
    zero = np.zeros(specimen.rest_positions.shape)
    rest_gradient = zero.copy()
    wrench_value, own_reaction_bars = 0.0, None
    if wrench_cost is not None:
        value, wrench_bar = jax.value_and_grad(wrench_cost)(jnp.asarray(measurement.wrenches))
        wrench_value = float(value)
        own_reaction_bars = -observations.to_sensor_frame_transpose(
            specimen, np.asarray(wrench_bar), positions, measurement.poses)
    state_value, state_bars = 0.0, None
    if state_cost is not None:
        state_value, d_positions, d_rest = state_cost(positions, specimen.rest_positions)
        state_value, state_bars = float(state_value), -np.asarray(d_positions)
        rest_gradient -= np.asarray(d_rest)

    # ---- reverse over the steps
    position_bar, velocity_bar = zero, zero
    tangent_bars = [(zero, zero) for _ in range(count)]
    factor_gradient = mass_bar = None
    if with_factors:
        nominal_mu, nominal_lam = specimen.material_parameters
        factor_gradient = np.zeros(np.asarray(specimen.factors).shape)
        mass_bar = np.zeros(specimen.rest_positions.shape[0])
    for k in range(len(steps) - 1, -1, -1):
        solver_, problem, state, result, directions = steps[k]
        if state_bars is not None:
            position_bar = position_bar + state_bars[k]
        pulled = _linearize(solver_, problem, state, result).pull(
            directions, position_bar=position_bar, velocity_bar=velocity_bar,
            reaction_bar=None if own_reaction_bars is None else own_reaction_bars[k],
            direction_bars=[tangent.TangentCotangent(position=tangent_bars[j][0], velocity=tangent_bars[j][1],
                                                     reaction=reaction_bars[j][k]) for j in range(count)],
            material=with_factors)
        if with_factors:
            # mu = nominal mu * factor and lam likewise; the tangents' own directions are the
            # factors (d_mu of the first, d_lam of the second); the masses are gathered and
            # taken to the factors once, below, since they are linear in them.
            factor_gradient += nominal_mu * np.asarray(pulled.mu) + nominal_lam * np.asarray(pulled.lam)
            factor_gradient += np.asarray(pulled.direction_materials[0][0]) + np.asarray(pulled.direction_materials[1][1])
            mass_bar += np.asarray(pulled.mass)
        rest_gradient += np.asarray(pulled.rest_positions)
        position_bar, velocity_bar = pulled.previous_position, pulled.previous_velocity
        tangent_bars = list(pulled.directions)
    # The rollout starts at rest: its initial position IS the rest positions (velocity and
    # tangents start at zero and depend on nothing).
    rest_gradient += np.asarray(position_bar)
    rest_gradient = fold_onto_corners(specimen, rest_gradient)
    if with_factors:
        from diff_vbd.setup.topology import build_lumped_masses

        problem = specimen.problem
        masses = lambda weights: build_lumped_masses(problem.mesh.rest_positions, problem.mesh.tets, weights)  # noqa: E731
        through_mass = jax.vjp(masses, jnp.asarray(specimen.factors, problem.mesh.rest_positions.dtype))[1](
            jnp.asarray(mass_bar))[0]
        factor_gradient = factor_gradient + float(problem.material.density) * np.asarray(through_mass)
    return ShapeGradient(log_det, info, measurement.wrenches, jacobian, rest_gradient,
                         forward_seconds, time.perf_counter() - started,
                         objective=log_det - wrench_value - state_value, wrench_cost=wrench_value,
                         state_cost=state_value, positions=positions, factor_gradient=factor_gradient)


def fold_onto_corners(specimen: Specimen, nodal: np.ndarray) -> np.ndarray:
    """A gradient with respect to every node's rest position as one with respect to the element
    corners, ``(corner_count, 3)``. On linear tets nothing changes. On quadratic tets a mid-edge
    node's rest position is the midpoint of its two corners, so its share goes to them, half
    each. (The elastic energy and the masses do not see mid-edge rest positions at all; what a
    mid-edge node carries here is where it starts the rollout.)"""
    if not specimen.quadratic:
        return nodal
    corners = specimen.corner_count
    out = np.array(nodal[:corners], dtype=np.float64)
    for column in (0, 1):
        np.add.at(out, specimen.edge_corners[:, column], 0.5 * nodal[corners:])
    return out


def spread_from_corners(specimen: Specimen, corner_direction: np.ndarray) -> np.ndarray:
    """The transpose: a change of the corners' rest positions as a change of every node's."""
    if not specimen.quadratic:
        return np.asarray(corner_direction)
    corner_direction = np.asarray(corner_direction, dtype=np.float64)
    edges = specimen.edge_corners
    return np.concatenate([corner_direction, 0.5 * (corner_direction[edges[:, 0]] + corner_direction[edges[:, 1]])])


def log_det_field_gradient(motion, params, specimen: Specimen, spline: PoseSpline, *,
                           noise: SensorNoise = MINI40_SI_40_2, solver=None, wrench_cost=None, state_cost=None):
    """``(ShapeGradient, gradient with respect to the field's weights)`` at ``params``.

    ``motion`` is the ``MeshMotion`` of ``specimen``'s mesh; the specimen is rebuilt on the nodes
    that ``params`` puts them at, differentiated in those nodes, and the result pulled back
    through the mesh motion to the weights.
    """
    moved = specimen.with_rest_positions(motion.positions(params))
    gradient = log_det_shape_gradient(moved, spline, noise=noise, solver=solver, wrench_cost=wrench_cost,
                                      state_cost=state_cost)
    return gradient, motion.vjp(params, gradient.rest_gradient)
