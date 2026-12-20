"""Time-stepping a specimen through ``newton_mk`` with the driven face prescribed per step."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from diff_vbd.setup.problem_builder import initial_state
from diff_vbd.solver.newton_mk import NewtonMkOptions, NewtonMkSolver

from diff_mat_char.experiment_design.specimen import Specimen


class Rollout(NamedTuple):
    """States of a prescribed-motion run. ``positions[0]`` is the start state."""

    positions: np.ndarray  # (K + 1, V, 3)
    velocities: np.ndarray  # (K + 1, V, 3)
    #: Newton passes and final free residual of each step, for diagnostics.
    passes: np.ndarray  # (K,)
    residuals: np.ndarray  # (K,)


#: Absolute stop tolerance on the free residual (RMS nodal force, N). ``newton_mk``'s own stop
#: test is relative to the residual at the step's start position. A boundary-driven step that
#: starts at equilibrium has a start residual of round-off, so that threshold cannot be met and
#: every step runs to the rounding floor (or, on fine meshes, out of passes). Measured on the
#: 1.6 mm beam: at 1e-10 the reaction force agrees with the rounding-floor solve to 1e-13
#: relative, in 3.4 Newton passes a step instead of 5.2.
STOP_ABSOLUTE = 1.0e-10
#: Relative stop tolerance, tighter than the solver's default of 1e-6. In a fast motion the
#: start residual is large, the relative test is the one that fires, and at 1e-6 two runs of
#: the same rollout differ by 1e-8 in the wrench. At 1e-9 they differ by 1e-9, which is the
#: floor: the residual itself does not go below about 1e-10 on these problems. That floor is
#: what limits how small a finite-difference parameter step can be (``sensitivities``).
STOP_RATIO = 1.0e-9


#: The largest free residual (RMS nodal force, N) a step may end with. The two stop tolerances
#: above are targets the solver does not always reach: its line search compares energy values,
#: which cannot resolve the last digits, and a few steps in a hundred leave the Newton loop
#: through the stall exit with a residual between 1e-10 and 1e-8 (measured over repeated
#: rollouts; switching the stall exit off does not get lower, it only spends the pass budget).
#: The solver reports those steps as converged. ``roll_out`` holds them to this bound instead of
#: taking that on trust. For scale: nodal forces are of order 1 N and the sensor resolves 1e-2 N.
RESIDUAL_FLOOR = 1.0e-7


def default_solver() -> NewtonMkSolver:
    return NewtonMkSolver(NewtonMkOptions(stop_absolute=STOP_ABSOLUTE, stop_ratio=STOP_RATIO))


def roll_out(specimen: Specimen, moving_positions, solver: NewtonMkSolver | None = None, *,
             observer=None) -> Rollout:
    """Step the specimen from rest while the driven face follows ``moving_positions``.

    ``moving_positions`` is ``(K, M, 3)``: the position of every driven vertex (rows ordered
    like ``specimen.moving_vertices``) at the end of each of the ``K`` steps. The boundary
    velocity of a step is the discrete one, ``(b_k - b_{k-1}) / h``, which is what the
    solver's own velocity update produces for the free vertices.

    ``observer(solver, problem, state_before, result)`` is called after every step, with the
    solver's ``StepResult``; it is how the tangent propagation rides along a rollout.
    """
    solver = default_solver() if solver is None else solver
    problem = specimen.problem
    dt = float(problem.solver.dt)
    rest = np.asarray(problem.mesh.rest_positions)
    moving = specimen.moving_vertices
    moving_positions = np.asarray(moving_positions, dtype=np.float64)
    if moving_positions.ndim != 3 or moving_positions.shape[1:] != (moving.size, 3):
        raise ValueError(
            f"moving_positions must have shape (K, {moving.size}, 3), got {moving_positions.shape}")

    state = initial_state(problem)
    carry = solver.init_carry(problem, state)
    positions, velocities = [np.asarray(state.position)], [np.asarray(state.velocity)]
    passes, residuals = [], []
    target = rest.copy()  # rest everywhere; only Dirichlet rows are read
    previous = rest[moving]
    for step_positions in moving_positions:
        target[moving] = step_positions
        velocity = np.zeros_like(rest)
        velocity[moving] = (step_positions - previous) / dt
        previous = step_positions
        result = solver.step(problem, state, carry, prescribed_position=jnp.asarray(target),
                             prescribed_velocity=jnp.asarray(velocity))
        report = result.carry.report
        if not report.residual <= RESIDUAL_FLOOR:
            raise RuntimeError(
                f"roll_out: the step ending at t = {float(result.state.time):g} s left a free residual of "
                f"{report.residual:.3e} N, above RESIDUAL_FLOOR ({RESIDUAL_FLOOR:g}); "
                f"{'it left through the stall exit' if report.stalled else 'the solver accepted it'}")
        if observer is not None:
            observer(solver, problem, state, result)
        state, carry = result.state, result.carry
        positions.append(np.asarray(state.position))
        velocities.append(np.asarray(state.velocity))
        passes.append(carry.report.passes)
        residuals.append(carry.report.residual)
    return Rollout(np.stack(positions), np.stack(velocities), np.asarray(passes), np.asarray(residuals))
