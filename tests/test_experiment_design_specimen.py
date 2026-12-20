"""Step 1 of the experiment-design work: the beam specimen and a first run through newton_mk."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import rollout, specimen
from diff_vbd.setup.problem_builder import initial_state
from diff_vbd.solver.materials import stable_neo_hookean_energy_density
from diff_vbd.solver.reactions import reaction_forces

LENGTH, AREA = 80.0, 400.0


def _has_newton_mk() -> bool:
    try:
        from diff_vbd.solver.newton_mk import library

        return jax.default_backend() == "gpu" and library.jaxlib_cuda()[1] is not None
    except Exception:
        return False


needs_cuda = pytest.mark.skipif(not _has_newton_mk(), reason="needs a CUDA device and newton_mk")


def uniaxial_force(material, stretch: float, area: float) -> float:
    """Axial force of a bar in uniaxial stress: the lateral stretch is solved for zero lateral stress."""
    def psi(lateral, axial):
        return stable_neo_hookean_energy_density(material, jnp.diag(jnp.stack([lateral, lateral, axial])))

    lateral, axial = jnp.asarray(1.0), jnp.asarray(stretch)
    for _ in range(50):
        lateral = lateral - jax.grad(psi)(lateral, axial) / jax.grad(jax.grad(psi))(lateral, axial)
    assert abs(float(jax.grad(psi)(lateral, axial))) < 1.0e-12
    return float(area * jax.grad(psi, argnums=1)(lateral, axial))


@pytest.mark.parametrize("size", [5.0, 2.5, 1.6])
def test_selectors_pick_exactly_the_end_faces(size):
    beam = specimen.load_beam(size)
    rest = beam.rest_positions
    np.testing.assert_array_equal(beam.base_vertices, np.flatnonzero(np.abs(rest[:, 2]) < 1.0e-9))
    np.testing.assert_array_equal(beam.moving_vertices, np.flatnonzero(np.abs(rest[:, 2] - LENGTH) < 1.0e-9))
    np.testing.assert_allclose(beam.moving_center, [0.0, 0.0, LENGTH], atol=1.0e-9)
    # Both faces are held on every component, and nothing else is.
    held = np.asarray(beam.problem.boundary_conditions.dirichlet_component_mask)
    expected = np.zeros(len(rest), dtype=bool)
    expected[beam.base_vertices] = expected[beam.moving_vertices] = True
    np.testing.assert_array_equal(held, np.repeat(expected[:, None], 3, axis=1))


@needs_cuda
@pytest.mark.cuda
def test_slow_axial_pull_matches_the_uniaxial_prediction():
    """A 5 mm pull over 5 s, then a hold: the axial force is within 5% of uniaxial stress.

    The bonded ends make the true answer stiffer than uniaxial stress (about 3.7% here, by
    extrapolating the mesh sequence), so this is a check of the setup, not of convergence.
    """
    beam = specimen.load_beam(1.6, gravity=(0.0, 0.0, 0.0))
    rest = beam.rest_positions
    steps, hold, pull = 500, 50, 5.0
    ramp = np.concatenate([0.5 * (1.0 - np.cos(np.pi * np.arange(1, steps + 1) / steps)), np.ones(hold)])
    moving = rest[beam.moving_vertices][None] + pull * ramp[:, None, None] * np.array([0.0, 0.0, 1.0])

    run = rollout.roll_out(beam, moving)  # raises if any step fails to converge

    state = initial_state(beam.problem, position=run.positions[-1], velocity=run.velocities[-1])
    reaction = np.asarray(reaction_forces(beam.problem, state))
    force = reaction[beam.moving_vertices].sum(axis=0)
    np.testing.assert_allclose(run.positions[-1][beam.moving_vertices], moving[-1], atol=1.0e-12)
    assert np.abs(run.velocities[-1]).max() < 1.0e-6  # at rest after the hold
    # The two ends balance, and the pull is axial.
    np.testing.assert_allclose(reaction[beam.base_vertices].sum(axis=0), -force, atol=1.0e-8)
    assert np.abs(force[:2]).max() < 1.0e-2 * force[2]

    predicted = uniaxial_force(beam.problem.material, 1.0 + pull / LENGTH, AREA)
    assert abs(force[2] / predicted - 1.0) < 0.05
