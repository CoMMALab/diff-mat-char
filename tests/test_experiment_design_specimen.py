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


# ---- quadratic (10-node) tets: Thrust 3 ----------------------------------------------------

def test_a_linear_specimen_is_what_it_was():
    beam = specimen.load_beam(5.0)
    assert not beam.quadratic and beam.edge_corners is None
    assert beam.corner_count == beam.rest_positions.shape[0]
    np.testing.assert_array_equal(beam.corner_tets, np.asarray(beam.problem.mesh.tets))


def test_a_quadratic_specimen_adds_a_node_on_every_edge_and_holds_the_faces_whole():
    linear = specimen.load_beam(5.0)
    beam = specimen.load_beam(5.0, quadratic=True)
    rest, tets = beam.rest_positions, np.asarray(beam.problem.mesh.tets)
    assert beam.quadratic and tets.shape[1] == 10
    assert beam.corner_count == linear.rest_positions.shape[0]
    np.testing.assert_array_equal(rest[: beam.corner_count], linear.rest_positions)
    np.testing.assert_array_equal(beam.corner_tets, np.asarray(linear.problem.mesh.tets))
    # One mid-edge node per edge of the linear mesh, at the midpoint of its two corners.
    edges = {tuple(sorted(pair)) for tet in np.asarray(linear.problem.mesh.tets)
             for pair in ((tet[a], tet[b]) for a in range(4) for b in range(a + 1, 4))}
    assert len(beam.edge_corners) == len(edges) == rest.shape[0] - beam.corner_count
    assert {tuple(sorted(pair)) for pair in beam.edge_corners.tolist()} == edges
    midpoints = 0.5 * (rest[beam.edge_corners[:, 0]] + rest[beam.edge_corners[:, 1]])
    np.testing.assert_allclose(rest[beam.corner_count:], midpoints, atol=1e-13)
    # The held regions are the whole faces: every node on z = 0 and on z = 80, mid-edge ones included.
    np.testing.assert_array_equal(beam.base_vertices, np.flatnonzero(np.abs(rest[:, 2]) < 1e-9))
    np.testing.assert_array_equal(beam.moving_vertices, np.flatnonzero(np.abs(rest[:, 2] - 80.0) < 1e-9))
    assert len(beam.base_vertices) > len(linear.base_vertices)
    np.testing.assert_allclose(beam.moving_center, linear.moving_center, atol=1e-12)
    # The same body: same mass, to round-off.
    np.testing.assert_allclose(float(beam.problem.topology.mass.sum()), float(linear.problem.topology.mass.sum()),
                               rtol=1e-12)
    assert float(beam.problem.topology.mass.min()) > 0.0


def test_a_quadratic_specimen_is_rebuilt_from_its_corners():
    beam = specimen.load_beam(5.0, quadratic=True)
    corners = beam.rest_positions[: beam.corner_count].copy()
    free = np.setdiff1d(np.arange(beam.corner_count), np.concatenate([beam.base_vertices, beam.moving_vertices]))
    corners[free] += 0.05 * np.random.default_rng(0).normal(size=(len(free), 3))
    moved = beam.with_rest_positions(corners)
    assert moved.quadratic and moved.rest_positions.shape == beam.rest_positions.shape
    np.testing.assert_array_equal(moved.rest_positions[: beam.corner_count], corners)
    np.testing.assert_array_equal(moved.edge_corners, beam.edge_corners)
    midpoints = 0.5 * (corners[beam.edge_corners[:, 0]] + corners[beam.edge_corners[:, 1]])
    np.testing.assert_allclose(moved.rest_positions[beam.corner_count:], midpoints, atol=1e-13)
    np.testing.assert_array_equal(moved.base_vertices, beam.base_vertices)
    np.testing.assert_array_equal(moved.moving_vertices, beam.moving_vertices)
    np.testing.assert_array_equal(np.asarray(moved.problem.mesh.tets), np.asarray(beam.problem.mesh.tets))
    # All nodes may be given too; the mid-edge ones are then ignored and rebuilt.
    again = beam.with_rest_positions(np.concatenate([corners, np.zeros((len(beam.edge_corners), 3))]))
    np.testing.assert_array_equal(again.rest_positions, moved.rest_positions)
    with pytest.raises(ValueError, match="corner nodes"):
        beam.with_rest_positions(corners[:-1])
