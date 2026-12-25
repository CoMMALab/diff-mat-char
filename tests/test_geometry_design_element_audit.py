"""The element audit of Thrust 6: its energy is the solver's, and its findings are pinned."""

import jax.numpy as jnp
import numpy as np

from diff_mat_char.geometry_design import element_audit as audit


def test_the_energy_density_is_the_solvers():
    from diff_vbd.model import MaterialParams
    from diff_vbd.solver.materials import stable_neo_hookean_energy_density

    mu, lam = audit.lame()
    material = MaterialParams(mu=jnp.asarray(mu), lam=jnp.asarray(lam), density=jnp.asarray(1.0))
    rng = np.random.default_rng(0)
    for f in np.eye(3) + 0.6 * rng.normal(size=(8, 3, 3)):  # includes inverted states
        ours = float(audit.energy_density(jnp.asarray(f), mu, lam))
        theirs = float(stable_neo_hookean_energy_density(material, jnp.asarray(f)))
        assert abs(ours - theirs) <= 1e-10 * max(1.0, abs(theirs))


def test_both_rules_agree_on_a_homogeneous_state_and_differ_on_a_folded_element():
    rest, tets = audit.box(1, 1, 1, (1.0, 1.0, 1.0))
    body = audit.Body(rest, tets, np.arange(3))
    stretched = rest * np.array([0.6, 1.0, 1.4])
    assert abs(body.energy(stretched, 4) - body.energy(stretched, 32)) < 1e-12
    folded = stretched.copy()
    folded[8:] += 0.25 * np.random.default_rng(1).normal(size=folded[8:].shape)  # mid-edge nodes only
    assert abs(body.energy(folded, 4) - body.energy(folded, 32)) > 1e-4


def test_a_compressed_free_surface_loses_stability_and_sooner_on_a_finer_mesh():
    # Measured 2026-12-25: 0.4694 with two elements through the height, 0.5136 with four
    # (0.526 with six, 0.530 with eight; the surface instability of the continuum is near 0.54).
    coarse = audit.free_surface_threshold(2)
    fine = audit.free_surface_threshold(4)
    assert abs(coarse - 0.4694) < 2e-3
    assert abs(fine - 0.5136) < 2e-3
    assert fine > coarse


def test_a_cube_held_on_its_whole_boundary_has_no_second_equilibrium():
    for points in (4, 32):
        found = audit.held_cube(0.3, points, starts=4)
        assert found["away"] == 0 and found["inverted"] == 0
        assert abs(found["lowest_over_homogeneous"] - 1.0) < 1e-8
