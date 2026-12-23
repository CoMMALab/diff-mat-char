"""Thrust 4, step 8: topology optimization of the density field, and the alternation with the trajectory."""

import numpy as np
import pytest

from diff_mat_char.geometry_design import density, sdf, topology
from diff_mat_char.geometry_design import optimize_geometry as geometry

CONFIG = sdf.SDFConfig()
CONTROL = np.array(
    [[1.0, -0.5, 2.0, 0.05, -0.08, 0.20],
     [2.0, 1.5, 3.0, -0.10, 0.06, 0.35],
     [-1.0, 0.5, 1.0, 0.04, 0.02, -0.15]]
)


@pytest.fixture(scope="module")
def mesh():
    return density.background(CONFIG, 5.0)


def test_a_field_is_put_on_the_bars_volume_by_a_uniform_shift_that_leaves_the_mounts_alone(mesh):
    options = density.DensityOptions(beta=4.0)
    weights = density.filter_matrix(mesh, options.radius)
    rng = np.random.default_rng(0)
    design = np.where(mesh.designable, np.clip(density.bar_density(mesh) + 0.3 * rng.normal(size=len(mesh.tets)), 0, 1),
                      density.bar_density(mesh))
    shifted = topology.at_volume(mesh, design, options, weights, 1.0e-4)
    assert abs(density.volume_fraction(mesh, density.physical_density(mesh, shifted, options, weights)) - 1.0) < 1.0e-4
    assert np.array_equal(shifted[~mesh.designable], design[~mesh.designable])
    # Inside the box the change is one number for every variable.
    inside = mesh.designable & (shifted > 0.0) & (shifted < 1.0)
    assert np.ptp((shifted - design)[inside]) < 1e-9


def test_monotone_within_stages_reads_only_the_steps_that_were_taken():
    rows = [dict(stage=0, taken=None, merit=1.0), dict(stage=0, taken=False, merit=0.5),
            dict(stage=0, taken=True, merit=1.2), dict(stage=1, taken=None, merit=0.1),
            dict(stage=1, taken=True, merit=0.3)]
    assert topology.monotone_within_stages(rows)
    assert not topology.monotone_within_stages(rows + [dict(stage=1, taken=True, merit=0.2)])


@pytest.mark.cuda
def test_the_trajectory_problem_on_a_density_field_scores_what_the_field_optimizer_scores(mesh):
    """The two halves of the alternation must be climbing the same quantity: ``log det`` of the
    density model, the wrench use and the stretch of the full designable elements, on one field
    and one trajectory, through the forward tangents (trajectory half) and through the reverse
    pass (field half)."""
    limits = geometry.Options(dt=2.0e-3, duration=10 * 2.0e-3)
    options = density.DensityOptions(dt=limits.dt, beta=8.0)
    weights = density.filter_matrix(mesh, options.radius)
    design = topology.at_volume(mesh, density.bar_density(mesh), options, weights)
    field = topology.evaluate(mesh, design, CONTROL, options, weights, limits)
    best, first = topology.trajectory_for(mesh, design, CONTROL, options, weights, limits, evaluations=1,
                                          log=lambda *_: None)
    differences = (abs(first.log_det - field["log_det"]),
                   abs(first.usage[:6].max() * limits.wrench_target - field["usage"]),
                   abs(first.usage[8] - (field["stretch"] - 1.0) / (limits.stretch_target - 1.0)))
    print("differences (log det, wrench use, stretch use):", differences)
    # Measured on two runs: log det 1.6e-11 and 6.0e-11, wrench use 9e-13, stretch use 3e-12
    # (and 2e-11 in log det on the full 100-step trajectory). Held to ten times the 1e-9 that
    # rollouts repeat to.
    assert max(differences) < 1.0e-8
