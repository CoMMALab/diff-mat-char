"""Step 2: the Schumacher strip on tets against the legacy hex force-displacement curves."""

import numpy as np
import pytest

from diff_mat_char.experiment_design import legacy_comparison as lc


def test_strip_regions_are_the_bonded_ends():
    strip = lc.load_strip(2.0)
    x = strip.rest_positions[:, 0]
    np.testing.assert_array_equal(strip.base_vertices, np.flatnonzero(x <= -30.0 + 1e-9))
    np.testing.assert_array_equal(strip.moving_vertices, np.flatnonzero(x >= 30.0 - 1e-9))
    # The mesh has faces on both bond lines, so the gauge section is exactly 60 mm.
    assert np.isclose(x[strip.base_vertices].max(), -30.0) and np.isclose(x[strip.moving_vertices].min(), 30.0)


@pytest.mark.cuda
def test_coarse_strip_tracks_the_legacy_curve_once_the_energy_difference_is_removed():
    """On the 2 mm mesh the force is within 2% of the legacy Q2 curve at every sample, after
    dividing out the stable-NH / legacy-NH ratio at the gauge stretch (measured: 1.1% at most)."""
    baseline = np.load(lc.BASELINES / "legacy_forward.npz")
    d_bar, reference = baseline["d_bar"], baseline["f_sim_nh_q2_16x4x1"]
    strip = lc.load_strip(2.0)
    force = lc.displacement_sweep(strip, d_bar)
    ratio = lc.constitutive_ratio(d_bar, strip.problem.material)
    assert np.all(np.diff(force) > 0.0)
    assert np.abs(force / ratio / reference - 1.0).max() < 0.02
