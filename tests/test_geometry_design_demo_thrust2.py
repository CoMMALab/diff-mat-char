"""Thrust 2, step 9: the demonstration script (the parts that need no simulation)."""

import json

import numpy as np
import pytest

from diff_mat_char.geometry_design import codesign, sdf
from diff_mat_char.geometry_design import demo_thrust2 as demo

TRUTH = np.array([0.4517, 4.0655])


def _results(samples=400, joint_shift=0.0, violation=None, inflate=1.0, seed=0):
    """What ``demo.run`` returns, made up: each design's fits drawn from its own predicted
    covariance (times ``inflate`` for the joint design), log det rising down the list."""
    rng = np.random.default_rng(seed)
    base = np.array([[4.0e8, 5.0e6], [5.0e6, 7.0e4]])
    scale = {demo.MANUAL: 0.01, demo.THRUST_1: 1.0, demo.BAR_BEST: 2.3, demo.SHAPE: 1.8,
             demo.JOINT: 2.7 * np.exp(joint_shift / 2.0)}
    designs = {}
    for name in (demo.MANUAL, demo.THRUST_1, demo.BAR_BEST, demo.SHAPE, demo.JOINT):
        info = base * scale[name]
        bound = np.linalg.inv(info)
        spread = bound * (inflate if name == demo.JOINT else 1.0)
        estimates = rng.multivariate_normal(TRUTH, spread, size=samples)
        designs[name] = {
            "log_det": float(np.linalg.slogdet(info)[1]), "information": info.tolist(),
            "predicted_standard_error": np.sqrt(np.diag(bound)).tolist(),
            "monte_carlo_standard_error": estimates.std(axis=0, ddof=1).tolist(),
            "limit_usage": {"Fx": 0.9, "Fy": 0.8, "Fz": 0.5, "Tx": 0.4, "Ty": 0.3, "Tz": 0.1, "speed": 0.3,
                            "acceleration": 0.6},
            "stretch": 1.4, "volume": 1.08 if name in (demo.SHAPE, demo.JOINT) else 1.0,
            "violations": [violation] if violation and name == demo.JOINT else [],
            "section_z": np.linspace(0.5, 79.5, 81).tolist(),
            "section_area": (400.0 * (1.0 + (0.2 if name in (demo.SHAPE, demo.JOINT) else 0.0)
                                      * np.exp(-((np.linspace(0.5, 79.5, 81) - 60.0) / 8.0) ** 2))).tolist(),
            "estimates": estimates.tolist(),
        }
    return {"truth": {"mu": TRUTH[0], "lam": TRUTH[1]}, "samples": samples, "seed": seed, "edge_length": 2.5,
            "duration_s": 2.0, "steps": 100, "noise_sigma": [0.01] * 6, "max_stretch": 1.5,
            "variance_sampling_error": float(np.sqrt(2.0 / (samples - 1))), "designs": designs}


def test_the_five_designs_load_from_the_committed_files():
    designs = demo.load_designs()
    assert list(designs) == [demo.MANUAL, demo.THRUST_1, demo.BAR_BEST, demo.SHAPE, demo.JOINT]
    for design in designs.values():
        assert np.asarray(design.control).shape == (3, 6)
    bar = designs[demo.THRUST_1]
    assert all(float(abs(np.asarray(w)).max()) == 0.0 for w, _ in bar.params[-1:])  # the bar: last layer zero
    for name in (demo.MANUAL, demo.BAR_BEST):
        for (w, b), (v, c) in zip(designs[name].params, bar.params):
            np.testing.assert_array_equal(np.asarray(w), np.asarray(v))
    assert float(abs(np.asarray(designs[demo.JOINT].params[-1][0])).max()) > 0.0  # a shape that is not the bar
    np.testing.assert_array_equal(designs[demo.SHAPE].control, bar.control)  # geometry only: Thrust 1's trajectory
    assert not np.allclose(designs[demo.JOINT].control, bar.control)
    assert not np.allclose(designs[demo.BAR_BEST].control, bar.control)


def test_the_bars_cross_section_is_400_square_millimetres_everywhere():
    bar = demo.load_designs()[demo.THRUST_1]
    z, areas = demo.section_areas(bar, stations=9)
    assert z[0] > 0.0 and z[-1] < sdf.SDFConfig().length
    np.testing.assert_allclose(areas, 400.0, rtol=0.03)
    _, shaped = demo.section_areas(demo.load_designs()[demo.JOINT], stations=9)
    assert shaped.max() > 1.1 * 400.0 and shaped[0] == pytest.approx(areas[0])  # thicker somewhere, same at the mount


def test_all_claims_hold_on_data_that_satisfies_them():
    results = _results()
    outcome = demo.checks(results)
    assert len(outcome) == 5 and all(holds for _, holds, _ in outcome), outcome
    text = demo.summarize(results)
    assert text.count("PASS") == 5 and "FAIL" not in text
    assert "averaged over several fresh meshes" in text  # the committed multi-mesh record is printed too


@pytest.mark.parametrize("change, failing", [
    ({"joint_shift": -1.0}, "(b)"),                         # the joint design below the trajectory-only one
    ({"violation": "Fx at 101.0% of its limit"}, "every design inside every limit"),
    ({"inflate": 2.5}, "(c)"),                              # fits 2.5 times wider than predicted
])
def test_each_claim_fails_when_the_data_breaks_it(change, failing):
    outcome = demo.checks(_results(**change))
    failed = [claim for claim, holds, _ in outcome if not holds]
    assert any(failing in claim for claim in failed), outcome
    assert "FAIL" in demo.summarize(_results(**change))


def test_the_figure_is_drawn_from_saved_results(tmp_path):
    results = json.loads(json.dumps(_results(samples=80)))  # as read back from the JSON file
    demo.plot(results, tmp_path / "figure.png")
    assert (tmp_path / "figure.png").stat().st_size > 50_000


def test_the_committed_comparison_is_the_one_the_summary_prints():
    record = json.loads(codesign.JOINT_PATH.with_suffix(".json").read_text())["comparison"]
    for size in ("2.5", "1.6"):
        table = record[size]
        assert table["joint design"]["mean"] > table["bar, its best trajectory"]["mean"]
        assert table["joint design"]["mean"] > table["optimized shape, Thrust 1 trajectory"]["mean"]
        assert table["optimized shape, Thrust 1 trajectory"]["mean"] > table["bar, Thrust 1 trajectory"]["mean"]
        assert all(row["feasible"] for row in table.values())
        # The joint design's worst mesh is above the trajectory-only design's best.
        assert table["joint design"]["low"] > table["bar, its best trajectory"]["high"]
