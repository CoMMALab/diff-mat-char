"""Step 9: the demonstration script's reporting and figure, on made-up results (no simulation)."""

import json

import numpy as np

from diff_mat_char.experiment_design import demo, optimize


def _fake_results(samples=40):
    rng = np.random.default_rng(0)
    truth = np.array([0.45, 4.0])
    trajectories = {}
    for name, scale in (("axial pull", 100.0), ("pull with twist", 10.0), ("optimized", 1.0)):
        bound = scale**2 * np.array([[1.0e-8, -1.5e-6], [-1.5e-6, 4.0e-4]])
        errors = rng.multivariate_normal(np.zeros(2), bound, size=samples)
        info = np.linalg.inv(bound)
        trajectories[name] = {
            "control": np.zeros((3, 6)).tolist(),
            "log_det": float(np.linalg.slogdet(info)[1]),
            "information": info.tolist(),
            "predicted_standard_error": np.sqrt(np.diag(bound)).tolist(),
            "monte_carlo_standard_error": errors.std(axis=0, ddof=1).tolist(),
            "monte_carlo_mean_error": errors.mean(axis=0).tolist(),
            "predicted_correlation": -0.75,
            "monte_carlo_correlation": float(np.corrcoef(errors.T)[0, 1]),
            "limit_usage": dict(zip(optimize.CONSTRAINT_NAMES, [0.5] * 8)),
            "estimates": (truth + errors).tolist(),
            "seconds": 1.0,
        }
    return {"truth": {"mu": truth[0], "lam": truth[1]}, "samples": samples, "seed": 0, "vertices": 450,
            "steps": 100, "duration_s": 2.0, "noise_sigma": [0.01] * 6,
            "variance_sampling_error": float(np.sqrt(2.0 / (samples - 1))), "trajectories": trajectories}


def test_the_95_percent_region_holds_95_percent_of_a_gaussian():
    bound = np.array([[2.0, -1.2], [-1.2, 1.0]])
    outline = demo._ellipse(bound)
    # Every boundary point is at Mahalanobis distance^2 5.991, the 95% point of chi-square(2).
    np.testing.assert_allclose(np.einsum("ni,ij,nj->n", outline, np.linalg.inv(bound), outline), 5.991, rtol=1e-12)
    draws = np.random.default_rng(1).multivariate_normal(np.zeros(2), bound, size=200_000)
    inside = np.einsum("ni,ij,nj->n", draws, np.linalg.inv(bound), draws) <= 5.991
    assert abs(inside.mean() - 0.95) < 0.002


def test_summary_reports_every_trajectory_and_the_gain():
    results = _fake_results()
    text = demo.summarize(results)
    for name in results["trajectories"]:
        assert name in text
    assert "optimized vs axial pull" in text and "optimized vs pull with twist" in text
    # Ten times the standard errors is log(10^4) less log det, and the summary says so.
    assert f"log det +{np.log(1e4):.2f}" in text
    assert "variance / bound" in text
    # Gaussian fits with the predicted covariance: the joint figure is near 2 and nothing is flagged.
    for trajectory in results["trajectories"].values():
        assert abs(demo.joint_error(trajectory, [0.45, 4.0]) - 2.0) < 1.0
    assert "note:" not in text


def test_summary_flags_fits_that_leave_the_predicted_region():
    """Fits that curve off the predicted ellipse keep their marginal spreads but fail the joint check."""
    results = _fake_results(samples=400)
    trajectory = results["trajectories"]["axial pull"]
    truth = np.array([0.45, 4.0])
    errors = np.asarray(trajectory["estimates"]) - truth
    errors[:, 0] += 3.0e-2 * errors[:, 1] ** 2  # bend the cloud: mu error picks up a term quadratic in lam error
    trajectory["estimates"] = (truth + errors).tolist()
    assert demo.joint_error(trajectory, truth) > 5.0
    text = demo.summarize(results)
    assert "note: for axial pull the joint figure is off" in text
    assert "note: for optimized" not in text


def test_figure_and_data_are_written(tmp_path):
    results = _fake_results()
    target = tmp_path / "nested" / "figure.png"
    demo.plot(results, target)
    assert target.stat().st_size > 20_000
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    # The results are plain data: they survive JSON, which is what --replot reads back.
    again = json.loads(json.dumps(results))
    demo.plot(again, tmp_path / "again.png")
    assert set(demo.STYLE) == set(results["trajectories"])
