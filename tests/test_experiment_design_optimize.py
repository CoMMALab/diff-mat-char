"""Step 8: trajectory optimization for D-optimality inside the rig's limits."""

import numpy as np
import pytest

from diff_mat_char.experiment_design import optimize, specimen


def _evaluation(log_det, usage, simulated=True):
    return optimize.Evaluation(np.zeros((3, 6)), log_det, np.eye(2), np.asarray(usage, dtype=float),
                               np.zeros((1, 6)), simulated)


def test_rig_limits_are_the_configured_ones_in_this_unit_system():
    np.testing.assert_array_equal(optimize.RIG_LIMITS.wrench, [15.0, 15.0, 25.0, 1000.0, 1000.0, 1000.0])
    assert optimize.RIG_LIMITS.speed == 20.0 and optimize.RIG_LIMITS.acceleration == 50.0  # mm/s, mm/s^2
    assert len(optimize.CONSTRAINT_NAMES) == 8


def test_feasibility_needs_every_limit_and_a_simulation_that_ran():
    assert _evaluation(30.0, [0.2] * 7 + [1.0]).feasible
    assert not _evaluation(30.0, [0.2] * 7 + [1.0 + 1e-9]).feasible
    assert not _evaluation(30.0, [0.2] * 8, simulated=False).feasible


def test_best_feasible_ignores_better_scores_outside_the_limits():
    problem = optimize.DesignProblem(specimen.load_beam(5.0, dt=2.0e-2), duration=2.0)
    assert problem.best_feasible() is None
    problem.evaluations += [_evaluation(25.0, [0.5] * 8), _evaluation(40.0, [1.2] * 8),
                            _evaluation(31.0, [0.9] * 8), _evaluation(99.0, [0.1] * 8, simulated=False)]
    assert problem.best_feasible().log_det == 31.0


def test_motion_usage_of_a_known_trajectory():
    """A hold at 3 mm reached by the spline: speed and acceleration against the limits, and both scale."""
    problem = optimize.DesignProblem(specimen.load_beam(5.0, dt=2.0e-2), duration=2.0)
    control = optimize.manual_baselines()["axial pull"]
    speed, acceleration = problem.motion_usage(problem.spline(control))
    assert 0.0 < speed < 1.0 and 0.0 < acceleration < 1.0
    # Twice the distance in the same time: twice the speed and twice the acceleration.
    doubled = problem.motion_usage(problem.spline(2.0 * control))
    np.testing.assert_allclose(doubled, (2.0 * speed, 2.0 * acceleration), rtol=1e-12)
    # Rotation alone does not move the reference point.
    assert problem.motion_usage(problem.spline(np.tile([0, 0, 0, 0.3, 0.1, 0.5], (3, 1)))) == (0.0, 0.0)
    # The speed is the largest step-to-step displacement over dt.
    times = np.concatenate([[0.0], problem.spline(control).step_times(0.02)])
    z = np.asarray(problem.spline(control).poses(times))[:, 2]
    assert np.isclose(speed * 20.0, np.abs(np.diff(z)).max() / 0.02)


def test_design_file_round_trip(tmp_path):
    problem = optimize.DesignProblem(specimen.load_beam(5.0, dt=2.0e-2), duration=2.0)
    first = optimize.Evaluation(np.arange(18.0).reshape(3, 6), 12.5, np.diag([4.0, 1.0]),
                                np.linspace(0.1, 0.8, 8), np.zeros((1, 6)))
    optimize.save_design(tmp_path / "design.json", problem, {"optimized": first})
    np.testing.assert_array_equal(optimize.load_controls(tmp_path / "design.json")["optimized"], first.control)


@pytest.mark.cuda
def test_the_committed_design_beats_both_manual_baselines_inside_every_limit():
    """Re-simulate the committed design file: the optimized trajectory against the two manual ones.

    The file was produced by ``python -m diff_mat_char.experiment_design.optimize``. Its numbers
    are not trusted: every trajectory in it is simulated again here.
    """
    controls = optimize.load_controls(optimize.DESIGN_PATH)
    assert set(controls) == {"axial pull", "pull with twist", "optimized"}
    for name, control in optimize.manual_baselines().items():
        np.testing.assert_array_equal(controls[name], control)
    problem = optimize.DesignProblem(specimen.load_beam(5.0, dt=2.0e-2), duration=2.0)
    scored = {name: problem.evaluate(control) for name, control in controls.items()}

    optimized = scored["optimized"]
    assert optimized.feasible, dict(zip(optimize.CONSTRAINT_NAMES, optimized.usage))
    assert np.all(optimized.control >= problem.lower) and np.all(optimized.control <= problem.upper)
    for name in ("axial pull", "pull with twist"):
        assert scored[name].feasible  # the comparison is with trajectories the rig could run
        assert optimized.log_det > scored[name].log_det + 5.0  # e^5: more than 100x in det(I)
    # Not a win by amplitude alone: the baselines already use most of the axial force limit.
    assert scored["axial pull"].usage[2] > 0.8


@pytest.mark.cuda
@pytest.mark.slow
def test_a_short_optimization_improves_on_its_start_and_stays_inside_the_limits():
    problem = optimize.DesignProblem(specimen.load_beam(5.0, dt=2.0e-2), duration=2.0)
    start = optimize.manual_baselines()["pull with twist"]
    best = optimize.optimize_trajectory(problem, start, max_evaluations=45)
    assert best.feasible and best is problem.best_feasible()
    assert best.log_det > problem.evaluations[0].log_det + 1.0
    assert np.all(best.usage <= 1.0)
