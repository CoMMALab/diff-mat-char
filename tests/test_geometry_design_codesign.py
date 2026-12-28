"""Thrust 2, step 8: co-design of shape and trajectory."""

import jax
import numpy as np
import pytest

from diff_mat_char.experiment_design import optimize
from diff_mat_char.geometry_design import codesign, constraints, optimize_geometry, sdf, tetmesh

CONFIG = sdf.SDFConfig()
BAR = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
needs_ftetwild = pytest.mark.skipif(not tetmesh.FTETWILD.exists(), reason="needs the fTetWild binary")
# Quadratic tets: on 5 mm linear tets the interface tractions read about twice too high
# (peel 0.96 MPa against 0.49 under Thrust 1's trajectory), over their limits for the bar itself.
COARSE = optimize_geometry.Options(edge_length=7.0, quadratic=True)


def _thrust_1():
    return optimize.load_controls(optimize.DESIGN_PATH)["optimized"]


def test_a_design_is_saved_and_read_back(tmp_path):
    key = jax.random.PRNGKey(3)
    params = [(w + 0.01 * jax.random.normal(jax.random.fold_in(key, i), w.shape), b) for i, (w, b) in enumerate(BAR)]
    design = codesign.Design(CONFIG, params, _thrust_1() * 0.5)
    codesign.save_design(tmp_path / "joint.npz", design, {"phases": [{"phase": "trajectory"}]})
    loaded = codesign.load_design(tmp_path / "joint.npz")
    assert loaded.config == CONFIG
    np.testing.assert_array_equal(loaded.control, design.control)
    for (w, b), (v, c) in zip(params, loaded.params):
        np.testing.assert_array_equal(np.asarray(w), np.asarray(v))
        np.testing.assert_array_equal(np.asarray(b), np.asarray(c))


def test_the_shape_problem_reports_four_more_constraints_than_thrust_1():
    assert codesign.CONSTRAINT_NAMES == optimize.CONSTRAINT_NAMES + ("stretch", "nonlocal stretch", "peel", "shear", "compression")


def test_a_shape_of_any_backend_is_saved_and_read_back(tmp_path):
    from diff_mat_char.geometry_design import ffd, parametric

    rng = np.random.default_rng(0)
    for backend in (parametric.SectionSpline(), ffd.FreeFormDeformation()):
        shape = codesign.ShapeDesign(backend, rng.normal(size=backend.size), _thrust_1() * 0.5)
        codesign.save_shape(tmp_path / "shape.npz", shape, {"phases": []})
        loaded = codesign.load_shape(tmp_path / "shape.npz")
        assert type(loaded.backend) is type(backend) and loaded.backend.size == backend.size
        np.testing.assert_array_equal(loaded.design, shape.design)
        np.testing.assert_array_equal(loaded.control, shape.control)


@pytest.fixture(scope="module")
def bar_problem():
    built = tetmesh.build_specimen(CONFIG, BAR, edge_length=5.0, dt=COARSE.dt, quadratic=True)
    return built, codesign.ShapeDesignProblem(built.specimen, duration=COARSE.duration, config=CONFIG,
                                              wrench_target=0.8, stretch_target=1.4,
                                              hard=constraints.BONDED)  # limits with a bond strength


@needs_ftetwild
@pytest.mark.cuda
def test_usage_is_measured_against_the_targets_and_includes_the_stretch(bar_problem):
    built, problem = bar_problem
    control = _thrust_1()
    evaluation = problem.evaluate(control)
    plain = optimize.DesignProblem(built.specimen, duration=COARSE.duration).evaluate(control)
    assert evaluation.usage.shape == (13,)
    assert evaluation.log_det == pytest.approx(plain.log_det, abs=1e-6)
    np.testing.assert_allclose(evaluation.usage[:6], plain.usage[:6] / 0.8, rtol=1e-6)
    np.testing.assert_allclose(evaluation.usage[6:8], plain.usage[6:8], rtol=1e-12)  # motion: no margin
    stretch = constraints.trajectory_stretch(built.specimen, problem.spline(control), config=CONFIG)
    assert evaluation.usage[8] == pytest.approx((stretch - 1.0) / 0.4, rel=1e-6)
    # The three measures that hold everywhere, against 90% of their limits.
    from diff_mat_char.geometry_design import safety

    safe = safety.trajectory_safety(built.specimen, problem.spline(control))
    np.testing.assert_allclose(evaluation.usage[9:12], safety.limit_usage(safe, constraints.BONDED) / 0.9, rtol=1e-6)
    assert evaluation.usage[12] == 0.0  # no compression limit under the limits of Thrusts 4 and 5
    assert np.all(evaluation.usage[9:12] > 0.3)
    # Thrust 1's trajectory uses about 88% of the wrench limit on a quadratic 5 mm mesh: over an 80% target.
    assert plain.feasible and not evaluation.feasible


@needs_ftetwild
@pytest.mark.cuda
def test_a_trajectory_that_only_overstretches_is_infeasible(bar_problem):
    """Half of Thrust 1's trajectory is far inside every wrench target; with the stretch target
    set under what it produces, the stretch entry alone makes it infeasible."""
    built, _ = bar_problem
    control = 0.5 * _thrust_1()
    relaxed = codesign.ShapeDesignProblem(built.specimen, duration=COARSE.duration, config=CONFIG,
                                          wrench_target=0.97, stretch_target=1.45).evaluate(control)
    assert relaxed.feasible
    stretch = 1.0 + relaxed.usage[8] * 0.45
    tight = codesign.ShapeDesignProblem(built.specimen, duration=COARSE.duration, config=CONFIG,
                                        wrench_target=0.97, stretch_target=1.0 + 0.5 * (stretch - 1.0)).evaluate(control)
    assert not tight.feasible and int(np.argmax(tight.usage)) == 8 and np.all(tight.usage[:8] <= 1.0)


@needs_ftetwild
@pytest.mark.cuda
def test_a_trajectory_that_only_peels_too_hard_is_infeasible(bar_problem):
    """The same half trajectory, with the peel limit set under what it produces: the peel entry
    alone makes it infeasible. (This is what the trajectory phase did not see before.)"""
    import dataclasses

    built, _ = bar_problem
    control = 0.5 * _thrust_1()
    relaxed = codesign.ShapeDesignProblem(built.specimen, duration=COARSE.duration, config=CONFIG,
                                          hard=constraints.BONDED).evaluate(control)
    assert relaxed.feasible
    peel = relaxed.usage[10] * 0.9 * constraints.BONDED.max_peel
    hard = dataclasses.replace(constraints.BONDED, max_peel=0.5 * peel)
    tight = codesign.ShapeDesignProblem(built.specimen, duration=COARSE.duration, config=CONFIG, hard=hard).evaluate(control)
    assert not tight.feasible and int(np.argmax(tight.usage)) == 10 and tight.usage[10] == pytest.approx(2.0 / 0.9, rel=1e-6)


@needs_ftetwild
@pytest.mark.cuda
@pytest.mark.timeout(1800)
def test_one_short_round_of_codesign_improves_on_its_start_inside_every_limit():
    """Trajectory, geometry, trajectory, each with a handful of evaluations on a 7 mm mesh of
    quadratic tets (coarse, to keep fifty-odd rollouts with tangents affordable),
    from the bar under half of Thrust 1's trajectory (which leaves plenty of room to improve).

    Each phase is judged on its own mesh, where the comparison has no mesh noise: no phase ends
    below where it started, and the first trajectory phase gains. Across meshes only
    feasibility is asserted (at 5 mm two meshes of one shape differ by 0.2 to 0.5 in log det;
    this run measured +0.53 start to end)."""
    start = codesign.Design(CONFIG, BAR, 0.5 * _thrust_1())
    seen = []
    design, phases = codesign.codesign(start, COARSE, rounds=1, trajectory_evaluations=25, geometry_evaluations=5,
                                       log=lambda *_: None, checkpoint=lambda d, p: seen.append(len(p)))
    assert [phase["phase"] for phase in phases] == ["trajectory", "geometry", "trajectory"]
    assert seen == [1, 2, 3]
    for phase in phases:
        assert phase["log_det"] >= phase["start_log_det"]
        if phase["phase"] == "trajectory":
            assert max(phase["usage"]) <= 1.0  # inside every target on its mesh
    assert max(phases[0]["start_usage"]) < 0.8  # the half trajectory leaves room
    # Twenty-five simulations in eighteen unknowns is little more than COBYQA's first model:
    # measured gain 0.30 on its mesh. Held to a third of that.
    assert phases[0]["log_det"] > phases[0]["start_log_det"] + 0.1
    assert not np.allclose(design.control, start.control)
    after = optimize_geometry.assess(design.config, design.params, design.control, COARSE)
    assert after.feasible, after.violations
