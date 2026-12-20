"""Thrust 2, step 7: optimizing the shape under a fixed trajectory."""

import jax
import numpy as np
import pytest

from diff_mat_char.experiment_design import optimize, specimen
from diff_mat_char.geometry_design import constraints, optimize_geometry, sdf, tetmesh

CONFIG = sdf.SDFConfig()
BAR = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
needs_ftetwild = pytest.mark.skipif(not tetmesh.FTETWILD.exists(), reason="needs the fTetWild binary")


def _control():
    return optimize.load_controls(optimize.DESIGN_PATH)["optimized"]


def test_a_mesh_is_remade_before_its_stranded_nodes_can_matter():
    options = optimize_geometry.Options()
    assert options.remesh_travel <= tetmesh.EDGE_REACH
    assert options.update_travel <= 0.5 * options.remesh_travel
    # Every cost starts to act inside its hard limit.
    assert options.wrench_target < 1.0 and options.stretch_target < options.limits.max_stretch
    assert 0.0 < options.volume_margin and 0.0 < options.feature_margin


def test_motion_limits_are_measured_as_in_thrust_1():
    options = optimize_geometry.Options()
    spline = optimize_geometry._spline(_control(), options)
    problem = optimize.DesignProblem(specimen.load_beam(5.0, dt=options.dt), duration=options.duration)
    np.testing.assert_allclose(optimize_geometry._motion_usage(spline, options), problem.motion_usage(spline),
                               rtol=1e-12)


def test_every_hard_limit_is_reported_in_words():
    options = optimize_geometry.Options()
    good = constraints.GeometryReport(0.0, 5.0, 1.0, 8.0, 1, True, 0.005)
    inside = np.array([0.9, 0.9, 0.5, 0.5, 0.5, 0.1, 0.3, 0.6])
    assert optimize_geometry._violations(good, inside, 1.4, options) == []
    over = inside.copy()
    over[1] = 1.02
    found = optimize_geometry._violations(good, over, 1.4, options)
    assert len(found) == 1 and "Fy" in found[0]
    found = optimize_geometry._violations(good, inside, 1.51, options)
    assert len(found) == 1 and "stretch" in found[0]
    thin = constraints.GeometryReport(0.0, 5.0, 0.65, 3.0, 1, True, 0.005)
    assert len(optimize_geometry._violations(thin, inside, 1.4, options)) == 2


def test_a_result_is_saved_and_read_back(tmp_path):
    key = jax.random.PRNGKey(2)
    params = [(w + 0.01 * jax.random.normal(jax.random.fold_in(key, i), w.shape), b) for i, (w, b) in enumerate(BAR)]
    row = {"evaluation": 3, "log_det": 30.0, "violations": []}
    result = optimize_geometry.Result(CONFIG, params, row, [row], optimize_geometry.Options())
    optimize_geometry.save_result(result, tmp_path / "shape.npz", tmp_path / "shape.json", {"trajectory": "optimized"})
    config, loaded = sdf.load(tmp_path / "shape.npz")
    assert config == CONFIG
    for (w, b), (v, c) in zip(params, loaded):
        np.testing.assert_array_equal(np.asarray(w), np.asarray(v))
        np.testing.assert_array_equal(np.asarray(b), np.asarray(c))
    import json
    record = json.loads((tmp_path / "shape.json").read_text())
    assert record["best"] == row and record["trajectory"] == "optimized" and record["options"]["edge_length"] == 2.5


@needs_ftetwild
@pytest.mark.cuda
def test_a_short_run_only_keeps_steps_that_raise_the_merit_and_ends_inside_every_limit(tmp_path):
    """Six evaluations on the 5 mm mesh. Whatever is accepted on a mesh has a higher merit than
    what it replaced there; the returned shape passed every hard check; a checkpoint was written
    at it; and the run did change the shape."""
    options = optimize_geometry.Options(edge_length=5.0, updates=3, evaluations=6)
    saved = []
    result = optimize_geometry.optimize_geometry(
        CONFIG, BAR, _control(), options, log=lambda *_: None,
        checkpoint=lambda params, row, history: saved.append(row["evaluation"]))
    history = result.history
    assert 2 <= len(history) <= 6 + 1  # a remesh after the last step may add one evaluation
    assert history[0]["note"] == "start" and history[0]["accepted"]
    current = history[0]
    steps = 0
    for row in history[1:]:
        if row["note"] == "trial" and row["accepted"]:
            assert row["mesh"] == current["mesh"] and row["merit"] > current["merit"]
            current, steps = row, steps + 1
        elif row["note"] == "trial":
            assert not row["merit"] > current["merit"]
        else:  # the same shape on a new mesh: the new reference
            assert row["note"] == "remeshed" and row["accepted"]
            current = row
    assert 1 <= steps <= 3
    assert result.best["violations"] == [] and result.best["accepted"]
    assert saved and saved[-1] == result.best["evaluation"]
    moved = max(float(np.abs(np.asarray(w) - np.asarray(v)).max()) for (w, _), (v, _) in zip(result.params, BAR))
    assert moved > 0.0
    report = constraints.check_geometry(constraints.field_of(CONFIG, result.params), CONFIG)
    assert report.violations() == []
