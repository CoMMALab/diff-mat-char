"""Thrust 4, step 5a: the script that produces and compares the designs."""

import numpy as np
import pytest

from diff_mat_char.geometry_design import designs, optimize_geometry, parametric


def test_every_design_is_made_under_the_same_controls():
    options = designs.OPTIONS
    assert options.quadratic and options.equal_volume
    assert (options.edge_length, options.validation_edge_length) == (5.0, 2.5)
    assert options.validation_meshes == 3
    limits = options.hard_limits
    assert (limits.volume_low, limits.volume_high) == (0.995, 1.005)
    assert set(designs.BACKENDS) == {"sections", "ffd", "neural"}
    assert designs.design_path("ffd", "joint").name == "t4_ffd_joint.npz"


def _validation(mean, violations=()):
    return optimize_geometry.Validation([mean - 0.01, mean, mean + 0.01], list(violations), 1.0, 2.5)


def test_a_trajectory_is_shrunk_until_the_validation_meshes_accept_it(monkeypatch):
    """Over a limit at full size and at 98%, inside at 96%: two shrinks, and the control that is
    returned is the one that was accepted."""
    seen = []

    def validate(backend, design, control, options):
        seen.append(np.array(control))
        return _validation(30.0 - 0.1 * len(seen), ["peel"] if len(seen) < 3 else [])

    monkeypatch.setattr(designs.geometry, "validate", validate)
    start = np.arange(18.0).reshape(3, 6)
    control, found, shrinks = designs.repair(None, None, start, log=lambda *_: None)
    assert shrinks == 2 and found.feasible and len(seen) == 3
    np.testing.assert_allclose(control, 0.98 ** 2 * start)
    np.testing.assert_array_equal(control, seen[-1])


def test_a_trajectory_that_cannot_be_repaired_is_an_error(monkeypatch):
    monkeypatch.setattr(designs.geometry, "validate", lambda *args: _validation(30.0, ["Fz at 120.0% of its limit"]))
    with pytest.raises(RuntimeError, match="Fz"):
        designs.repair(None, None, np.ones((3, 6)), attempts=3, log=lambda *_: None)


def test_one_that_is_already_inside_is_left_alone(monkeypatch):
    monkeypatch.setattr(designs.geometry, "validate", lambda *args: _validation(30.0))
    start = np.ones((3, 6))
    control, _, shrinks = designs.repair(None, None, start, log=lambda *_: None)
    assert shrinks == 0
    np.testing.assert_array_equal(control, start)


def test_the_table_gives_each_design_against_the_bars_best():
    record = {"2.5": {"bar, its best trajectory": {"mean": 30.6, "sd": 0.02, "feasible": True},
                      "sections, shape": {"mean": 30.9, "sd": 0.03, "feasible": True},
                      "ffd, joint": {"mean": 31.2, "sd": 0.05, "feasible": False}}}
    text = designs.table(record)
    assert "2.5 mm" in text and "+0.300 against the bar's best" in text and "+0.600" in text
    lines = {line.split("  ")[1].strip(): line for line in text.splitlines()[1:]}
    assert " yes" in lines["sections, shape"] and "NO" in lines["ffd, joint"]


def test_saved_designs_are_found_by_backend_and_mode(tmp_path, monkeypatch):
    from diff_mat_char.geometry_design import codesign

    monkeypatch.setattr(designs, "DESIGNS", tmp_path)
    monkeypatch.setattr(designs, "BAR_TRAJECTORY", tmp_path / "t4_bar_trajectory.json")
    backend = parametric.SectionSpline()
    codesign.save_shape(designs.design_path("sections", "shape"), codesign.ShapeDesign(backend, np.zeros(backend.size), np.ones((3, 6))))
    found = designs.saved_designs()
    assert set(found) == {"bar, Thrust 1 trajectory", "sections, shape"}
    assert isinstance(found["sections, shape"].backend, parametric.SectionSpline)
