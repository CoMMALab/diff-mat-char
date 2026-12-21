"""Thrust 3, step 3: the gradient-against-remeshing study's bookkeeping, and its committed record."""

import json

import numpy as np
import pytest

from diff_mat_char.geometry_design import gradient_check


def _record(predicted=0.4, up=0.25, down=0.15, noise=0.0):
    """A record as ``run`` writes it: three meshes per shape, one direction."""
    rows = []
    for mesh, wobble in enumerate((-1.0, 0.0, 1.0)):
        rows.append({"size": 5.0, "shape": "base", "mesh": mesh, "nodes": 4000, "log_det": 30.0 + noise * wobble,
                     "predicted": {"ascent": predicted + 0.01 * wobble}, "seconds": 1.0})
        rows.append({"size": 5.0, "shape": "ascent +", "mesh": mesh, "nodes": 4000,
                     "log_det": 30.0 + up + 0.02 * wobble, "seconds": 1.0})
        rows.append({"size": 5.0, "shape": "ascent -", "mesh": mesh, "nodes": 4000,
                     "log_det": 30.0 - down + 0.02 * wobble, "seconds": 1.0})
    return {"amplitude": 1.0, "directions": {"ascent": [0.0]}, "rows": rows}


def test_the_measured_change_is_the_difference_of_the_two_sides_means_with_its_standard_error():
    (row,) = gradient_check.table(_record())
    assert row["predicted"] == pytest.approx(0.4) and row["predicted_sd"] == pytest.approx(0.01)
    assert row["measured"] == pytest.approx(0.4)  # 0.25 up and 0.15 down
    assert row["standard_error"] == pytest.approx(np.sqrt(2 * 0.02**2 / 3))
    assert row["deviation_in_standard_errors"] == pytest.approx(0.0, abs=1e-9)
    assert row["up"] == pytest.approx(0.25) and row["down"] == pytest.approx(0.15)  # unequal: curvature


def test_a_gradient_that_is_wrong_shows_as_a_deviation_in_standard_errors():
    (row,) = gradient_check.table(_record(predicted=0.1))
    assert row["deviation_in_standard_errors"] > 10.0
    assert "ascent" in gradient_check.summarize(_record(predicted=0.1))


def test_the_same_mesh_change_is_compared_with_the_fresh_one_only_where_both_sides_moved():
    record = _record()
    # Two meshes of the base shape moved with the field; on the second the mesh could not follow.
    record["rows"] += [
        {"size": 5.0, "shape": "same mesh", "mesh": 0, "nodes": 4000, "log_det": 30.0,
         "moved": {"ascent +": 30.2, "ascent -": 29.9}},
        {"size": 5.0, "shape": "same mesh", "mesh": 1, "nodes": 4000, "log_det": 30.0,
         "moved": {"ascent +": 30.3, "ascent -": None}},
    ]
    (row,) = gradient_check.table(record)
    assert row["fraction"] == 1.0
    assert row["same_mesh"] == pytest.approx(0.3) and row["same_mesh_count"] == 1
    assert row["fresh_minus_same_in_standard_errors"] == pytest.approx(0.1 / row["standard_error"])
    assert "same mesh" in gradient_check.summarize(record)


def test_the_committed_record_covers_every_size_and_direction():
    record = json.loads(gradient_check.DEFAULT_OUT.read_text())
    rows = gradient_check.table(record)
    names = set(record["directions"])
    assert names == {"ascent"} | {f"random {k}" for k in range(gradient_check.RANDOM_DIRECTIONS)}
    for size in gradient_check.MESHES:
        for fraction in gradient_check.FRACTIONS:
            assert {row["direction"] for row in rows if row["size"] == size and row["fraction"] == fraction} == names
    assert all(np.isfinite(row["measured"]) and row["standard_error"] > 0.0 for row in rows)
