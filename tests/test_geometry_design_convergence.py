"""Thrust 3, step 2: the convergence study's bookkeeping (the measurements themselves are in
docs/figures/thrust3_convergence.json and the progress file; they are not re-run here)."""

import json

import numpy as np
import pytest

from diff_mat_char.geometry_design import convergence


def _rows(values, element="quadratic", nu=0.45, name="bar's best"):
    """Rows as ``run`` writes them: ``values`` maps a size to the log det of each of its meshes."""
    rows = []
    for size, log_dets in values.items():
        for mesh, log_det in enumerate(log_dets):
            rows.append({"element": element, "size": size, "mesh": mesh, "nodes": int(1e5 / size**3),
                         "poisson_ratio": nu, "trajectory": name, "seconds": 1.0, "log_det": log_det,
                         "se_mu": 1e-4, "se_lam": 1e-2, "se_mu_relative": 2e-4, "se_lam_relative": 2e-3,
                         "peak_wrench": [10.0, 12.0, 17.0, 300.0, 400.0, 50.0]})
    return rows


def test_cells_are_means_and_standard_deviations_over_meshes():
    rows = _rows({5.0: [30.0, 30.2, 30.4], 2.5: [29.9, 30.1]})
    cells = convergence.table(rows)
    coarse = cells[("quadratic", 0.45, "bar's best", 5.0)]
    assert coarse["meshes"] == 3 and coarse["log_det"] == pytest.approx(30.2)
    assert coarse["log_det_sd"] == pytest.approx(0.2)
    assert coarse["peak_force"] == pytest.approx(17.0)
    fine = cells[("quadratic", 0.45, "bar's best", 2.5)]
    assert fine["meshes"] == 2 and fine["log_det"] == pytest.approx(30.0)


def test_a_failed_run_is_reported_and_left_out_of_the_means():
    rows = _rows({5.0: [30.0, 30.2]})
    rows.append({"element": "quadratic", "size": 5.0, "mesh": 2, "nodes": 800, "poisson_ratio": 0.45,
                 "trajectory": "bar's best", "seconds": 3.0, "error": "RuntimeError: the solver gave up"})
    assert convergence.table(rows)[("quadratic", 0.45, "bar's best", 5.0)]["meshes"] == 2
    text = convergence.summarize(rows)
    assert "1 run(s) did not complete" in text and "the solver gave up" in text


def test_the_summary_lists_sizes_from_coarse_to_fine_with_the_change_between_them():
    rows = _rows({10.0: [31.0, 31.2], 5.0: [30.5, 30.7], 2.5: [30.55, 30.65]})
    lines = convergence.summarize(rows).splitlines()
    sizes = [float(line.split()[0]) for line in lines if line.strip() and line.split()[0].replace(".", "").isdigit()]
    assert sizes == [10.0, 5.0, 2.5]
    assert "-0.500" in "".join(lines) and "+0.000" in "".join(lines)


def test_the_committed_record_has_every_cell_the_step_asks_for():
    rows = json.loads(convergence.DEFAULT_OUT.read_text())
    cells = convergence.table(rows)
    for element, sizes in (("linear", (5.0, 2.5, 1.6, 1.2)), ("quadratic", (10.0, 7.0, 5.0, 3.5, 2.5))):
        for nu in convergence.POISSON_RATIOS:
            for name in ("Thrust 1 optimized", "bar's best"):
                for size in sizes:
                    cell = cells[(element, nu, name, size)]
                    assert cell["meshes"] >= 3 and np.isfinite(cell["log_det"]) and np.isfinite(cell["log_det_sd"])
    # The one extra, finer quadratic size: converged against it at nu = 0.45; at nu = 0.49 the
    # tangent solve did not finish there, and that is recorded, not dropped.
    for name in ("Thrust 1 optimized", "bar's best"):
        finest, working = cells[("quadratic", 0.45, name, 1.8)], cells[("quadratic", 0.45, name, 2.5)]
        noise = np.sqrt(finest["log_det_sd"] ** 2 / finest["meshes"] + working["log_det_sd"] ** 2 / working["meshes"])
        assert abs(working["log_det"] - finest["log_det"]) < 2.0 * noise  # measured: 0.7 and 0.1 standard errors
    failed = [row for row in rows if "error" in row]
    assert failed and all((row["element"], row["size"], row["poisson_ratio"]) == ("quadratic", 1.8, 0.49)
                          for row in failed)
