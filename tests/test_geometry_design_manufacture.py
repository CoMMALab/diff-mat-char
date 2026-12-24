"""The exported surface and the manufacturability controls of a map-backend design (no simulation)."""

import json

import numpy as np
import pytest

from diff_mat_char.geometry_design import codesign, designs, extraction, ffd, manufacture, sdf


def test_the_bar_surface_is_closed_wound_outward_and_has_the_bars_volume():
    config = sdf.SDFConfig()
    vertices, triangles = manufacture.bar_surface(config, 2.0)
    assert extraction.open_edges(triangles) == 0
    assert extraction.enclosed_volume(vertices, triangles) == pytest.approx(config.bar_volume, rel=1e-12)


def test_an_stl_file_reads_back_the_triangles_it_was_given(tmp_path):
    vertices, triangles = manufacture.bar_surface(sdf.SDFConfig(), 5.0)
    manufacture.write_stl(tmp_path / "bar.stl", vertices, triangles)
    assert np.allclose(manufacture.read_stl(tmp_path / "bar.stl"), vertices[triangles], atol=1e-5)


def test_the_bar_passes_every_control_and_a_squeezed_or_out_of_range_design_does_not():
    backend = ffd.FreeFormDeformation()
    control = np.zeros((4, 6))
    bar = manufacture.controls(codesign.ShapeDesign(backend, backend.bar(), control), spacing=2.0)
    assert bar["inside_every_control"]
    assert bar["controls"]["thinnest wall, mm"]["value"] == pytest.approx(20.0)
    far = backend.bar().reshape(backend.shape).copy()
    far[..., 0] = 13.0  # every free control point 13 mm along x: out of the accepted range
    report = manufacture.controls(codesign.ShapeDesign(backend, far.reshape(-1), control), spacing=2.0)
    assert not report["inside_every_control"]
    assert not report["controls"]["largest control displacement, mm"]["inside"]
    # The mounting zones do not move whatever the design.
    assert report["controls"]["largest motion of a mounting-zone surface point, mm"]["value"] == 0.0


def test_the_export_writes_a_surface_that_encloses_what_the_backend_integrates(tmp_path):
    backend = ffd.FreeFormDeformation()
    design = 1.5 * np.random.default_rng(0).standard_normal(backend.size)
    shape = codesign.ShapeDesign(backend, design, np.zeros((4, 6)))
    report = manufacture.export(shape, tmp_path / "part.stl", "a test design", spacing=1.0)
    integral = report["controls"]["volume, fraction of the bar's (backend integral)"]["value"]
    assert report["volume_read_back_from_stl"] == pytest.approx(integral, abs=2e-4)
    assert json.loads((tmp_path / "part.trajectory.json").read_text())["control"] == np.zeros((4, 6)).tolist()
    assert json.loads((tmp_path / "part.report.json").read_text())["design"] == "a test design"


def test_the_committed_primary_candidate_is_exported_and_inside_every_control():
    report = json.loads(manufacture.EXPORT.with_suffix(".report.json").read_text())
    assert report["design"] == designs.PRIMARY and report["inside_every_control"]
    shape = codesign.load_shape(designs.design_path("ffd", "joint"))
    corners = manufacture.read_stl(manufacture.EXPORT)
    vertices, triangles = manufacture.design_surface(shape)
    assert np.allclose(corners, vertices[triangles], atol=1e-4)  # the file is this design's surface
    volume = np.einsum("ni,ni->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6.0
    assert abs(volume / sdf.SDFConfig().bar_volume - 1.0) < 0.005
    assert json.loads(manufacture.EXPORT.with_suffix(".trajectory.json").read_text())["control"] == np.asarray(shape.control).tolist()


def test_a_comparison_row_is_summarized_over_all_its_meshes():
    rows = [{"log_det": 31.0, "violations": []}, {"log_det": 31.2, "violations": []}, {"log_det": 31.1, "violations": ["stretch 1.6"]}]
    found = designs.summarize(rows)
    assert found["mean"] == pytest.approx(31.1) and found["sd"] == pytest.approx(0.1)
    assert (found["low"], found["high"]) == (31.0, 31.2) and not found["feasible"]
    assert designs.summarize(rows[:2])["feasible"]
