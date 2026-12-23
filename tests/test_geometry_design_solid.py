"""Thrust 4, steps 9 and 10: the solid reconstructed from a density field, and the ablation table."""

import numpy as np
import pytest

from diff_mat_char.geometry_design import density, designs, extraction, sdf, solid, tetmesh

CONFIG = sdf.SDFConfig()


@pytest.fixture(scope="module")
def mesh():
    return density.background(CONFIG, 5.0)


def test_marching_tetrahedra_closes_a_sphere_and_winds_it_outward():
    spacing, radius = 0.5, 6.0
    axis = np.arange(-8.25, 8.5, spacing)  # no node on the surface
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    vertices, triangles = solid.marching_tetrahedra(np.full(3, axis[0]), spacing, np.linalg.norm(points, axis=-1) - radius)
    assert extraction.open_edges(triangles) == 0
    volume = extraction.enclosed_volume(vertices, triangles)
    assert volume > 0.0 and abs(volume / (4.0 / 3.0 * np.pi * radius**3) - 1.0) < 0.01
    assert np.abs(np.linalg.norm(vertices, axis=1) - radius).max() < 0.05


@pytest.mark.parametrize("pattern", ["bar", "perforated"])
def test_a_reconstructed_solid_is_closed_has_the_bars_volume_and_the_bars_mounts(mesh, pattern):
    rho = density.bar_density(mesh) if pattern == "bar" else density.perforated_density(mesh)
    built = solid.reconstruct(mesh, rho)
    assert extraction.open_edges(built.triangles) == 0
    assert abs(built.volume_fraction - 1.0) <= 1.0e-3  # the threshold was moved to get here
    assert built.vertices[:, 2].min() == pytest.approx(0.0, abs=1e-9)
    assert built.vertices[:, 2].max() == pytest.approx(CONFIG.length, abs=1e-9)
    report = solid.SolidBackend(built).report()
    assert report.mount_change == 0.0 and report.envelope_margin >= 0.0
    assert report.bodies == 1 and report.joins_faces
    assert report.violations(designs.OPTIONS.hard_limits) == []
    middle = (built.vertices[:, 2] > 20.0) & (built.vertices[:, 2] < 60.0)
    extent = np.abs(built.vertices[middle, :2]).max()
    if pattern == "bar":  # the bar comes back as the bar: measured 10.11 mm for its 10 mm half-width
        assert extent < 10.2
    else:  # the holes are there: material missing at them, so the rest stands further out
        assert extent > 10.4


def test_a_field_cut_in_two_is_reported_as_two_pieces(mesh):
    rho = density.bar_density(mesh)
    rho[(np.abs(mesh.centroids[:, 2] - 40.0) < 5.0) & mesh.designable] = 0.0
    report = solid.SolidBackend(solid.reconstruct(mesh, rho)).report()
    assert report.bodies == 2 and not report.joins_faces
    assert any("separate pieces" in violation for violation in report.violations(designs.OPTIONS.hard_limits))


def test_the_solid_meshes_into_a_specimen_held_on_the_bars_faces(mesh):
    backend = solid.SolidBackend(solid.reconstruct(mesh, density.perforated_density(mesh)))
    realization = backend.realize(edge_length=5.0, quadratic=True, dt=2.0e-2)
    body = realization.specimen
    rest = body.rest_positions
    assert np.all(rest[body.base_vertices, 2] == 0.0) and np.all(rest[body.moving_vertices, 2] == CONFIG.length)
    assert np.abs(rest[body.base_vertices, :2]).max() <= 10.0 + 0.1
    volume = tetmesh.tet_volumes(realization.points, realization.tets).sum() / CONFIG.bar_volume
    assert abs(volume - 1.0) < 0.005  # within the equal-volume limit as a mesh too
    assert body.quadratic and backend.size == mesh.designable.sum()


def test_the_ablation_table_reads_the_saved_comparison():
    row = lambda mean, feasible=True, violations=(): {  # noqa: E731
        "mean": mean, "sd": 0.01, "feasible": feasible, "variables": 40,
        "meshes": [{"violations": list(violations)}, {"violations": []}]}
    record = {"2.5": {"bar, its best trajectory": row(30.6), "sections, joint": row(31.25)},
              "1.8": {"bar, its best trajectory": row(30.63),
                      "sections, joint": row(31.27, False, ["largest principal stretch 1.511, over 1.5"])}}
    result = designs.ablation(record)
    assert [r["design"] for r in result["rows"]] == ["bar, its best trajectory", "spline sections, joint"]
    sections = result["rows"][1]
    assert sections["variables"] == 40 and sections["sizes"]["2.5"]["gain"] == pytest.approx(0.65)
    assert not sections["sizes"]["1.8"]["feasible"]
    text = designs.ablation_table(result)
    assert "NO: largest principal stretch 1.511" in text and "31.250 +- 0.010 (+0.65)" in text
