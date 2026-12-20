"""Thrust 2, step 2: from the neural field to a simulated specimen."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import optimize, specimen
from diff_mat_char.geometry_design import extraction, sdf, tetmesh

CONFIG = sdf.SDFConfig()
BAR = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
needs_ftetwild = pytest.mark.skipif(not tetmesh.FTETWILD.exists(), reason="needs the fTetWild binary")


def perturbed_params():
    """A field that is clearly not the bar: about 19% less volume, rounded edges, lopsided."""
    params = sdf.init_params(CONFIG, jax.random.PRNGKey(4))
    weight, bias = params[-1]
    return params[:-1] + [(0.6 * jax.random.normal(jax.random.PRNGKey(9), weight.shape), bias + 1.5)]


@pytest.mark.parametrize("spacing", [5.0, 2.5, 1.25])
def test_dual_contouring_recovers_the_bar_with_its_sharp_edges(spacing):
    vertices, triangles = extraction.dual_contour(CONFIG, BAR, spacing=spacing)
    assert extraction.open_edges(triangles) == 0  # closed and consistently wound
    # Within 0.1 mm of the box (the check); in fact on it to round-off.
    distance = np.abs(np.asarray(sdf.box_sdf(CONFIG, jnp.asarray(vertices))))
    assert distance.max() < 0.1 and distance.max() < 1e-10
    # Sharp edges kept: there is a vertex at each of the eight corners, and the volume is the
    # bar's exactly, which a surface with chamfered or rounded edges could not have.
    corners = np.array([[sx * 10.0, sy * 10.0, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, 80.0)])
    assert np.linalg.norm(vertices[None] - corners[:, None], axis=2).min(axis=1).max() < 1e-10
    assert abs(extraction.enclosed_volume(vertices, triangles) - 32000.0) < 1e-6
    # Every edge of the bar is traced by vertices: on the edge x = y = 10 there is one per cell.
    on_edge = (np.abs(vertices[:, 0] - 10.0) < 1e-10) & (np.abs(vertices[:, 1] - 10.0) < 1e-10)
    assert on_edge.sum() >= int(80.0 / spacing)


def test_dual_contouring_of_a_curved_shape_is_closed_and_on_the_level_set():
    params = perturbed_params()
    vertices, triangles = extraction.dual_contour(CONFIG, params, spacing=2.5)
    assert extraction.open_edges(triangles) == 0
    assert np.abs(np.asarray(sdf.phi(CONFIG, params, jnp.asarray(vertices)))).max() < 1e-9
    # The same volume as the mesh-free integral of the field, two unrelated computations.
    meshed, sampled = extraction.enclosed_volume(vertices, triangles), float(sdf.volume(CONFIG, params))
    assert abs(meshed / sampled - 1.0) < 0.01 and meshed < 0.9 * 32000.0
    # The mounting faces are still the bar's.
    for z in (0.0, 80.0):
        face = vertices[np.abs(vertices[:, 2] - z) < 1e-9]
        np.testing.assert_allclose([face[:, :2].min(), face[:, :2].max()], [-10.0, 10.0], atol=1e-9)


def test_a_shape_outside_its_envelope_is_refused():
    params = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
    params = params[:-1] + [(params[-1][0], params[-1][1] - 30.0)]  # f = -30 mm: swells far past the envelope
    with pytest.raises(ValueError, match="left its envelope"):
        extraction.dual_contour(CONFIG, params)


def test_boundary_triangles_of_a_single_tet_and_of_two():
    one = np.array([[0, 1, 2, 3]])
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    assert tetmesh.tet_volumes(points, one)[0] > 0
    faces = tetmesh.boundary_triangles(one)
    assert len(faces) == 4 and extraction.open_edges(faces) == 0
    assert extraction.enclosed_volume(points, faces) > 0  # outward
    two = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    assert np.all(tetmesh.tet_volumes(points, two) > 0)
    faces = tetmesh.boundary_triangles(two)
    assert len(faces) == 6 and extraction.open_edges(faces) == 0  # the shared face is gone
    assert np.isclose(extraction.enclosed_volume(points, faces), tetmesh.tet_volumes(points, two).sum())
    assert not any(set(face) == {1, 2, 3} for face in faces.tolist())


@needs_ftetwild
@pytest.mark.parametrize("edge_length", [5.0, 2.5])
def test_the_bar_is_meshed_with_its_boundary_on_the_field_and_its_faces_labelled(edge_length):
    built = tetmesh.build_specimen(CONFIG, BAR, edge_length=edge_length, dt=2.0e-2)
    points, tets, beam = built.points, built.tets, built.specimen
    assert tetmesh.tet_volumes(points, tets).min() > 0.0
    assert abs(tetmesh.tet_volumes(points, tets).sum() / 32000.0 - 1.0) < 1e-4
    # Boundary nodes are on the level set; the projection only closed the mesher's envelope.
    assert np.abs(np.asarray(sdf.phi(CONFIG, BAR, jnp.asarray(points[built.boundary_vertices])))).max() < 1e-9
    assert built.projection_distance < 4.0 * tetmesh.EPSILON * np.linalg.norm([20.0, 20.0, 80.0])
    assert extraction.open_edges(built.boundary_triangles) == 0
    # The two mounting faces: exactly the nodes on z = 0 and z = 80, covering the whole 20 x 20 face.
    np.testing.assert_array_equal(beam.base_vertices, np.flatnonzero(np.abs(points[:, 2]) < 1e-9))
    np.testing.assert_array_equal(beam.moving_vertices, np.flatnonzero(np.abs(points[:, 2] - 80.0) < 1e-9))
    for face in (beam.base_vertices, beam.moving_vertices):
        np.testing.assert_allclose(points[face][:, :2].min(axis=0), [-10.0, -10.0], atol=1e-9)
        np.testing.assert_allclose(points[face][:, :2].max(axis=0), [10.0, 10.0], atol=1e-9)
    np.testing.assert_array_equal(beam.moving_center, [0.0, 0.0, 80.0])


@needs_ftetwild
def test_a_perturbed_field_meshes_cleanly():
    params = perturbed_params()
    built = tetmesh.build_specimen(CONFIG, params, edge_length=2.5, dt=2.0e-2)
    points, tets = built.points, built.tets
    volumes = tetmesh.tet_volumes(points, tets)
    assert volumes.min() > 1e-3  # no slivers
    assert abs(volumes.sum() / float(sdf.volume(CONFIG, params)) - 1.0) < 0.01
    assert np.abs(np.asarray(sdf.phi(CONFIG, params, jnp.asarray(points[built.boundary_vertices])))).max() < 1e-9
    assert built.projection_distance < 0.5
    beam = built.specimen
    np.testing.assert_array_equal(beam.base_vertices, np.flatnonzero(np.abs(points[:, 2]) < 1e-9))
    np.testing.assert_array_equal(beam.moving_vertices, np.flatnonzero(np.abs(points[:, 2] - 80.0) < 1e-9))


@pytest.mark.cuda
def test_the_new_labelling_reproduces_thrust_1_on_thrust_1s_own_mesh():
    """The pipeline's mesher-independent half, on the gmsh mesh Thrust 1 used: the same specimen.

    This isolates everything but the surface extractor and the mesher (whose output is checked
    geometrically above) from the mesh-to-mesh scatter of log det, which is large.
    """
    reference = specimen.load_beam(5.0, dt=2.0e-2)
    rebuilt = tetmesh.specimen_from_mesh(
        CONFIG, BAR, reference.rest_positions, np.asarray(reference.problem.mesh.tets), tolerance=0.1, dt=2.0e-2)
    np.testing.assert_array_equal(rebuilt.specimen.base_vertices, reference.base_vertices)
    np.testing.assert_array_equal(rebuilt.specimen.moving_vertices, reference.moving_vertices)
    np.testing.assert_allclose(rebuilt.points, reference.rest_positions, atol=1e-12)
    np.testing.assert_allclose(rebuilt.specimen.moving_center, reference.moving_center, atol=1e-12)
    for name, control in optimize.load_controls(optimize.DESIGN_PATH).items():
        ours = optimize.DesignProblem(rebuilt.specimen, duration=2.0).evaluate(control)
        theirs = optimize.DesignProblem(reference, duration=2.0).evaluate(control)
        assert abs(ours.log_det - theirs.log_det) < 1e-5, name
        np.testing.assert_allclose(ours.wrenches, theirs.wrenches, rtol=0, atol=1e-6 * np.abs(theirs.wrenches).max())


@needs_ftetwild
@pytest.mark.cuda
def test_the_bar_through_the_whole_pipeline_agrees_with_thrust_1_within_mesh_scatter():
    """fTetWild's bar against gmsh's at 2.5 mm, on the three committed trajectories.

    Log det differs between Thrust 1's own three meshes by up to 2.35 for one trajectory, and
    fTetWild's output differs run to run, so that is the band. The loaded wrench components are
    held to 20% (measured: 10% at this size, falling with refinement).
    """
    ours = optimize.DesignProblem(
        tetmesh.build_specimen(CONFIG, BAR, edge_length=2.5, dt=2.0e-2).specimen, duration=2.0)
    theirs = optimize.DesignProblem(specimen.load_beam(2.5, dt=2.0e-2), duration=2.0)
    for name, control in optimize.load_controls(optimize.DESIGN_PATH).items():
        a, b = ours.evaluate(control), theirs.evaluate(control)
        assert abs(a.log_det - b.log_det) < 2.35, name
        scale = np.abs(b.wrenches).max(axis=0)
        # Loaded: at least 5% of the largest force, or of that force on a lever of the bar's width.
        # (A symmetric bar pulled straight has no torque at all; what a mesh shows is its asymmetry.)
        force = scale[:3].max()
        loaded = np.concatenate([scale[:3] > 0.05 * force, scale[3:] > 0.05 * force * CONFIG.width])
        assert (np.abs(a.wrenches - b.wrenches).max(axis=0) / scale)[loaded].max() < 0.20, name


@needs_ftetwild
@pytest.mark.cuda
def test_a_perturbed_field_simulates_all_three_trajectories():
    built = tetmesh.build_specimen(CONFIG, perturbed_params(), edge_length=2.5, dt=2.0e-2)
    problem = optimize.DesignProblem(built.specimen, duration=2.0)
    for name, control in optimize.load_controls(optimize.DESIGN_PATH).items():
        scored = problem.evaluate(control)
        assert scored.simulated and np.isfinite(scored.log_det), name
        assert np.all(np.linalg.eigvalsh(scored.information) > 0.0), name


@needs_ftetwild
def test_a_mesh_that_cannot_be_put_on_the_field_is_made_again(monkeypatch):
    """The mesher is not reproducible, and a sliver at the boundary now and then inverts when its
    nodes are put on the level set. ``build_specimen`` asks for another mesh, a limited number of
    times, and passes the error on if none works."""
    real = tetmesh.specimen_from_mesh
    calls = []

    def fails_first(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise tetmesh.MeshProjectionError("putting the boundary on the level set inverted a tetrahedron")
        return real(*args, **kwargs)

    monkeypatch.setattr(tetmesh, "specimen_from_mesh", fails_first)
    built = tetmesh.build_specimen(CONFIG, BAR, edge_length=5.0)
    assert len(calls) == 2 and tetmesh.tet_volumes(built.points, built.tets).min() > 0.0

    def always_fails(*args, **kwargs):
        calls.append(1)
        raise tetmesh.MeshProjectionError("inverted")

    calls.clear()
    monkeypatch.setattr(tetmesh, "specimen_from_mesh", always_fails)
    with pytest.raises(tetmesh.MeshProjectionError):
        tetmesh.build_specimen(CONFIG, BAR, edge_length=5.0)
    assert len(calls) == tetmesh.MESH_ATTEMPTS
