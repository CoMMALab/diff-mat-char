"""Thrust 2, step 3: moving a mesh with the field at fixed connectivity."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import specimen
from diff_mat_char.geometry_design import mesh_motion, sdf, tetmesh

CONFIG = sdf.SDFConfig()
BAR = sdf.init_params(CONFIG, jax.random.PRNGKey(0))


def _direction(seed=3):
    key = jax.random.PRNGKey(seed)
    return [(jax.random.normal(jax.random.fold_in(key, 2 * i), w.shape),
             jax.random.normal(jax.random.fold_in(key, 2 * i + 1), b.shape)) for i, (w, b) in enumerate(BAR)]


def _add(params, direction, step):
    return [(w + step * dw, b + step * db) for (w, b), (dw, db) in zip(params, direction)]


def _dot(a, b):
    return sum(float(jnp.vdot(w, dw) + jnp.vdot(c, dc)) for (w, c), (dw, dc) in zip(a, b))


@pytest.fixture(scope="module", params=[5.0, 2.5])
def at_the_bar(request):
    """Thrust 1's gmsh mesh of the bar (its boundary is on the bar's surface) and its motion map."""
    beam = specimen.load_beam(request.param)
    points, tets = beam.rest_positions, np.asarray(beam.problem.mesh.tets)
    boundary = np.unique(tetmesh.boundary_triangles(tets))
    return request.param, points, tets, boundary, mesh_motion.MeshMotion(CONFIG, BAR, points, tets, boundary)


@pytest.fixture(scope="module")
def off_the_bar(at_the_bar):
    """The same mesh carried to a field that is not the bar, and a motion map rebuilt there."""
    _, points, tets, boundary, motion = at_the_bar
    direction = _direction()
    scale = 0.25 / np.abs(motion.jvp(BAR, direction)[boundary]).max()  # the boundary moves up to about 0.25 mm
    params = _add(BAR, direction, scale)
    moved = motion.positions(params)
    return params, moved, tets, boundary, mesh_motion.MeshMotion(CONFIG, params, moved, tets, boundary)


def test_the_laplacian_is_the_finite_element_one(at_the_bar):
    _, points, tets, boundary, motion = at_the_bar
    laplacian = mesh_motion.stiffness_laplacian(points, tets)
    assert abs(laplacian - laplacian.T).max() < 1e-12
    assert np.abs(laplacian.sum(axis=1)).max() < 1e-11  # constants are in its null space
    # The energy of the field u = x is the integral of |grad x|^2 = 1: the volume.
    np.testing.assert_allclose(points[:, 0] @ (laplacian @ points[:, 0]), 32000.0, rtol=1e-10)
    # Harmonic extension reproduces any affine field: its Laplacian is zero everywhere.
    affine = points @ np.array([[0.3, -0.1, 0.2], [0.0, 0.4, -0.5], [0.7, 0.1, 0.05]]) + np.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(motion.extend(affine[boundary]), affine[motion.interior], atol=1e-9)
    # extend_transpose is its transpose.
    rng = np.random.default_rng(0)
    u, w = rng.normal(size=(len(boundary), 3)), rng.normal(size=(len(motion.interior), 3))
    np.testing.assert_allclose((motion.extend(u) * w).sum(), (u * motion.extend_transpose(w)).sum(), rtol=1e-10)


def test_at_the_weights_it_was_made_with_the_mesh_does_not_move(at_the_bar):
    _, points, _, _, motion = at_the_bar
    np.testing.assert_allclose(motion.positions(BAR), points, atol=1e-13)


def test_after_a_change_the_boundary_is_on_the_new_level_set_and_the_mounts_have_not_moved(at_the_bar):
    size, points, tets, boundary, motion = at_the_bar
    direction = _direction()
    reference = np.abs(motion.jvp(BAR, direction)[boundary]).max()
    mount = (points[:, 2] <= CONFIG.mount_zone) | (points[:, 2] >= CONFIG.length - CONFIG.mount_zone)
    for travel in (0.05, 0.25, 0.5):  # boundary travel, in mesh sizes
        params = _add(BAR, direction, travel * size / reference)
        moved = motion.positions(params)
        assert float(jnp.abs(sdf.phi(CONFIG, params, jnp.asarray(moved[boundary]))).max()) < 1e-9
        on_mount = np.intersect1d(boundary, np.flatnonzero(mount))
        np.testing.assert_array_equal(moved[on_mount], points[on_mount])  # exactly
        assert np.abs(moved - points)[boundary].max() > 0.02 * size  # and the rest did move


def test_no_tetrahedron_inverts_within_half_a_mesh_size_of_boundary_travel(at_the_bar):
    """The optimizer moves the boundary by at most a quarter of a mesh size per update and remeshes
    before the total reaches half. Within that, on five directions each way, every tet stays
    well-formed. The travel is measured: the field is not linear in its weights, so a step sized
    from the derivative can move the boundary many times further than intended."""
    size, points, tets, boundary, motion = at_the_bar
    original = motion.volumes(points)
    worst, travels = 1.0, []
    for seed in range(5):
        direction = _direction(seed + 10)
        reference = np.abs(motion.jvp(BAR, direction)[boundary]).max()
        for sign in (1.0, -1.0):
            signed = [(sign * w, sign * b) for w, b in direction]
            step, moved = motion.largest_step(BAR, signed, max_travel=0.5 * size,
                                              initial=0.5 * size / reference, shrink=0.8)
            travels.append(motion.travel(moved))
            assert step > 0.0 and travels[-1] <= 0.5 * size
            assert float(jnp.abs(sdf.phi(CONFIG, _add(BAR, signed, step), jnp.asarray(moved[boundary]))).max()) < 1e-6
            worst = min(worst, float((motion.volumes(moved) / original).min()))
    assert min(travels) > 0.3 * size  # the steps really were about half a mesh size
    assert worst > 0.1  # the most squeezed tet keeps more than a tenth of its volume


def test_weights_far_from_where_the_mesh_was_made_are_refused(at_the_bar):
    _, _, _, _, motion = at_the_bar
    with pytest.raises(mesh_motion.MeshMotionError):
        motion.positions(_add(BAR, _direction(), 1.0))  # tens of millimetres: the rays miss or the mesh folds


def test_jvp_matches_finite_differences_off_the_bar(off_the_bar):
    params, _, _, _, motion = off_the_bar
    direction = _direction(seed=7)
    analytic = motion.jvp(params, direction)
    scale = np.abs(analytic).max()
    errors = []
    for eps in (1e-3, 1e-4):
        numeric = (motion.positions(_add(params, direction, eps)) - motion.positions(_add(params, direction, -eps))) / (2 * eps)
        errors.append(np.abs(numeric - analytic).max() / scale)
    assert errors[1] < 1e-6
    assert errors[0] / errors[1] > 30.0  # a central difference: its error falls as eps squared


def test_vjp_is_the_transpose_of_jvp(off_the_bar):
    params, points, _, _, motion = off_the_bar
    direction = _direction(seed=8)
    weights = np.random.default_rng(1).normal(size=points.shape)
    left = float((weights * motion.jvp(params, direction)).sum())
    right = _dot(motion.vjp(params, weights), direction)
    assert abs(left - right) < 1e-9 * abs(left)


def test_at_the_bar_only_the_sharp_edges_have_a_one_sided_derivative(at_the_bar):
    """Every node not driven by a sharp-edge node is differentiable at the bar. On the four long
    edges the inward and outward speeds differ by root two, and jvp is one of the two."""
    _, points, _, boundary, motion = at_the_bar
    direction = _direction()
    analytic = motion.jvp(BAR, direction)
    eps = 1e-5
    forward = (motion.positions(_add(BAR, direction, eps)) - points) / eps
    backward = (points - motion.positions(_add(BAR, direction, -eps))) / eps
    scale = np.abs(analytic).max()
    crease = np.zeros(len(points), dtype=bool)
    crease[boundary[motion.crease]] = True
    smooth = np.setdiff1d(boundary, np.flatnonzero(crease))
    assert np.abs(0.5 * (forward + backward) - analytic)[smooth].max() < 1e-4 * scale
    moving = np.flatnonzero(crease & (np.linalg.norm(analytic, axis=1) > 0.05 * scale))
    assert len(moving) >= 8
    for node in moving:
        one_sided = min(np.abs(forward[node] - analytic[node]).max(), np.abs(backward[node] - analytic[node]).max())
        assert one_sided < 1e-3 * scale
        ratio = np.linalg.norm(forward[node]) / np.linalg.norm(backward[node])
        assert min(abs(ratio - np.sqrt(2.0)), abs(ratio - 1.0 / np.sqrt(2.0))) < 1e-2


def test_the_boundary_velocity_formula_is_the_motion_to_first_order(at_the_bar, off_the_bar):
    """thrust2.md section 4: dX_b = -(grad phi / |grad phi|^2) d phi."""
    # At the weights the mesh was made with, the formula is the boundary rows of jvp (the bar).
    _, points, _, boundary, motion = at_the_bar
    direction = _direction()
    np.testing.assert_allclose(
        motion.boundary_velocity(BAR, direction), motion.jvp(BAR, direction)[boundary],
        atol=1e-12 * np.abs(motion.jvp(BAR, direction)).max())
    # And off the bar, against the motion actually computed: the error falls as the step squared.
    params, moved, _, boundary, motion = off_the_bar
    smooth = ~motion.crease
    velocity = motion.boundary_velocity(params, direction)
    np.testing.assert_allclose(velocity[smooth], motion.jvp(params, direction)[boundary][smooth],
                               atol=1e-10 * np.abs(velocity).max())
    errors = []
    for step in (2e-3, 1e-3):
        actual = motion.positions(_add(params, direction, step))[boundary] - moved[boundary]
        errors.append(np.abs(actual - step * velocity)[smooth].max())
    assert errors[1] < 1e-2 * step * np.abs(velocity).max()  # first order: the remainder is small
    assert 3.0 < errors[0] / errors[1] < 5.0  # and second order in the step


def test_a_mesh_whose_boundary_is_off_the_level_set_is_refused(at_the_bar):
    _, points, tets, boundary, _ = at_the_bar
    shifted = points + np.array([0.01, 0.0, 0.0])
    with pytest.raises(ValueError, match="not on the field's level set"):
        mesh_motion.MeshMotion(CONFIG, BAR, shifted, tets, boundary)


# ---- nodes next to a sharp edge (found in step 7) ------------------------------------------

needs_ftetwild = pytest.mark.skipif(not tetmesh.FTETWILD.exists(), reason="needs the fTetWild binary")


def _near_an_edge(points, reach):
    """Which points are within ``reach`` of a long sharp edge without being on it."""
    q = np.abs(points[:, :2]) - CONFIG.half_extents[:2]
    gap = np.abs(q[:, 0] - q[:, 1])
    return (gap > 1e-7) & (gap < reach) & (q.max(axis=1) < 1e-6)


def _shrunk(amount):
    """The bar's field raised by ``amount`` mm in the free zone: every free face ``amount`` further in."""
    return BAR[:-1] + [(BAR[-1][0], BAR[-1][1] + amount)]


@needs_ftetwild
@pytest.mark.parametrize("params, always_some", [(BAR, False), (_shrunk(1.0), True)], ids=["bar", "shrunk 1 mm"])
def test_free_boundary_nodes_next_to_a_sharp_edge_are_put_on_it(params, always_some):
    """Over several meshes (the mesher is not reproducible): after the snap the only such nodes
    left are those whose move was refused because it would squash a tetrahedron, and those are
    a minority; the boundary is still on the field and no tet is squashed. On the shrunk bar the
    mesher leaves about fifteen such nodes a mesh; on the bar itself about two, sometimes none."""
    edge_length = 5.0
    reach = tetmesh.EDGE_REACH * edge_length
    found = moved = refused = 0
    for _ in range(4):
        built = tetmesh.build_specimen(CONFIG, params, edge_length=edge_length, edge_reach=0.0)
        free = np.setdiff1d(built.boundary_vertices,
                            np.concatenate([built.specimen.base_vertices, built.specimen.moving_vertices]))
        points = built.points.copy()
        before = tetmesh.tet_volumes(points, built.tets)
        found += int(_near_an_edge(points[free], reach).sum())
        made, not_made = tetmesh.snap_to_edges(CONFIG, params, points, built.tets, free, reach)
        assert int(_near_an_edge(points[free], reach).sum()) == not_made
        on_field = np.abs(np.asarray(sdf.phi(CONFIG, params, jnp.asarray(points[built.boundary_vertices]))))
        assert on_field.max() < 1e-8
        assert (tetmesh.tet_volumes(points, built.tets) >= 0.2 * before).all()
        moved, refused = moved + made, refused + not_made
    assert found == moved + refused
    if always_some:
        assert found >= 20 and refused <= 0.1 * found
    else:
        assert refused <= moved


@needs_ftetwild
def test_a_built_mesh_follows_its_faces_inwards_up_to_the_remesh_distance():
    """What failed before the snap: a node a few microns from an edge slides along its own
    face's normal, and once the neighbouring face has moved in past it there is no surface on
    that line. Every face moves in here, by 80% of the distance at which a mesh is remade."""
    edge_length = 5.0
    travel = 0.8 * tetmesh.EDGE_REACH * edge_length
    for _ in range(4):
        built = tetmesh.build_specimen(CONFIG, BAR, edge_length=edge_length)
        motion = mesh_motion.MeshMotion(CONFIG, BAR, built.points, built.tets, built.boundary_vertices)
        for amount in (1e-4, 1e-2, 0.3, travel):
            moved = motion.positions(_shrunk(amount))  # raises if a node cannot follow
            assert motion.travel(moved) <= np.sqrt(2.0) * amount + 1e-9  # edges travel root two further


# ---- the dense boundary Jacobian (used by the geometry optimizer) --------------------------

def test_the_boundary_jacobian_agrees_with_jvp_and_vjp(off_the_bar):
    from jax.flatten_util import ravel_pytree

    params, _, _, _, motion = off_the_bar
    jacobian = motion.boundary_jacobian(params)
    assert jacobian.shape == (3 * len(motion.boundary), ravel_pytree(params)[0].size)
    direction = _direction(11)
    pushed = motion.jvp(params, direction)[motion.boundary]
    np.testing.assert_allclose((jacobian @ np.asarray(ravel_pytree(direction)[0])).reshape(-1, 3), pushed,
                               rtol=1e-9, atol=1e-12)
    cotangent = np.random.default_rng(0).normal(size=motion.points.shape)
    on_boundary = motion.boundary_cotangent(cotangent)
    assert on_boundary.shape == (len(motion.boundary), 3)
    pulled = np.asarray(ravel_pytree(motion.vjp(params, cotangent))[0])
    np.testing.assert_allclose(jacobian.T @ on_boundary.reshape(-1), pulled, rtol=1e-8, atol=1e-10)
