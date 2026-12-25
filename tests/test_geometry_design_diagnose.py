"""Thrust 6, step 1: the diagnostic's deformation gradients of the ten-node element (no simulation)."""

import numpy as np
import pytest

from diff_mat_char.experiment_design import specimen as specimen_module
from diff_mat_char.geometry_design import diagnose


@pytest.fixture(scope="module")
def mesh():
    bar = specimen_module.load_beam(5.0, quadratic=True)
    return np.asarray(bar.problem.mesh.rest_positions), np.asarray(bar.problem.mesh.tets)


def _points():
    from diff_vbd.solver.kinematics import TET10_QUADRATURE_POINTS

    return {"quadrature": TET10_QUADRATURE_POINTS, "nodes": diagnose._node_points()}


def test_a_homogeneous_deformation_reads_the_same_three_ways(mesh):
    rest, tets = mesh
    gradient = np.array([[1.3, 0.2, 0.0], [-0.1, 0.9, 0.15], [0.05, 0.0, 1.1]])
    moved = rest @ gradient.T + np.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(diagnose.corner_gradients(rest, tets, moved), np.broadcast_to(gradient, (len(tets), 3, 3)),
                               atol=1e-11)
    for barycentric in _points().values():
        found = diagnose.deformation_gradients(diagnose.shape_gradients(rest, tets, barycentric), tets, moved)
        np.testing.assert_allclose(found, np.broadcast_to(gradient, found.shape), atol=1e-11)


def test_a_quadratic_displacement_is_differentiated_exactly(mesh):
    """The ten-node element holds a quadratic field exactly, so its gradient at any point is the
    field's; the corner measure sees only the element's mean and is not exact."""
    from diff_vbd.solver.kinematics import tet10_shape_functions

    rest, tets = mesh
    scale = 1.0e-3

    def moved_of(points):
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        return points + scale * np.stack([x * z, y * y - z * x, z * z + x * y], axis=-1)

    def gradient_of(points):
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        zero = np.zeros_like(x)
        rows = np.stack([np.stack([z, zero, x], -1), np.stack([-z, 2 * y, -x], -1), np.stack([y, x, 2 * z], -1)], -2)
        return np.eye(3) + scale * rows

    moved = moved_of(rest)
    worst_corner = 0.0
    for barycentric in _points().values():
        where = np.einsum("qa,tai->tqi", tet10_shape_functions(barycentric), rest[tets])
        found = diagnose.deformation_gradients(diagnose.shape_gradients(rest, tets, barycentric), tets, moved)
        np.testing.assert_allclose(found, gradient_of(where), atol=1e-11)
        corner = diagnose.corner_gradients(rest, tets, moved)[:, None]
        worst_corner = max(worst_corner, float(np.abs(corner - gradient_of(where)).max()))
    assert worst_corner > 1e-4  # the affine corner map is not the quadratic field's gradient


def test_quality_is_one_for_a_regular_tetrahedron_and_small_for_a_sliver():
    regular = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    sliver = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1e-3]])
    tets = np.arange(4)[None]
    assert diagnose.element_quality(regular, tets)[0] == pytest.approx(1.0, abs=1e-12)
    assert diagnose.element_quality(sliver, tets)[0] < 0.01
