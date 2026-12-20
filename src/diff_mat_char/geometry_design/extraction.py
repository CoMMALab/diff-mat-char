"""The specimen's surface as triangles: dual contouring of the neural field.

Classical dual contouring on a regular grid, with the Hermite data taken from the field itself
and not estimated from samples: where a grid edge crosses the surface is found by root-finding
on the field, and the normal there is the field's gradient. One vertex is placed in every grid
cell the surface passes through, at the point that best lies on all the tangent planes of that
cell's crossings; a cell holding a sharp edge or a corner has crossings with different normals,
so its vertex lands on the edge or the corner. One quad joins the four cells around each
crossing edge.

Forward only. Nothing here is differentiated: the surface it produces is input to a mesher,
and gradients reach the field through the motion of its level set instead (``mesh_motion``).
"""

from __future__ import annotations

import numpy as np

import jax.numpy as jnp

from diff_mat_char.geometry_design import sdf


def _grid_axes(config: sdf.SDFConfig, spacing: float) -> list[np.ndarray]:
    """Node coordinates per axis, covering the envelope with a margin of at least one cell.

    The lattice is offset by half a cell from the bar's symmetry planes and end faces, so for the
    usual spacings no node falls on a face of the bar, where the sign of the field is a coin toss.
    """
    low, high = config.envelope_bounds
    axes = []
    for a, b in zip(low - spacing, high + spacing):
        first = np.floor(a / spacing) + 0.5
        axes.append(spacing * np.arange(first, np.ceil(b / spacing) + 0.5 + 1e-9))
    return axes


def _crossings(config, params, start, end, iterations: int = 48):
    """Points on segments ``start -> end`` (which straddle the surface) where the field is zero."""
    field = lambda p: np.asarray(sdf.phi(config, params, jnp.asarray(p)))  # noqa: E731
    a, b = start.copy(), end.copy()
    inside_a = field(a) <= 0.0
    for _ in range(iterations):  # bisection: robust at the kinks of the box distance
        middle = 0.5 * (a + b)
        same = (field(middle) <= 0.0) == inside_a
        a[same], b[~same] = middle[same], middle[~same]
    return 0.5 * (a + b)


def dual_contour(config: sdf.SDFConfig, params, spacing: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """``(vertices (N, 3), triangles (M, 3))``, outward-wound, of the surface ``phi = 0``."""
    axes = _grid_axes(config, spacing)
    shape = np.array([len(axis) for axis in axes])
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    inside = np.asarray(sdf.phi(config, params, jnp.asarray(nodes.reshape(-1, 3)))).reshape(shape) <= 0.0
    if inside[0].any() or inside[-1].any() or inside[:, 0].any() or inside[:, -1].any() \
            or inside[:, :, 0].any() or inside[:, :, -1].any():
        raise ValueError("the specimen reaches the edge of the sampling grid: it has left its envelope")

    cell_shape = shape - 1
    cell_id = lambda i, j, k: (i * cell_shape[1] + j) * cell_shape[2] + k  # noqa: E731

    entries_cell, entries_point, entries_normal, quads = [], [], [], []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis], upper[axis] = slice(0, -1), slice(1, None)
        changes = inside[tuple(lower)] != inside[tuple(upper)]
        index = np.argwhere(changes)  # node index of each crossing edge's lower end
        if index.size == 0:
            continue
        # The grid margin guarantees every crossing edge has four cells around it.
        start = nodes[index[:, 0], index[:, 1], index[:, 2]]
        end = start.copy()
        end[:, axis] += spacing
        points = _crossings(config, params, start, end)
        normals = np.asarray(sdf.phi_gradient(config, params, jnp.asarray(points)))
        normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)

        around = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):  # counter-clockwise about +axis
            cell = index.copy()
            cell[:, u] += du
            cell[:, v] += dv
            around.append(cell_id(cell[:, 0], cell[:, 1], cell[:, 2]))
            entries_cell.append(around[-1])
            entries_point.append(points)
            entries_normal.append(normals)
        quad = np.stack(around, axis=1)
        # Counter-clockwise about +axis faces +axis: right when the lower end is inside.
        lower_inside = inside[index[:, 0], index[:, 1], index[:, 2]]
        quad[~lower_inside] = quad[~lower_inside][:, ::-1]
        quads.append(quad)

    if not quads:
        raise ValueError("the field has no zero level set inside the sampling grid")
    cells = np.concatenate(entries_cell)
    points = np.concatenate(entries_point)
    normals = np.concatenate(entries_normal)
    quads = np.concatenate(quads)

    # One vertex per active cell: the point nearest every crossing's tangent plane, found
    # relative to the mean crossing so that directions the planes do not constrain stay there.
    active, local = np.unique(cells, return_inverse=True)
    count = np.bincount(local).astype(np.float64)
    mass = np.stack([np.bincount(local, points[:, d]) for d in range(3)], axis=1) / count[:, None]
    offset = np.einsum("ni,ni->n", normals, points - mass[local])
    ata = np.zeros((len(active), 3, 3))
    atb = np.zeros((len(active), 3))
    np.add.at(ata, local, normals[:, :, None] * normals[:, None, :])
    np.add.at(atb, local, normals * offset[:, None])
    values, vectors = np.linalg.eigh(ata)
    # A flat patch constrains one direction, an edge two, a corner three: drop the rest.
    keep = values > 0.01 * values[:, -1:]
    inverse = np.where(keep, 1.0 / np.where(keep, values, 1.0), 0.0)
    vertices = mass + np.einsum("nij,nj,nkj,nk->ni", vectors, inverse, vectors, atb)
    # Never outside its own cell (a near-degenerate system can throw it far).
    i, rest = np.divmod(active, cell_shape[1] * cell_shape[2])
    j, k = np.divmod(rest, cell_shape[2])
    cell_low = np.stack([axes[0][i], axes[1][j], axes[2][k]], axis=1)
    vertices = np.clip(vertices, cell_low, cell_low + spacing)
    # The tangent planes meet on the surface only where it is flat or sharply creased. Where it
    # curves, the vertex sits a little off (0.15 mm on a 2.5 mm grid in the tests): put it on.
    vertices = sdf.project_to_level_set(config, params, vertices)

    quads = np.searchsorted(active, quads)
    triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    return vertices, triangles


def enclosed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Signed volume inside a closed triangle surface; positive when it is wound outward."""
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    return float(np.einsum("ni,ni->", a, np.cross(b, c)) / 6.0)


def open_edges(triangles: np.ndarray) -> int:
    """How many edges are NOT shared by exactly two triangles in opposite directions. 0 = closed."""
    directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    forward = {(int(a), int(b)) for a, b in directed}
    if len(forward) != len(directed):
        return len(directed) - len(forward) + sum((b, a) not in forward for a, b in forward)
    return sum((b, a) not in forward for a, b in forward)
