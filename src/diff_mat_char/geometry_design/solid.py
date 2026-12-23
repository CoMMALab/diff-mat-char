"""The solid reconstructed from a density field: the only form in which a density design counts.

    density on the background mesh  ->  sampled on a fine grid and smoothed  ->  threshold  ->
    signed distance  ->  closed surface (marching tetrahedra)  ->  fTetWild  ->  a conforming specimen

``reconstruct`` picks the threshold so that the solid has the bar's volume (the threshold is
adjusted, never the tolerance). In the mount zones the solid *is* the bar: the distance field
there is the bar's own, blended into the reconstructed one over ``blend`` mm, and the end faces
are the planes ``z = 0`` and ``z = length``. ``SolidBackend`` then offers what the assessment of
any design needs (``realize`` on a fresh mesh, ``report``), so a reconstructed solid goes through
``optimize_geometry.assess_design`` and ``codesign.compare_shapes`` exactly as a shape design
does. It has no design variables left: nothing here can be optimized, only judged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from diff_mat_char.experiment_design import specimen as specimen_module
from diff_mat_char.geometry_design import constraints, density, extraction, sdf, tetmesh

#: The six tetrahedra of a cube (the same subdivision as the background mesh).
_KUHN = density._KUHN


@dataclass(frozen=True)
class Solid:
    """A solid as a signed distance (mm, negative inside) on a regular grid, with its surface."""

    config: sdf.SDFConfig
    origin: np.ndarray  # (3,) position of grid node (0, 0, 0)
    spacing: float
    phi: np.ndarray  # (nx, ny, nz)
    vertices: np.ndarray  # (V, 3) closed surface, wound outward
    triangles: np.ndarray  # (F, 3)
    threshold: float  # of the smoothed density at which the surface was cut
    variables: int = 0  # design variables of the density field it came from

    @property
    def volume_fraction(self) -> float:
        return extraction.enclosed_volume(self.vertices, self.triangles) / self.config.bar_volume

    def field(self):
        """The signed distance as a JAX function of points ``(..., 3)`` (trilinear on the grid)."""
        import jax.numpy as jnp
        from jax.scipy.ndimage import map_coordinates

        phi, origin, spacing = jnp.asarray(self.phi), jnp.asarray(self.origin), self.spacing

        def value(points):
            points = jnp.asarray(points)
            coordinates = ((points - origin) / spacing).reshape(-1, 3).T
            return map_coordinates(phi, list(coordinates), order=1, mode="nearest").reshape(points.shape[:-1])
        return value


def _grid(mesh: density.Background, rho: np.ndarray, resolution: float, pad: float):
    """The element densities sampled on a fine grid that extends ``pad`` mm beyond the envelope:
    each grid point takes the density of the element it lies in (outside the envelope, of the
    nearest point on its faces)."""
    config = mesh.config
    low, high = config.envelope_bounds
    axes = [np.arange(low[axis] - pad, high[axis] + pad + 0.5 * resolution, resolution) for axis in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    inside = np.clip(points, low + 1e-9, high - 1e-9)
    counts = np.round((high - low) / mesh.spacing).astype(int)
    local = (inside - low) / mesh.spacing
    cell = np.minimum(local.astype(int), counts - 1)
    u, v, w = np.moveaxis(local - cell, -1, 0)
    # Which of the cube's six tetrahedra: the order of the local coordinates (``density._KUHN``).
    tet = np.select([(u >= v) & (v >= w), (v >= u) & (u >= w), (v >= w) & (w >= u), (w >= v) & (v >= u),
                     (w >= u) & (u >= v)], [0, 1, 2, 3, 4], default=5)
    cells = int(np.prod(counts))
    element = tet * cells + (cell[..., 0] * counts[1] + cell[..., 1]) * counts[2] + cell[..., 2]
    return axes, points, np.asarray(rho, dtype=np.float64)[element]


def signed_distance(mesh: density.Background, rho: np.ndarray, threshold: float, *, resolution: float = 1.0,
                    pad: float = 2.5, smooth: float | None = None, blend: float = 5.0):
    """``(origin, phi)``: the solid ``smoothed density > threshold``, cut to the envelope and the two end
    planes, as an estimate of the signed distance (mm, negative inside) on the fine grid; the bar's
    own distance in the mount zones.

    The estimate is first order, ``(threshold - density) / |gradient|``, so its zero set moves
    continuously with the threshold (a binary mask would move it a voxel at a time, and the volume
    could not be matched). ``pad`` puts the grid's nodes half a cell off the planes the solid is
    cut by (the end faces, the bar's faces, the envelope), so no node sits exactly on the surface.

    The element densities are smoothed with a Gaussian of ``smooth`` mm (default 0.3 grid
    spacings of the background mesh: 1.5 mm on the 5 mm grid, where the bar's own field comes
    back with its faces 0.11 mm out; 2.5 mm gives 0.29 mm, 1 mm gives 0.06 mm but leaves more of
    the elements' staircase in a shape that does not follow the grid). A symmetric smoothing leaves a flat interface where it is
    (the bar's faces stay the bar's faces at a threshold of one half) and rounds edges with about
    that radius. Averaging the elements onto the nodes first, which was tried, cut the bar's
    edges back by half an element, and the volume-matching threshold then pushed its faces out
    by 0.6 mm, leaving a shoulder where the reconstructed part met the mount zones.
    """
    from scipy.ndimage import gaussian_filter

    config = mesh.config
    axes, points, values = _grid(mesh, rho, resolution, pad)
    smooth = 0.3 * mesh.spacing if smooth is None else smooth
    if smooth > 0.0:
        values = gaussian_filter(values, smooth / resolution, mode="nearest")
    slope = np.linalg.norm(np.stack(np.gradient(values, resolution), axis=-1), axis=-1)
    # Where the density is flat the estimate saturates at a few grid spacings: far from the surface.
    phi = (threshold - values) / np.maximum(slope, 1.0 / (4.0 * mesh.spacing))
    # The mount zones are the bar's: its lateral distance there, blended in over ``blend`` mm.
    lateral = np.maximum(np.abs(points[..., 0]), np.abs(points[..., 1])) - 0.5 * config.width
    z = points[..., 2]
    into_design = np.minimum(z - config.mount_zone, config.length - config.mount_zone - z)
    weight = np.clip(into_design / blend, 0.0, 1.0)
    weight = weight * weight * (3.0 - 2.0 * weight)
    phi = (1.0 - weight) * lateral + weight * phi
    # Intersections with half-spaces: the envelope's sides and the two end planes.
    half = 0.5 * config.envelope
    phi = np.maximum(phi, np.maximum(np.abs(points[..., 0]), np.abs(points[..., 1])) - half)
    phi = np.maximum(phi, np.maximum(-z, z - config.length))
    return np.array([axis[0] for axis in axes]), phi


def marching_tetrahedra(origin: np.ndarray, spacing: float, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The zero level set of a grid field as a closed triangle surface wound outward (towards
    increasing ``phi``). Every vertex lies on a grid edge and is shared by the triangles around
    it, so the surface is watertight."""
    shape = np.array(phi.shape)
    index = np.arange(phi.size).reshape(phi.shape)
    cells = np.stack(np.meshgrid(*[np.arange(n - 1) for n in shape], indexing="ij"), axis=-1).reshape(-1, 3)
    # Only the cells the surface passes through.
    corner_values = np.stack([phi[cells[:, 0] + i, cells[:, 1] + j, cells[:, 2] + k]
                              for i in (0, 1) for j in (0, 1) for k in (0, 1)], axis=1)
    cut = (corner_values.min(axis=1) < 0.0) & (corner_values.max(axis=1) >= 0.0)
    cells = cells[cut]
    tets = np.concatenate([
        np.stack([index[cells[:, 0] + i, cells[:, 1] + j, cells[:, 2] + k] for i, j, k in tet], axis=1)
        for tet in _KUHN])
    values = phi.reshape(-1)[tets]
    inside = values < 0.0
    count = inside.sum(axis=1)
    node_position = lambda nodes: origin + spacing * np.stack(np.unravel_index(nodes, phi.shape), axis=-1)  # noqa: E731

    corners = []  # per triangle: three (inside node, outside node) pairs
    for k in (1, 3):  # one vertex alone on its side
        chosen = np.flatnonzero(count == k)
        if chosen.size == 0:
            continue
        alone = np.argmax(inside[chosen] if k == 1 else ~inside[chosen], axis=1)
        others = np.stack([(alone + shift) % 4 for shift in (1, 2, 3)], axis=1)
        a = tets[chosen, alone]
        corners.append(np.stack([np.stack([a, tets[chosen, others[:, j]]], axis=1) for j in range(3)], axis=1))
    chosen = np.flatnonzero(count == 2)
    if chosen.size:
        order = np.argsort(~inside[chosen], axis=1, kind="stable")  # the two inside first
        a, b, c, d = (tets[chosen, order[:, j]] for j in range(4))
        pair = lambda p, q: np.stack([p, q], axis=1)  # noqa: E731
        corners.append(np.stack([pair(a, c), pair(a, d), pair(b, d)], axis=1))
        corners.append(np.stack([pair(a, c), pair(b, d), pair(b, c)], axis=1))
    corners = np.concatenate(corners)  # (F, 3, 2)
    edges = np.sort(corners.reshape(-1, 2), axis=1)
    unique, inverse = np.unique(edges, axis=0, return_inverse=True)
    f_low, f_high = phi.reshape(-1)[unique[:, 0]], phi.reshape(-1)[unique[:, 1]]
    fraction = f_low / (f_low - f_high)
    vertices = node_position(unique[:, 0]) + fraction[:, None] * (node_position(unique[:, 1]) - node_position(unique[:, 0]))
    triangles = inverse.reshape(-1, 3)
    # Wind outward: the normal along the field's gradient, estimated from the grid.
    gradient = np.stack(np.gradient(phi, spacing), axis=-1)
    centre = vertices[triangles].mean(axis=1)
    nearest = np.clip(np.round((centre - origin) / spacing).astype(int), 0, shape - 1)
    outward = gradient[nearest[:, 0], nearest[:, 1], nearest[:, 2]]
    normal = np.cross(vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
                      vertices[triangles[:, 2]] - vertices[triangles[:, 0]])
    flip = np.einsum("ni,ni->n", normal, outward) < 0.0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    degenerate = np.linalg.norm(normal, axis=1) < 1e-12
    return vertices, triangles[~degenerate]


def reconstruct(mesh: density.Background, rho: np.ndarray, *, resolution: float = 1.0, volume_tolerance: float = 1e-3,
                **options) -> Solid:
    """The solid of ``rho`` at the threshold that gives it the bar's volume (to ``volume_tolerance``)."""
    rho = np.asarray(rho, dtype=np.float64)

    def at(threshold):
        origin, phi = signed_distance(mesh, rho, threshold, resolution=resolution, **options)
        vertices, triangles = marching_tetrahedra(origin, resolution, phi)
        return Solid(mesh.config, origin, resolution, phi, vertices, triangles, threshold,
                     variables=int(mesh.designable.sum()))

    low, high = 0.02, 0.98  # more material at a low threshold
    best = at(0.5)
    for _ in range(40):
        if abs(best.volume_fraction - 1.0) <= volume_tolerance:
            break
        if best.volume_fraction > 1.0:
            low = best.threshold
        else:
            high = best.threshold
        best = at(0.5 * (low + high))
    return best


def save(path, solid: Solid, control, record: dict | None = None) -> None:
    path = Path(path)
    np.savez_compressed(path, origin=solid.origin, spacing=np.array(solid.spacing), phi=solid.phi,
                        vertices=solid.vertices, triangles=solid.triangles, threshold=np.array(solid.threshold),
                        variables=np.array(solid.variables))
    path.with_suffix(".json").write_text(json.dumps(
        {"backend": SolidBackend.name, "variables": solid.variables, "threshold": solid.threshold,
         "volume_fraction": solid.volume_fraction, "control": np.asarray(control).tolist(), **(record or {})}, indent=1))


def load(path, config: sdf.SDFConfig = sdf.SDFConfig()) -> tuple[Solid, np.ndarray]:
    path = Path(path)
    saved = np.load(path)
    control = np.asarray(json.loads(path.with_suffix(".json").read_text())["control"])
    return Solid(config, saved["origin"], float(saved["spacing"]), saved["phi"], saved["vertices"], saved["triangles"],
                 float(saved["threshold"]), int(saved["variables"])), control


class SolidRealization:
    """One fresh fTetWild mesh of a solid, as a specimen."""

    def __init__(self, specimen, points: np.ndarray, tets: np.ndarray):
        self.specimen = specimen
        self.points = points
        self.tets = tets


class SolidBackend:
    """A reconstructed solid, for assessment only: it has nothing left to vary.

    ``size`` is the number of design variables of the density field it was reconstructed from
    (what was optimized), kept for the tables. The ``design`` argument of every method is ignored.
    """

    name = "topology solid"

    def __init__(self, solid: Solid):
        self.solid = solid
        self.frame = solid.config
        self.size = solid.variables
        self._report: constraints.GeometryReport | None = None

    def bar(self) -> np.ndarray:
        return np.zeros(0)

    def realize(self, design=None, *, edge_length: float, quadratic: bool, dt: float,
                youngs_modulus: float = specimen_module.YOUNGS_MODULUS,
                poisson_ratio: float = specimen_module.POISSON_RATIO) -> SolidRealization:
        solid, config = self.solid, self.frame
        diagonal = float(np.linalg.norm(np.ptp(solid.vertices, axis=0)))
        tolerance = 4.0 * tetmesh.EPSILON * diagonal
        points, tets = tetmesh.tetrahedralize(solid.vertices, solid.triangles, edge_length)
        points = np.array(points, dtype=np.float64)
        boundary = np.unique(tetmesh.boundary_triangles(tets))
        base = boundary[np.abs(points[boundary, 2]) < tolerance]
        moving = boundary[np.abs(points[boundary, 2] - config.length) < tolerance]
        if base.size == 0 or moving.size == 0:
            raise RuntimeError("a mounting face has no nodes: the mesh does not reach z = 0 or z = length")
        points[base, 2], points[moving, 2] = 0.0, config.length
        if tetmesh.tet_volumes(points, tets).min() <= 0.0:
            raise tetmesh.MeshProjectionError("putting the mounting faces on their planes inverted a tetrahedron")
        mu, lam = specimen_module.lame_parameters(youngs_modulus, poisson_ratio)
        specimen = specimen_module.assemble_specimen(points, tets, base, moving, mu=mu, lam=lam, dt=dt,
                                                     quadratic=quadratic)
        return SolidRealization(specimen, points, np.asarray(tets))

    def report(self, design=None) -> constraints.GeometryReport:
        """The mesh-free checks, on the solid's distance field and surface."""
        if self._report is None:
            from scipy.ndimage import label

            solid, config = self.solid, self.frame
            vertices = solid.vertices
            in_mounts = (vertices[:, 2] < config.mount_zone) | (vertices[:, 2] > config.length - config.mount_zone)
            mount_change = float(np.abs(np.asarray(sdf.box_sdf(config, vertices[in_mounts]))).max())
            # The surface is cut from a 1 mm grid, which chamfers the bar's sharp edges by a few
            # hundredths of a millimetre, and the mesher then keeps its boundary within
            # ``tetmesh.EPSILON`` of the bounding box's diagonal (0.09 mm here). A mount surface
            # within that envelope is the bar's as far as any mesh of it can tell.
            envelope = tetmesh.EPSILON * float(np.linalg.norm(np.ptp(vertices, axis=0)))
            margin = float(0.5 * config.envelope - np.abs(vertices[:, :2]).max())
            pieces, count = label(solid.phi < 0.0)
            z = solid.origin[2] + solid.spacing * np.arange(solid.phi.shape[2])
            inside = np.flatnonzero((z > 0.0) & (z < config.length))
            low, high = inside[0], inside[-1]  # the first and last grid layers between the end faces
            joins = bool(np.intersect1d(np.unique(pieces[:, :, low]), np.unique(pieces[:, :, high])).max(initial=0) > 0)
            self._report = constraints.GeometryReport(
                mount_change=mount_change if mount_change > envelope else 0.0,
                envelope_margin=max(margin, 0.0) if margin > -1e-6 else margin,
                volume_fraction=solid.volume_fraction,
                minimum_feature=float(constraints.minimum_feature(solid.field(), config)),
                bodies=int(count), joins_faces=joins, eikonal=0.0)
        return self._report
