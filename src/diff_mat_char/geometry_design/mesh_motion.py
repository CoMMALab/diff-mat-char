"""Moving a tetrahedral mesh with the neural field, at fixed connectivity.

Between remeshing events the mesh keeps its tetrahedra and its nodes move as the field's weights
``theta`` change:

* a **boundary** node slides along a fixed ray, the field's normal at the node when the mesh was
  made, to wherever that ray now meets the zero level set;
* **interior** nodes take the harmonic extension of the boundary nodes' displacements: the
  displacement field with zero Laplacian (on the mesh as it was made) that matches the boundary.

This is the differentiable map ``theta -> nodal rest coordinates`` that carries a gradient from
the simulator back to the field without touching the surface extractor or the mesher. At the
weights the mesh was made with, the boundary derivative is

    dX_b = -(grad phi / |grad phi|^2) (d phi / d theta . d theta)

the minimum-norm motion that keeps the node on the level set (thrust2.md, section 4): the ray
is along the gradient there, so sliding along it is that motion exactly. Away from those weights
the ray is no longer the gradient direction and the two differ at second order.

Where the field does not depend on the weights (the mounting regions, where the mask is zero)
boundary nodes do not move at all, exactly.

**Where it is not differentiable.** The bar has sharp edges, and its distance field is kinked
on the planes bisecting them and on the bar's own surface. A node on a sharp edge is kept on it
(see ``crease``), which makes its motion smooth except at one instant: as the edge passes through
the original bar's surface, going from inside it to outside, its speed changes by a factor of
root two. At exactly the bar, therefore, the derivative at the edge nodes depends on the
direction of the change, and ``jvp`` returns the inward one. Everywhere else, and for every
other node always, the map is smooth.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sparse
from jax.flatten_util import ravel_pytree
from scipy.sparse.linalg import splu

from diff_mat_char.geometry_design import sdf


def stiffness_laplacian(points: np.ndarray, tets: np.ndarray) -> sparse.csr_matrix:
    """The linear finite-element Laplacian of a tet mesh, ``(V, V)``: symmetric, rows sum to zero."""
    corners = points[tets]  # (T, 4, 3)
    edges = corners[:, 1:] - corners[:, :1]  # rows: x1 - x0, x2 - x0, x3 - x0
    inverse = np.linalg.inv(edges)  # columns are the gradients of the hat functions 1..3
    gradients = np.concatenate([-inverse.sum(axis=2, keepdims=True), inverse], axis=2)  # (T, 3, 4)
    volumes = np.abs(np.linalg.det(edges)) / 6.0
    local = volumes[:, None, None] * np.einsum("tia,tib->tab", gradients, gradients)
    rows = np.repeat(tets, 4, axis=1).ravel()
    cols = np.tile(tets, (1, 4)).ravel()
    count = points.shape[0]
    return sparse.coo_matrix((local.ravel(), (rows, cols)), shape=(count, count)).tocsr()


class MeshMotionError(RuntimeError):
    """The mesh could not follow the field to the requested weights; it has to be remade."""


class MeshMotion:
    """The map from field weights to nodal rest coordinates of one mesh, with its derivatives.

    Built at the weights ``params`` the mesh was made with (its boundary nodes are then on the
    level set). ``positions`` evaluates the map, ``jvp`` pushes a change of weights forward to a
    change of every node, and ``vjp`` pulls a gradient with respect to the nodes back to one with
    respect to the weights.
    """

    def __init__(self, config: sdf.SDFConfig, params, points, tets, boundary_vertices, iterations: int = 30):
        self.config = config
        self.points = np.array(points, dtype=np.float64)
        self.tets = np.asarray(tets)
        self.boundary = np.asarray(boundary_vertices)
        count = self.points.shape[0]
        mask = np.ones(count, dtype=bool)
        mask[self.boundary] = False
        self.interior = np.flatnonzero(mask)

        start = jnp.asarray(self.points[self.boundary])
        gradient = np.asarray(sdf.phi_gradient(config, params, start))
        rays = gradient / np.linalg.norm(gradient, axis=1, keepdims=True)
        # Nodes on a crease. The bar's distance field has a kink on the planes that bisect its
        # edges, and the residual cannot remove it, so wherever the specimen's surface crosses
        # such a plane it has a sharp edge there. A node on one must stay on it: its ray is
        # kept inside the bisecting plane. (Otherwise the ray crosses the kink and the node's
        # position is not differentiable in the weights.)
        q = np.abs(self.points[self.boundary] - config.center) - config.half_extents
        sign = np.sign(self.points[self.boundary] - config.center)
        order = np.argsort(q, axis=1)
        first, second = order[:, 2], order[:, 1]
        rows = np.arange(len(q))
        self.crease = np.abs(q[rows, first] - q[rows, second]) < 1.0e-7
        across = np.zeros_like(rays)
        across[rows, first] = sign[rows, first]
        across[rows, second] = -sign[rows, second]
        across /= np.sqrt(2.0)
        in_plane = rays - np.sum(rays * across, axis=1, keepdims=True) * across
        rays = np.where(self.crease[:, None], in_plane / np.linalg.norm(in_plane, axis=1, keepdims=True), rays)
        self._start = start
        self._rays = jnp.asarray(rays)
        residual = float(jnp.abs(sdf.phi(config, params, start)).max())
        if residual > 1.0e-6:
            raise ValueError(f"the mesh's boundary is not on the field's level set (off by {residual:.2e})")

        laplacian = stiffness_laplacian(self.points, self.tets)
        self._interior_solve = splu(laplacian[self.interior][:, self.interior].tocsc())
        self._coupling = laplacian[self.interior][:, self.boundary].tocsr()

        def along_ray(params_, distance):
            return sdf.phi(config, params_, self._start + distance[:, None] * self._rays)

        def slide(params_):
            """Distance along each ray to the level set of ``params_``; differentiable in the weights."""
            def step(distance):
                value, slope = jax.jvp(lambda d: along_ray(params_, d), (distance,), (jnp.ones_like(distance),))
                return value, slope

            distance = jnp.zeros(self._start.shape[0])
            for _ in range(iterations):
                value, slope = step(distance)
                distance = distance - value / slope
            # The root is found; one more Newton step with the iterate and slope held constant
            # gives it the derivative the implicit function theorem says it has,
            # d distance = -(d phi / d theta) / slope, without differentiating the iteration.
            distance = jax.lax.stop_gradient(distance)
            _, slope = step(distance)
            return distance - along_ray(params_, distance) / jax.lax.stop_gradient(slope)

        self._slide = jax.jit(slide)
        self._boundary_positions = jax.jit(lambda p: self._start + slide(p)[:, None] * self._rays)

    # -- pieces -------------------------------------------------------------------------

    def boundary_positions(self, params):
        """Boundary nodes at ``params``, ``(B, 3)``, as a JAX array differentiable in the weights."""
        return self._boundary_positions(params)

    def extend(self, boundary_displacement: np.ndarray) -> np.ndarray:
        """Harmonic extension: interior displacements ``(I, 3)`` from boundary ones ``(B, 3)``. Linear."""
        return -self._interior_solve.solve(self._coupling @ np.asarray(boundary_displacement, dtype=np.float64))

    def extend_transpose(self, interior_cotangent: np.ndarray) -> np.ndarray:
        """The transpose of ``extend``: ``(I, 3)`` to ``(B, 3)``. The interior block is symmetric."""
        return -self._coupling.T @ self._interior_solve.solve(np.asarray(interior_cotangent, dtype=np.float64))

    def _assemble(self, boundary_part: np.ndarray, base: np.ndarray | None) -> np.ndarray:
        out = np.zeros_like(self.points) if base is None else base.copy()
        out[self.boundary] += boundary_part
        out[self.interior] += self.extend(boundary_part)
        return out

    # -- the map and its derivatives ----------------------------------------------------

    def positions(self, params, check: bool = True) -> np.ndarray:
        """Nodal rest coordinates ``(V, 3)`` at ``params``.

        With ``check`` (the default) raises ``MeshMotionError`` when the mesh cannot follow the
        field: a boundary ray that did not reach the level set, or an inverted tetrahedron.
        Either means the weights have moved too far from where the mesh was made: remesh.
        """
        boundary = self.boundary_positions(params)
        moved = self._assemble(np.asarray(boundary - self._start), self.points)
        if check:
            off = float(jnp.abs(sdf.phi(self.config, params, boundary)).max())
            if not off < 1.0e-6:
                raise MeshMotionError(f"a boundary node did not reach the level set (phi = {off:.2e} there)")
            smallest = float(self.volumes(moved).min())
            if smallest <= 0.0:
                raise MeshMotionError(f"a tetrahedron inverted (volume {smallest:.3e} mm^3)")
        return moved

    def largest_step(self, params, direction, max_travel: float, initial: float = 1.0,
                     shrink: float = 0.5, attempts: int = 40) -> tuple[float, np.ndarray]:
        """The largest tried step ``a`` along ``direction`` that the mesh can follow: ``(a, positions)``.

        Starting from ``initial`` and shrinking, the first ``a`` for which the mesh at
        ``params + a * direction`` is valid (see ``positions``) and no boundary node has travelled
        more than ``max_travel`` mm from where the mesh was made. The field is not linear in its
        weights, so the travel has to be measured, not predicted from the derivative.
        """
        step = initial
        for _ in range(attempts):
            trial = [(w + step * dw, b + step * db) for (w, b), (dw, db) in zip(params, direction)]
            try:
                moved = self.positions(trial)
            except MeshMotionError:
                moved = None
            if moved is not None and self.travel(moved) <= max_travel:
                return step, moved
            step *= shrink
        raise MeshMotionError("no step along this direction keeps the mesh valid")

    def travel(self, points: np.ndarray) -> float:
        """Largest distance of a boundary node at ``points`` from where the mesh was made, mm."""
        return float(np.linalg.norm(points[self.boundary] - self.points[self.boundary], axis=1).max())

    def volumes(self, points: np.ndarray) -> np.ndarray:
        """Signed volume of every tet with its nodes at ``points``."""
        a, b, c, d = (points[self.tets[:, i]] for i in range(4))
        return np.einsum("ni,ni->n", np.cross(b - a, c - a), d - a) / 6.0

    def jvp(self, params, tangent) -> np.ndarray:
        """Change of every node, ``(V, 3)``, for a change ``tangent`` of the weights (same structure)."""
        _, d_boundary = jax.jvp(self._boundary_positions, (params,), (tangent,))
        return self._assemble(np.asarray(d_boundary), None)

    def vjp(self, params, cotangent):
        """Gradient with respect to the weights from one with respect to the nodes, ``(V, 3)``."""
        cotangent = np.asarray(cotangent, dtype=np.float64)
        on_boundary = cotangent[self.boundary] + self.extend_transpose(cotangent[self.interior])
        _, pull = jax.vjp(self._boundary_positions, params)
        return pull(jnp.asarray(on_boundary))[0]

    def boundary_jacobian(self, params) -> np.ndarray:
        """``d boundary positions / d weights`` as a dense matrix, ``(3 B, P)``, with the weights
        flattened by ``jax.flatten_util.ravel_pytree``. For steps measured in boundary motion."""
        flat, unravel = ravel_pytree(params)
        jacobian = jax.jacfwd(lambda t: self._boundary_positions(unravel(t)).reshape(-1))(flat)
        return np.asarray(jacobian)

    def boundary_cotangent(self, cotangent) -> np.ndarray:
        """A gradient with respect to all nodes ``(V, 3)`` as one with respect to the boundary
        nodes alone ``(B, 3)``: the interior follows the boundary by the harmonic extension."""
        cotangent = np.asarray(cotangent, dtype=np.float64)
        return cotangent[self.boundary] + self.extend_transpose(cotangent[self.interior])

    def boundary_velocity(self, params, tangent) -> np.ndarray:
        """The minimum-norm boundary motion of thrust2.md, ``-(grad phi / |grad phi|^2) d phi``, ``(B, 3)``.

        Evaluated at the boundary nodes as they are at ``params``. Equal to the boundary rows of
        ``jvp`` at the weights the mesh was made with, except at crease nodes (``self.crease``),
        where the surface has no single normal and the node is held on the crease instead. Kept
        as the independent statement to check against, and as what a mesh-free backend would use.
        """
        nodes = self.boundary_positions(params)
        _, d_phi = jax.jvp(lambda p: sdf.phi(self.config, p, nodes), (params,), (tangent,))
        gradient = sdf.phi_gradient(self.config, params, nodes)
        return np.asarray(-(d_phi / jnp.sum(gradient * gradient, axis=1))[:, None] * gradient)
