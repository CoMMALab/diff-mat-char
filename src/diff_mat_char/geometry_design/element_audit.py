"""Audit of the ten-node element outside the solver (Thrust 6, step 2).

Small static problems solved in float64 by minimizing the element energy directly, with the
solver's own energy density and either its 4-point rule or a 32-point rule (the 4-point rule
in each of the eight sub-tetrahedra of a regular refinement). Nothing here touches diff-vbd.

Three things:

- ``free_surface_threshold``: a block with a free top surface under plane-strain compression;
  the stretch at which its homogeneous state stops being a minimum of the discrete energy.
  This is the surface instability of a compressed free surface, and it is why a specimen
  compressed too far at a free surface has a response that depends on the mesh.
- ``held_cube``: twelve elements around a centre node with the whole boundary held on a
  homogeneous compression; searched from random starts, it has no other equilibrium.
- ``resolve_patch``: cut a patch out of a saved rollout (``diagnose``), hold its outer nodes
  where the rollout put them and minimize over the rest, with either rule.

    uv run python -m diff_mat_char.geometry_design.element_audit --threshold 2 4 6
"""

from __future__ import annotations

import argparse
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.sparse.linalg import LinearOperator, eigsh

from diff_mat_char.geometry_design import diagnose

YOUNG, POISSON = 1.31, 0.45  # MPa, -: the specimen's material


def lame(young: float = YOUNG, poisson: float = POISSON) -> tuple[float, float]:
    return young / (2.0 * (1.0 + poisson)), young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))


def energy_density(f, mu: float, lam: float):
    """The solver's stable neo-Hookean energy density for ``f`` of shape ``(..., 3, 3)``.

    Written out here so that it broadcasts; ``tests/test_geometry_design_element_audit.py``
    checks it against ``diff_vbd.solver.materials.stable_neo_hookean_energy_density``.
    """
    mu_, lam_ = (4.0 / 3.0) * mu, lam + (5.0 / 6.0) * mu
    alpha = 1.0 + 0.75 * mu_ / lam_
    ic_minus_3 = jnp.sum(f * f, axis=(-2, -1)) - 3.0
    j = jnp.linalg.det(f)
    return 0.5 * mu_ * (ic_minus_3 - jnp.log1p(ic_minus_3 / 4.0)) + 0.5 * lam_ * (j - 1.0) * (j + 1.0 - 2.0 * alpha)


def rule_points(points: int) -> np.ndarray:
    """Barycentric points of a rule with equal weights: 4 (the solver's) or 32 (composite)."""
    from diff_vbd.solver.kinematics import TET10_QUADRATURE_POINTS

    four = np.asarray(TET10_QUADRATURE_POINTS)
    if points == 4:
        return four
    if points != 32:
        raise ValueError("rules: 4 or 32 points")
    c = np.eye(4)

    def m(a, b):
        return 0.5 * (c[a] + c[b])

    # Regular refinement: four corner sub-tetrahedra and four from the inner octahedron, of equal volume.
    subs = [(c[0], m(0, 1), m(0, 2), m(0, 3)), (c[1], m(0, 1), m(1, 2), m(1, 3)),
            (c[2], m(0, 2), m(1, 2), m(2, 3)), (c[3], m(0, 3), m(1, 3), m(2, 3)),
            (m(0, 1), m(0, 2), m(0, 3), m(1, 3)), (m(0, 1), m(0, 2), m(1, 2), m(1, 3)),
            (m(0, 2), m(0, 3), m(1, 3), m(2, 3)), (m(0, 2), m(1, 2), m(1, 3), m(2, 3))]
    return np.concatenate([four @ np.stack(sub) for sub in subs])


def quadratic(points: np.ndarray, tets4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ten-node elements from four-node ones: mid-edge nodes added in the solver's order."""
    from diff_vbd.solver.kinematics import TET10_EDGES

    tets4 = np.array(tets4)
    volume = np.linalg.det(points[tets4[:, 1:]] - points[tets4[:, :1]])
    tets4[volume < 0] = tets4[volume < 0][:, [1, 0, 2, 3]]
    edges: dict[tuple[int, int], int] = {}
    rest = list(points)
    rows = []
    for tet in tets4:
        row = list(tet)
        for a, b in TET10_EDGES:
            key = (min(tet[a], tet[b]), max(tet[a], tet[b]))
            if key not in edges:
                edges[key] = len(rest)
                rest.append(0.5 * (points[key[0]] + points[key[1]]))
            row.append(edges[key])
        rows.append(row)
    return np.array(rest), np.array(rows)


def box(nx: int, ny: int, nz: int, size: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """A box of ten-node elements, each cube split into six."""

    def node(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    points = np.array([(size[0] * i / nx, size[1] * j / ny, size[2] * k / nz)
                       for i in range(nx + 1) for j in range(ny + 1) for k in range(nz + 1)])
    tets = []
    for i, j, k in itertools.product(range(nx), range(ny), range(nz)):
        for order in itertools.permutations(range(3)):
            at = [i, j, k]
            row = [node(*at)]
            for axis in order:
                at[axis] += 1
                row.append(node(*at))
            tets.append(row)
    return quadratic(points, np.array(tets))


class Body:
    """The elastic energy of a ten-node mesh over a set of free degrees of freedom."""

    def __init__(self, rest: np.ndarray, tets: np.ndarray, free: np.ndarray, *, young: float = YOUNG,
                 poisson: float = POISSON):
        self.rest, self.tets = np.asarray(rest, dtype=float), np.asarray(tets)
        self.free = np.asarray(free)  # indices into the flattened (V * 3) coordinates
        mu, lam = lame(young, poisson)
        volume = jnp.asarray(np.abs(np.linalg.det(self.rest[self.tets[:, 1:4]] - self.rest[self.tets[:, :1]])) / 6.0)
        tets_, free_ = jnp.asarray(self.tets), jnp.asarray(self.free)
        self._at_nodes = diagnose.shape_gradients(self.rest, self.tets, diagnose._node_points())
        self._value_and_grad, self._energy = {}, {}
        for points in (4, 32):
            gradients = jnp.asarray(diagnose.shape_gradients(self.rest, self.tets, rule_points(points)))

            def energy(free_values, base, gradients=gradients):
                x = base.ravel().at[free_].set(free_values).reshape(-1, 3)
                f = jnp.einsum("tai,tqaj->tqij", x[tets_], gradients)
                return jnp.sum(energy_density(f, mu, lam).mean(axis=1) * volume)

            self._energy[points] = jax.jit(energy)
            self._value_and_grad[points] = jax.jit(jax.value_and_grad(energy))
        gradient = jax.grad(self._energy[4])
        self._hvp = jax.jit(lambda u, base, v: jax.jvp(lambda w: gradient(w, base), (u,), (v,))[1])

    def energy(self, positions: np.ndarray, points: int = 4) -> float:
        base = jnp.asarray(positions, dtype=float)
        return float(self._energy[points](base.ravel()[jnp.asarray(self.free)], base))

    def smallest_eigenvalue(self, positions: np.ndarray) -> tuple[float, np.ndarray]:
        """Of the 4-point energy Hessian over the free degrees of freedom, with its vector."""
        base = jnp.asarray(positions, dtype=float)
        u = base.ravel()[jnp.asarray(self.free)]
        operator = LinearOperator((self.free.size, self.free.size), dtype=float,
                                  matvec=lambda v: np.asarray(self._hvp(u, base, jnp.asarray(np.ravel(v)))))
        values, vectors = eigsh(operator, k=1, which="SA", tol=1e-8, maxiter=20000)
        return float(values[0]), vectors[:, 0]

    def minimize(self, start: np.ndarray, points: int = 4, *, iterations: int = 30000):
        """Minimize over the free degrees of freedom from ``start`` (the rest stay as given)."""
        base = jnp.asarray(start, dtype=float)
        value_and_grad = self._value_and_grad[points]

        def objective(u):
            value, gradient = value_and_grad(jnp.asarray(u), base)
            return float(value), np.asarray(gradient, dtype=float)

        found = minimize(objective, np.asarray(start, dtype=float).ravel()[self.free], jac=True, method="L-BFGS-B",
                         options=dict(maxiter=iterations, maxfun=2 * iterations, ftol=1e-16, gtol=1e-10, maxcor=50))
        out = np.array(start, dtype=float).ravel()
        out[self.free] = found.x
        return out.reshape(-1, 3), found

    def node_determinants(self, positions: np.ndarray) -> np.ndarray:
        """``det F`` at the ten nodes of every element: ``(T, 10)``."""
        return np.linalg.det(diagnose.deformation_gradients(self._at_nodes, self.tets, np.asarray(positions, dtype=float)))


def _lateral(stretch: float, young: float, poisson: float) -> float:
    """The free stretch in z under plane strain in y and ``stretch`` in x (zero stress in z)."""
    mu, lam = lame(young, poisson)
    return minimize_scalar(lambda a: float(energy_density(jnp.diag(jnp.array([stretch, 1.0, a])), mu, lam)),
                           bounds=(0.5, 8.0), method="bounded", options=dict(xatol=1e-13)).x


def free_surface_block(n: int, *, young: float = YOUNG, poisson: float = POISSON) -> Body:
    """A block 2 x 1 with ``n`` elements through its height: ends held in x, bottom in z, plane strain in y."""
    length, height = 2.0, 1.0
    rest, tets = box(2 * n, 1, n, (length, length / (2 * n), height))
    held = np.zeros(rest.shape, dtype=bool)
    held[(rest[:, 0] < 1e-9) | (rest[:, 0] > length - 1e-9), 0] = True
    held[:, 1] = True
    held[rest[:, 2] < 1e-9, 2] = True
    return Body(rest, tets, np.where(~held.ravel())[0], young=young, poisson=poisson)


def homogeneous(body: Body, stretch: float, *, young: float = YOUNG, poisson: float = POISSON) -> np.ndarray:
    return body.rest * np.array([stretch, 1.0, _lateral(stretch, young, poisson)])


def free_surface_threshold(n: int, *, low: float = 0.4, high: float = 0.7, young: float = YOUNG,
                           poisson: float = POISSON) -> float:
    """The stretch below which the homogeneous state of ``free_surface_block(n)`` is not a minimum."""
    body = free_surface_block(n, young=young, poisson=poisson)

    def smallest(stretch):
        return body.smallest_eigenvalue(homogeneous(body, stretch, young=young, poisson=poisson))[0]

    return float(brentq(smallest, low, high, xtol=1e-4))


def held_cube(stretch: float, points: int, *, starts: int = 10, amplitude: float = 0.5, seed: int = 0) -> dict:
    """Twelve elements around a centre node, boundary on a homogeneous plane-strain compression."""
    corners = np.array(list(itertools.product((-1, 1), repeat=3)) + [(0, 0, 0)], dtype=float)
    index = {tuple(v): i for i, v in enumerate(corners[:8].astype(int))}
    tets = []
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        for side in (-1, 1):
            def at(u, w):
                p = [0, 0, 0]
                p[axis], p[others[0]], p[others[1]] = side, u, w
                return index[tuple(p)]
            tets += [(at(-1, -1), at(1, -1), at(1, 1), 8), (at(-1, -1), at(1, 1), at(-1, 1), 8)]
    rest, tets10 = quadratic(corners, np.array(tets))
    inside = np.abs(rest).max(axis=1) < 1.0 - 1e-9
    free = np.where(np.repeat(inside, 3))[0]
    body = Body(rest, tets10, free)
    f = np.array([_lateral(stretch, YOUNG, POISSON), 1.0, stretch])
    state = rest * f
    rng = np.random.default_rng(seed)
    reference = body.energy(state, points)
    away = inverted = 0
    lowest = np.inf
    for _ in range(starts):
        start = state.copy()
        start[inside] += amplitude * rng.normal(size=(int(inside.sum()), 3)) * f
        found, result = body.minimize(start, points)
        away += bool(np.abs(found - state).max() > 1e-4)
        inverted += bool(body.node_determinants(found).min() < 0.0)
        lowest = min(lowest, float(result.fun))
    return {"away": away, "inverted": inverted, "lowest_over_homogeneous": lowest / reference, "starts": starts}


def resolve_patch(rest: np.ndarray, tets: np.ndarray, boundary: np.ndarray, start: np.ndarray, centre, radius: float,
                  points: int) -> dict:
    """Minimize the energy of the elements within ``radius`` of ``centre``, outer nodes held at ``boundary``.

    ``boundary`` and ``start`` are whole-mesh configurations ``(V, 3)``: nodes shared with
    elements outside the patch are held at ``boundary``; the others start from ``start``.
    """
    centroids = rest[tets[:, :4]].mean(axis=1)
    inside = np.linalg.norm(centroids - np.asarray(centre, dtype=float), axis=1) < radius
    patch = tets[inside]
    nodes, inverse = np.unique(patch, return_inverse=True)
    local = inverse.reshape(patch.shape)
    free_nodes = ~np.isin(nodes, np.unique(tets[~inside]))
    body = Body(rest[nodes], local, np.where(np.repeat(free_nodes, 3))[0])
    begin = np.asarray(boundary, dtype=float)[nodes].copy()
    begin[free_nodes] = np.asarray(start, dtype=float)[nodes][free_nodes]
    found, result = body.minimize(begin, points)
    determinants = body.node_determinants(found)
    return {"elements": int(inside.sum()), "free_nodes": int(free_nodes.sum()), "nodes": nodes, "positions": found,
            "min_node_det": float(determinants.min()), "inverted": int((determinants.min(axis=1) < 0).sum()),
            "energy_4": body.energy(found, 4), "energy_32": body.energy(found, 32),
            "gradient": float(np.abs(result.jac).max()),
            "moved": float(np.abs(found - np.asarray(boundary, dtype=float)[nodes]).max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=int, nargs="+", help="elements through the height of the free-surface block")
    parser.add_argument("--cube", type=float, nargs="+", help="stretches for the held cube")
    parser.add_argument("--patch", help="a mesh file saved by diagnose")
    parser.add_argument("--centre", type=float, nargs=3, default=(-8.5, 9.3, 69.7))
    parser.add_argument("--radius", type=float, default=7.0)
    parser.add_argument("--step", type=int, default=-1, help="saved configuration whose positions hold the patch's boundary")
    parser.add_argument("--start-step", type=int, default=None, help="saved configuration to start the free nodes from")
    args = parser.parse_args()
    for n in args.threshold or []:
        print(f"free-surface block, {n} through the height: critical stretch {free_surface_threshold(n):.4f}", flush=True)
    for stretch in args.cube or []:
        for points in (4, 32):
            print(f"held cube, stretch {stretch:g}, {points}-point rule: {held_cube(stretch, points)}", flush=True)
    if args.patch:
        saved = np.load(args.patch)
        boundary = saved["positions"][args.step].astype(float)
        start = boundary if args.start_step is None else saved["positions"][args.start_step].astype(float)
        for points in (4, 32):
            found = resolve_patch(saved["rest"], saved["tets"], boundary, start, args.centre, args.radius, points)
            print(f"{points}-point rule: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in found.items() if k not in ("nodes", "positions")),
                  flush=True)


if __name__ == "__main__":
    main()
