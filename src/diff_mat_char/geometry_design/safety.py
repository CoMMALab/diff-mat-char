"""Mechanical safety measures that converge under mesh refinement, the same for every design.

The pointwise largest stretch (``constraints.max_principal_stretch``) is singular at the rim of
a bonded face: over all tets it grows without bound as the mesh is refined, which is why
Thrust 2 applied it to the designable part only and left the mounting zones without a limit.
Two measures here replace that exemption. Both average over a fixed length ``RADIUS`` before
taking a maximum, so an integrable singularity contributes a finite, mesh-independent amount:

* **nonlocal stretch**: the deformation gradient averaged (by rest volume) over the ball of
  radius ``RADIUS`` around each element's centroid; the largest principal stretch of that
  average, over every element (mounting zones included) and every step.
* **interface traction**: on each bonded face, the traction the fixture exerts on the
  specimen, averaged around each face node with a cone weight of radius ``RADIUS``; its
  largest normal part pulling the specimen off the fixture (*peel*), its largest tangential
  part (*shear*) and its largest magnitude, in MPa. It is built from the nodal reaction
  forces ``f_a = dE/dx_a`` of the held nodes: by virtual work ``sum_a w(x_a) f_a`` is exactly
  the integral of the traction against the mesh's interpolant of ``w``, on every mesh, so
  the average is ``sum_a w_a f_a / sum_a w_a A_a`` with ``A_a`` the integral of node ``a``'s
  shape function over the face. (A first version took the stress of the elements behind the
  face at their mean deformation gradient; under refinement it moved by two to three times
  its mesh noise and not monotonically.)

``RADIUS`` is a property of the material and the bond, not of the mesh: the length over which
failure is judged. It has to be resolved by the mesh: with 2 mm, smaller than every mesh but
the finest, the averages covered one element and followed the element size. Its value and
the limits are assumptions (``docs/thrust4-progress.md``).

An element's deformation gradient here is its volume mean. On a ten-node tet that is exact
and involves the mid-edge nodes only: the mean gradient of a corner shape function is zero and
that of the mid-edge function between corners ``i`` and ``j`` is ``grad lambda_i + grad
lambda_j``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from diff_vbd.solver.kinematics import TET10_EDGES
from diff_vbd.solver.potential import elastic_potential

#: Length over which stretch and traction are averaged, mm. An assumption: a quarter of the
#: bar's width, twice the working mesh size (2.5 mm), which resolves it.
RADIUS = 5.0
#: How the traction is computed, as recorded with each row of the refinement study (the
#: committed record also holds the superseded "element stress" rows, at 2 and 5 mm radius).
TRACTION_FROM = "nodal reactions"


@dataclass(frozen=True)
class Safety:
    """One specimen under one trajectory: the largest values over all steps."""

    stretch: float  # nonlocal largest principal stretch, everywhere
    peel: float  # MPa: largest averaged normal traction pulling off either fixture
    shear: float  # MPa: largest averaged tangential traction on either bonded face
    traction: float  # MPa: largest averaged traction magnitude on either bonded face
    radius: float = RADIUS
    #: Nonlocal smallest principal stretch, everywhere (1 at rest): the compression (Thrust 6).
    compression: float = 1.0

    def record(self) -> dict:
        return {"stretch": self.stretch, "peel": self.peel, "shear": self.shear, "traction": self.traction,
                "radius": self.radius, "compression": self.compression}


@jax.jit
def _reaction_forces(material, tets, rest, positions):
    """``dE/dx``: the elastic force on every node (at a held node, what the fixture supplies)."""
    return jax.grad(lambda x: elastic_potential(material, tets, rest, x))(positions)


def limit_usage(found: Safety, limits) -> np.ndarray:
    """``(nonlocal stretch, peel, shear)`` of ``found`` as fractions of ``limits`` (a
    ``constraints.Limits``). The stretch is 1 at rest: its excess over 1 is what is measured."""
    return np.array([(found.stretch - 1.0) / (limits.max_nonlocal_stretch - 1.0),
                     found.peel / limits.max_peel, found.shear / limits.max_shear])


def compression_usage(found: Safety, limits) -> float:
    """The compression of ``found`` as a fraction of its limit: 0 at rest, 1 at the limit; 0 when there is none."""
    floor = limits.min_nonlocal_compression
    return (1.0 - found.compression) / (1.0 - floor) if floor > 0.0 else 0.0


#: The three measures, in ``limit_usage`` order.
NAMES = ("nonlocal stretch", "peel", "shear")


# ---- element quantities ---------------------------------------------------------------------

def _barycentric_gradients(rest_corners: np.ndarray) -> np.ndarray:
    """``grad lambda_a`` of each element, ``(T, 4, 3)``."""
    edges = np.swapaxes(rest_corners[:, 1:] - rest_corners[:, :1], 1, 2)  # columns are edge vectors
    inverse = np.linalg.inv(edges)  # rows are grad lambda_1..3
    return np.concatenate([-inverse.sum(axis=1, keepdims=True), inverse], axis=1)


def mean_gradient_weights(rest: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """``(T, n, 3)``: the vectors ``g_a`` with element-mean ``F = sum_a x_a g_a^T``, for the
    element's ``n`` nodes (4 or 10)."""
    tets = np.asarray(tets)
    gradients = _barycentric_gradients(np.asarray(rest)[tets[:, :4]])
    if tets.shape[1] == 4:
        return gradients
    weights = np.zeros((tets.shape[0], 10, 3))
    for column, (i, j) in enumerate(TET10_EDGES):
        weights[:, 4 + column] = gradients[:, i] + gradients[:, j]
    return weights


def mean_deformation_gradients(weights: np.ndarray, tets: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Element-mean deformation gradients ``(T, 3, 3)`` of one configuration ``(V, 3)``."""
    return np.einsum("tai,taj->tij", np.asarray(positions)[tets], weights)


def element_volumes(rest: np.ndarray, tets: np.ndarray) -> np.ndarray:
    corners = np.asarray(rest)[np.asarray(tets)[:, :4]]
    return np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0


def averaging_operator(points: np.ndarray, measures: np.ndarray, radius: float) -> sparse.csr_matrix:
    """Row ``i`` averages over the points within ``radius`` of point ``i``, weighted by
    ``measures`` (volumes or areas): rows sum to one."""
    tree = cKDTree(points)
    pairs = tree.query_pairs(radius, output_type="ndarray")
    count = len(points)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(count)])
    columns = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(count)])
    matrix = sparse.csr_matrix((measures[columns], (rows, columns)), shape=(count, count))
    return sparse.diags(1.0 / np.asarray(matrix.sum(axis=1)).ravel()) @ matrix


# ---- the two measures -----------------------------------------------------------------------

class SafetyMeasures:
    """The averaging operators of one mesh, reusable over configurations."""

    def __init__(self, specimen, radius: float = RADIUS):
        problem = specimen.problem
        self.radius = radius
        self.rest = np.asarray(problem.mesh.rest_positions)
        self.tets = np.asarray(problem.mesh.tets)
        self.weights = mean_gradient_weights(self.rest, self.tets)
        corners = self.rest[self.tets[:, :4]]
        self.volume_average = averaging_operator(corners.mean(axis=1), element_volumes(self.rest, self.tets), radius)
        # One compiled function for every mesh of a given size: the rest positions are an
        # argument, so a mesh that only moved (a shape optimizer's trials) does not recompile.
        material, tets, rest = problem.material, jnp.asarray(self.tets), jnp.asarray(self.rest)
        self._forces = lambda positions: _reaction_forces(material, tets, rest, positions)
        self.faces = [self._face(nodes) for nodes in (specimen.base_vertices, specimen.moving_vertices)]

    def _face(self, held: np.ndarray):
        """A bonded face: its nodes that carry area, their shape-function areas, the outward
        normal and the cone-weight matrix between them."""
        held = np.asarray(held)
        corner_tets = self.tets[:, :4]
        on_face = np.isin(corner_tets, held)
        owners = np.flatnonzero(on_face.sum(axis=1) == 3)
        area = np.zeros(self.rest.shape[0])
        normal = np.zeros(3)
        for tet in owners:
            local = np.flatnonzero(on_face[tet])
            a, b, c = self.rest[corner_tets[tet][local]]
            vector = 0.5 * np.cross(b - a, c - a)
            size = float(np.linalg.norm(vector))
            opposite = self.rest[corner_tets[tet][~on_face[tet]][0]]
            normal += vector if vector @ (a - opposite) > 0.0 else -vector
            if self.tets.shape[1] == 4:
                area[corner_tets[tet][local]] += size / 3.0  # linear triangle: a third to each corner
            else:  # quadratic triangle: nothing to the corners, a third to each mid-edge node
                for column, (i, j) in enumerate(TET10_EDGES):
                    if i in local and j in local:
                        area[self.tets[tet, 4 + column]] += size / 3.0
        nodes = held[area[held] > 0.0]
        points = self.rest[nodes]
        pairs = cKDTree(points).query_pairs(self.radius, output_type="ndarray")
        distance = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
        weight = 1.0 - distance / self.radius
        count = len(nodes)
        rows = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(count)])
        columns = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(count)])
        cone = sparse.csr_matrix((np.concatenate([weight, weight, np.ones(count)]), (rows, columns)), shape=(count, count))
        return nodes, area[nodes], normal / np.linalg.norm(normal), cone

    def face_tractions(self, positions: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per bonded face: the cone-averaged traction at each of its area-carrying nodes
        ``(n, 3)``, MPa, and the face's outward unit normal."""
        forces = np.asarray(self._forces(jnp.asarray(positions)))
        return [((cone @ forces[nodes]) / (cone @ area)[:, None], normal) for nodes, area, normal, cone in self.faces]

    def stretch(self, positions: np.ndarray) -> float:
        """Nonlocal largest principal stretch of one configuration."""
        gradients = mean_deformation_gradients(self.weights, self.tets, positions)
        averaged = (self.volume_average @ gradients.reshape(-1, 9)).reshape(-1, 3, 3)
        return float(np.linalg.svd(averaged, compute_uv=False)[:, 0].max())

    def compression(self, positions: np.ndarray) -> float:
        """Nonlocal smallest principal stretch of one configuration (1 at rest, 0 when flat).

        The same average as ``stretch``; a reported measure with no limit (Thrust 6: a free
        surface compressed past about 0.65 creases, and the response then depends on the mesh).
        Limited by ``constraints.Limits.min_nonlocal_compression``.
        """
        gradients = mean_deformation_gradients(self.weights, self.tets, positions)
        averaged = (self.volume_average @ gradients.reshape(-1, 9)).reshape(-1, 3, 3)
        return float(np.linalg.svd(averaged, compute_uv=False)[:, -1].min())

    def tractions(self, positions: np.ndarray) -> tuple[float, float, float]:
        """``(peel, shear, magnitude)`` of one configuration, MPa, the larger of the two faces."""
        peel = shear = magnitude = 0.0
        for traction, normal in self.face_tractions(positions):
            along = traction @ normal
            peel = max(peel, float(along.max()))
            shear = max(shear, float(np.linalg.norm(traction - along[:, None] * normal, axis=1).max()))
            magnitude = max(magnitude, float(np.linalg.norm(traction, axis=1).max()))
        return peel, shear, magnitude

    def over(self, positions: np.ndarray) -> Safety:
        """The largest values over configurations ``(K, V, 3)``."""
        stretch = peel = shear = magnitude = 0.0
        compression = np.inf
        for frame in np.asarray(positions):
            stretch = max(stretch, self.stretch(frame))
            compression = min(compression, self.compression(frame))
            p, s, m = self.tractions(frame)
            peel, shear, magnitude = max(peel, p), max(shear, s), max(magnitude, m)
        return Safety(stretch, peel, shear, magnitude, self.radius, compression)


def trajectory_safety(specimen, spline, solver=None, radius: float = RADIUS) -> Safety:
    """The safety measures of ``specimen`` along a trajectory (one rollout)."""
    from diff_mat_char.experiment_design import rollout

    rest = specimen.rest_positions
    targets = spline.targets(rest[specimen.moving_vertices], specimen.moving_center, float(specimen.problem.solver.dt))
    run = rollout.roll_out(specimen, targets, solver)
    return SafetyMeasures(specimen, radius).over(run.positions)


# ---- the measures under refinement (a measurement, run from the command line) ----------------

def refinement_study(out, sizes=(5.0, 3.5, 2.5, 1.8), repeats: int = 3, radius: float = RADIUS, log=print) -> list[dict]:
    """The bar under its best trajectory on ``repeats`` fresh quadratic meshes of each size: the
    two measures here beside the pointwise stretch they replace. Appends to ``out`` (JSON)."""
    import json
    import time
    from pathlib import Path

    import jax as _jax

    from diff_mat_char.experiment_design import rollout
    from diff_mat_char.experiment_design.trajectory import PoseSpline
    from diff_mat_char.geometry_design import codesign, constraints, sdf, tetmesh

    out = Path(out)
    rows = json.loads(out.read_text()) if out.exists() else []
    config = sdf.SDFConfig()
    bar = sdf.init_params(config, _jax.random.PRNGKey(0))
    control = np.asarray(json.loads(codesign.BAR_TRAJECTORY_PATH.read_text())["control"])
    spline = PoseSpline(jnp.asarray(control.reshape(-1, 6)), 2.0)
    for size in sizes:
        for mesh in range(repeats):
            if any(row["size"] == size and row["mesh"] == mesh and row["radius"] == radius
                   and row.get("traction_from") == TRACTION_FROM for row in rows):
                continue
            started = time.perf_counter()
            built = tetmesh.build_specimen(config, bar, edge_length=size, grid_spacing=min(2.5, size), dt=2.0e-2,
                                           quadratic=True)
            specimen = built.specimen
            rest = specimen.rest_positions
            targets = spline.targets(rest[specimen.moving_vertices], specimen.moving_center, 2.0e-2)
            run = rollout.roll_out(specimen, targets)
            found = SafetyMeasures(specimen, radius).over(run.positions)
            designable = built.tets[constraints.designable_tets(config, built.points, built.tets)]
            row = {"size": size, "mesh": mesh, "nodes": int(rest.shape[0]), "tets": int(built.tets.shape[0]),
                   **found.record(), "traction_from": TRACTION_FROM,
                   "pointwise_all": constraints.max_principal_stretch(built.points, built.tets, run.positions),
                   "pointwise_designable": constraints.max_principal_stretch(built.points, designable, run.positions),
                   "seconds": round(time.perf_counter() - started, 1)}
            rows.append(row)
            out.write_text(json.dumps(rows, indent=1))
            log(f"{size:4.1f} mm mesh {mesh} ({row['nodes']:6d} nodes): nonlocal stretch {row['stretch']:.4f}  "
                f"peel {row['peel']:.4f}  shear {row['shear']:.4f}  traction {row['traction']:.4f} MPa  | pointwise "
                f"stretch, all {row['pointwise_all']:.4f}, designable {row['pointwise_designable']:.4f}  {row['seconds']:.0f} s")
    return rows


def summarize(rows: list[dict]) -> str:
    """Mean and sd of every measure per mesh size, and the change between the two finest sizes
    against the larger of their sds."""
    names = ("stretch", "peel", "shear", "traction", "pointwise_all", "pointwise_designable")
    sizes = sorted({row["size"] for row in rows}, reverse=True)
    lines = [f"{'size':>5s} {'n':>2s} " + " ".join(f"{name:>22s}" for name in names)]
    stats = {}
    for size in sizes:
        group = [row for row in rows if row["size"] == size]
        stats[size] = {name: (float(np.mean([r[name] for r in group])),
                              float(np.std([r[name] for r in group], ddof=1)) if len(group) > 1 else float("nan"))
                       for name in names}
        lines.append(f"{size:5.1f} {len(group):2d} " + " ".join(
            f"{stats[size][name][0]:13.4f} +- {stats[size][name][1]:.4f}" for name in names))
    if len(sizes) >= 2:
        coarse, fine = sizes[-2], sizes[-1]
        lines.append(f"change {coarse:g} -> {fine:g} mm, and that change over the larger sd of the two:")
        lines.append("         " + " ".join(
            f"{stats[fine][name][0] - stats[coarse][name][0]:+13.4f} ({(stats[fine][name][0] - stats[coarse][name][0]) / max(stats[fine][name][1], stats[coarse][name][1]):+5.1f})"
            for name in names))
    return "\n".join(lines)


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    default = Path(__file__).resolve().parents[3] / "docs" / "figures" / "thrust4_safety.json"
    parser = argparse.ArgumentParser(description="The safety measures of the bar under mesh refinement.")
    parser.add_argument("--out", type=Path, default=default)
    parser.add_argument("--radius", type=float, default=RADIUS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sizes", type=float, nargs="+", default=[5.0, 3.5, 2.5, 1.8])
    parser.add_argument("--summarize", action="store_true", help="print the table of an existing file and stop")
    args = parser.parse_args()
    if not args.summarize:
        refinement_study(args.out, tuple(args.sizes), args.repeats, args.radius)
    rows = [row for row in json.loads(args.out.read_text())
            if row["radius"] == args.radius and row.get("traction_from") == TRACTION_FROM]
    print(summarize(rows))


if __name__ == "__main__":
    main()
