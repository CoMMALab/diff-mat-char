"""The safety measures of ``safety.py`` as smooth functions with derivatives.

``safety.SafetyMeasures`` reads three hard maxima over a trajectory: the nonlocal stretch, and
the peel and shear traction on the bonded faces. A maximum has no useful derivative, so a
shape optimizer could only be charged for them after the fact. Here each is a smooth maximum
of the same per-element (or per-face-node) and per-step quantities, written in JAX as a
function of the deformed positions of every step and of the rest positions, with gradients
with respect to both.

Everything is in units of *usage*, the fraction of the limit (``safety.limit_usage``): the
stretch's excess over one against the limit's, the tractions against theirs.

Two smooth maxima of usages ``u_i`` with sharpness ``beta`` are offered:

* ``"lse"``: ``log(sum_i exp(beta u_i)) / beta``. Never below the maximum; above it by up to
  ``log(count) / beta``, which grows as the mesh is refined.
* ``"mean"``: ``log(sum_i w_i exp(beta u_i) / sum_i w_i) / beta`` with ``w_i`` the rest volume
  of the element (the area of the face node), every step counted equally. Never above the
  maximum. It is a functional of the continuous field, so it does not drift with the number
  of elements.

What is frozen, per mesh: which elements lie within the averaging radius of which (the
neighbourhoods, taken on the mesh the object was built on), and the bonded faces' areas, cone
weights and normals (the mounting zones do not move under any design). The element volumes
that weight the average, and the gradient operators, follow the rest positions.

Entries far below the maximum are left out of the sum: those whose term is below
``exp(-window)`` of the largest, and, for the stretch and the shear, those where the quantity
is not differentiable (two equal principal stretches; a zero tangential traction). The set is
chosen at each evaluation and is not differentiated.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.solver.kinematics import TET10_EDGES
from diff_vbd.solver.potential import elastic_potential

from diff_mat_char.geometry_design import constraints, safety

NAMES = safety.NAMES
KINDS = ("lse", "mean")
#: The smooth maximum used to steer, chosen by measurement (``docs/thrust5-progress.md``, step 2):
#: log-sum-exp at this sharpness sits 0.013 to 0.022 of a limit above the exact maximum on the
#: bar and on the primary candidate, at 5 and 2.5 mm alike.
KIND = "lse"
SHARPNESS = 160.0
#: Entries whose term is below ``exp(-WINDOW)`` of the largest are left out of a smooth maximum.
WINDOW = 30.0
#: The two largest principal stretches must differ by this much for the largest to be differentiated.
SEPARATION = 1.0e-6


# ---- the per-step quantities, in JAX ---------------------------------------------------------

def _elements(tets, rest):
    """Rest volumes ``(T,)`` and the vectors ``g_a`` with element-mean ``F = sum_a x_a g_a^T``, ``(T, n, 3)``."""
    corners = rest[tets[:, :4]]
    edges = jnp.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2)
    inverse = jnp.linalg.inv(edges)
    gradients = jnp.concatenate([-inverse.sum(axis=1, keepdims=True), inverse], axis=1)
    volumes = jnp.abs(jnp.linalg.det(edges)) / 6.0
    if tets.shape[1] == 4:
        return volumes, gradients
    edge_pairs = np.asarray(TET10_EDGES)
    middle = gradients[:, edge_pairs[:, 0]] + gradients[:, edge_pairs[:, 1]]
    return volumes, jnp.concatenate([jnp.zeros_like(gradients), middle], axis=1)


def _averaged(tets, rows, columns, rest, positions):
    """Deformation gradients averaged by rest volume over each element's neighbourhood, and the volumes."""
    volumes, weights = _elements(tets, rest)
    gradients = jnp.einsum("tai,taj->tij", positions[tets], weights)
    count = tets.shape[0]
    total = jax.ops.segment_sum(volumes[columns, None, None] * gradients[columns], rows, count)
    return total / jax.ops.segment_sum(volumes[columns], rows, count)[:, None, None], volumes


@jax.jit
def _stretch_values(tets, rows, columns, rest, positions):
    """The two largest principal stretches of every element's averaged gradient ``(T, 2)``, and the volumes."""
    averaged, volumes = _averaged(tets, rows, columns, rest, positions)
    return jnp.linalg.svd(averaged, compute_uv=False)[:, :2], volumes


def _stretch_sum(rest, positions, tets, rows, columns, mask, beta, reference, limit, weighted):
    averaged, volumes = _averaged(tets, rows, columns, rest, positions)
    safe = jnp.where(mask[:, None, None], averaged, jnp.diag(jnp.array([1.0, 2.0, 3.0])))
    stretch = jnp.sqrt(jnp.linalg.eigvalsh(jnp.swapaxes(safe, 1, 2) @ safe)[:, -1])
    usage = (stretch - 1.0) / (limit - 1.0)
    weight = weighted * volumes + (1.0 - weighted)
    return jnp.sum(jnp.where(mask, weight * jnp.exp(beta * (usage - reference)), 0.0))


_stretch_gradient = jax.jit(jax.value_and_grad(_stretch_sum, argnums=(0, 1)))


@jax.jit
def _total_volume(tets, rest):
    return jax.value_and_grad(lambda r: jnp.sum(_elements(tets, r)[0]))(rest)


def _tractions(material, tets, nodes, cone, denominator, rest, positions):
    """The cone-averaged traction at every bonded-face node ``(n, 3)``, MPa."""
    forces = jax.grad(lambda x: elastic_potential(material, tets, rest, x))(positions)
    return (cone @ forces[nodes]) / denominator[:, None]


@jax.jit
def _traction_values(material, tets, nodes, cone, denominator, normals, rest, positions):
    """Per face node: the normal traction (positive pulls the specimen off) and the size of the tangential one."""
    traction = _tractions(material, tets, nodes, cone, denominator, rest, positions)
    along = jnp.sum(traction * normals, axis=1)
    return along, jnp.linalg.norm(traction - along[:, None] * normals, axis=1)


def _traction_sums(rest, positions, material, tets, nodes, cone, denominator, normals, areas, masks, beta, references,
                   limits, weighted):
    traction = _tractions(material, tets, nodes, cone, denominator, rest, positions)
    along = jnp.sum(traction * normals, axis=1)
    tangential = traction - along[:, None] * normals
    safe = jnp.where(masks[1][:, None], tangential, jnp.array([1.0, 0.0, 0.0]))
    usages = jnp.stack([along / limits[0], jnp.linalg.norm(safe, axis=1) / limits[1]])
    weight = weighted * areas + (1.0 - weighted)
    return jnp.sum(jnp.where(masks, weight * jnp.exp(beta * (usages - references[:, None])), 0.0), axis=1)


_traction_gradient = jax.jit(jax.jacrev(_traction_sums, argnums=(0, 1)))
_traction_sums_compiled = jax.jit(_traction_sums)


# ---- smooth maxima ---------------------------------------------------------------------------

def smooth_maximum(usage: np.ndarray, weight: np.ndarray, sharpness: float, kind: str) -> float:
    """A smooth maximum of ``usage`` (any shape); ``weight`` broadcasts against it (``"mean"`` only)."""
    usage = np.asarray(usage, dtype=float)
    reference = float(usage.max())
    terms = np.exp(sharpness * (usage - reference))
    if kind == "lse":
        return reference + float(np.log(terms.sum())) / sharpness
    weight = np.broadcast_to(weight, usage.shape)
    return reference + float(np.log((weight * terms).sum() / weight.sum())) / sharpness


@dataclass(frozen=True)
class Readings:
    """The usage of every element (face node) at every step: what the maxima are taken over."""

    stretch: np.ndarray  # (K, T): (averaged largest principal stretch - 1) / (limit - 1)
    separation: np.ndarray  # (K, T): the largest principal stretch minus the second
    peel: np.ndarray  # (K, n): normal traction / limit; n: the nodes of both bonded faces that carry area
    shear: np.ndarray  # (K, n)
    volumes: np.ndarray  # (T,)
    areas: np.ndarray  # (n,)

    @property
    def usages(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.stretch, self.peel, self.shear

    @property
    def weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.volumes, self.areas, self.areas

    def exact(self) -> np.ndarray:
        """The hard maxima, as usages: what ``safety.limit_usage(SafetyMeasures.over(...))`` gives."""
        return np.array([self.stretch.max(), max(self.peel.max(), 0.0), self.shear.max()])

    def smooth(self, sharpness: float, kind: str) -> np.ndarray:
        return np.array([smooth_maximum(usage, weight, sharpness, kind)
                         for usage, weight in zip(self.usages, self.weights)])


class SmoothSafety:
    """Smooth safety usages of one mesh, with gradients.

    ``specimen`` fixes the mesh: its connectivity, the averaging neighbourhoods (taken at its
    rest positions) and its bonded faces. ``rest`` passed to the methods may differ from the
    specimen's (the same mesh carried to another shape).
    """

    def __init__(self, specimen, limits: constraints.Limits = constraints.LIMITS, *,
                 sharpness: float = SHARPNESS, kind: str = KIND, radius: float = safety.RADIUS, window: float = WINDOW):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        measures = safety.SafetyMeasures(specimen, radius)
        self.sharpness, self.kind, self.window, self.radius = float(sharpness), kind, float(window), radius
        self.limits = np.array([limits.max_nonlocal_stretch, limits.max_peel, limits.max_shear])
        self.rest = measures.rest
        self.material = specimen.problem.material
        self.tets = jnp.asarray(measures.tets)
        pairs = measures.volume_average.tocoo()
        self.rows, self.columns = jnp.asarray(pairs.row), jnp.asarray(pairs.col)
        # Both bonded faces as one set of nodes: block-diagonal cone weights, a normal per node.
        nodes = np.concatenate([face[0] for face in measures.faces])
        areas = np.concatenate([face[1] for face in measures.faces])
        cone = np.zeros((len(nodes), len(nodes)))
        normals, start = np.zeros((len(nodes), 3)), 0
        for _, area, normal, weights in measures.faces:
            stop = start + len(area)
            cone[start:stop, start:stop] = weights.toarray()
            normals[start:stop] = normal
            start = stop
        self.nodes, self.areas = jnp.asarray(nodes), jnp.asarray(areas)
        self.cone, self.denominator, self.normals = jnp.asarray(cone), jnp.asarray(cone @ areas), jnp.asarray(normals)

    # ---- values --------------------------------------------------------------------------------

    def _rest(self, rest):
        return jnp.asarray(self.rest if rest is None else rest)

    def read(self, positions: np.ndarray, rest: np.ndarray | None = None) -> Readings:
        """Every element's and face node's usage at every step of ``positions`` ``(K, V, 3)``."""
        rest = self._rest(rest)
        stretch, separation, peel, shear, volumes = [], [], [], [], None
        for frame in np.asarray(positions):
            frame = jnp.asarray(frame)
            values, volumes = _stretch_values(self.tets, self.rows, self.columns, rest, frame)
            values = np.asarray(values)
            stretch.append((values[:, 0] - 1.0) / (self.limits[0] - 1.0))
            separation.append(values[:, 0] - values[:, 1])
            along, tangential = _traction_values(self.material, self.tets, self.nodes, self.cone, self.denominator,
                                                 self.normals, rest, frame)
            peel.append(np.asarray(along) / self.limits[1])
            shear.append(np.asarray(tangential) / self.limits[2])
        return Readings(np.array(stretch), np.array(separation), np.array(peel), np.array(shear),
                        np.asarray(volumes), np.asarray(self.areas))

    def _masks(self, found: Readings):
        """Which entries enter each smooth maximum, and the reference usage each is measured from."""
        cut = self.window / self.sharpness
        references = np.array([usage.max() for usage in found.usages])
        stretch = (found.stretch > references[0] - cut) & (found.separation > SEPARATION)
        peel = found.peel > references[1] - cut
        shear = (found.shear > references[2] - cut) & (found.shear > 0.0)
        # A measure without a limit (an infinite one: the bond treated as rigid) is switched
        # off: nothing enters it, its usage is 0 and so is its gradient.
        off = ~np.isfinite(self.limits)
        stretch, peel, shear = (np.zeros_like(mask) if skip else mask for mask, skip in zip((stretch, peel, shear), off))
        return (stretch, peel, shear), np.where(off, 0.0, references)

    def usage(self, positions: np.ndarray, rest: np.ndarray | None = None, found: Readings | None = None) -> np.ndarray:
        """The three smooth usages (``NAMES`` order), over the entries ``_masks`` keeps."""
        found = self.read(positions, rest) if found is None else found
        masks, references = self._masks(found)
        out = []
        for usage, weight, mask, reference in zip(found.usages, found.weights, masks, references):
            terms = np.where(mask, np.exp(self.sharpness * (usage - reference)), 0.0)
            if self.kind == "mean":
                total = float((weight * terms).sum() / (weight.sum() * usage.shape[0]))
            else:
                total = float(terms.sum())
            out.append(reference + np.log(total) / self.sharpness if mask.any() else 0.0)
        return np.array(out)

    # ---- values with gradients -----------------------------------------------------------------

    def value_and_gradients(self, positions: np.ndarray, rest: np.ndarray | None = None, masks=None, references=None):
        """``(usages (3,), d usages / d positions (3, K, V, 3), d usages / d rest (3, V, 3))``.

        ``masks`` and ``references`` (as ``_masks`` returns them) fix the entries that enter;
        left out, they are chosen from this evaluation.
        """
        positions = np.asarray(positions)
        rest = self._rest(rest)
        if masks is None:
            masks, references = self._masks(self.read(positions, rest))
        weighted = 1.0 if self.kind == "mean" else 0.0
        beta = self.sharpness
        steps = positions.shape[0]
        sums = np.zeros(3)
        d_positions = np.zeros((3,) + positions.shape)
        d_rest = np.zeros((3,) + tuple(rest.shape))
        face_masks = np.stack([masks[1], masks[2]], axis=1)  # (K, 2, n)
        face_references = jnp.asarray(references[1:])
        face_limits = jnp.asarray(self.limits[1:])
        for k in range(steps):
            frame = jnp.asarray(positions[k])
            if masks[0][k].any():
                value, (g_rest, g_positions) = _stretch_gradient(
                    rest, frame, self.tets, self.rows, self.columns, jnp.asarray(masks[0][k]), beta, references[0],
                    self.limits[0], weighted)
                sums[0] += float(value)
                d_positions[0, k] = np.asarray(g_positions)
                d_rest[0] += np.asarray(g_rest)
            if face_masks[k].any():
                arguments = (rest, frame, self.material, self.tets, self.nodes, self.cone, self.denominator, self.normals,
                             self.areas, jnp.asarray(face_masks[k]), beta, face_references, face_limits, weighted)
                sums[1:] += np.asarray(_traction_sums_compiled(*arguments))
                g_rest, g_positions = _traction_gradient(*arguments)
                d_positions[1:, k] = np.asarray(g_positions)
                d_rest[1:] += np.asarray(g_rest)
        # usage = reference + log(sum / normalizer) / beta
        empty = sums == 0.0  # a measure that is switched off: usage 0, gradient 0
        sums = np.where(empty, 1.0, sums)
        d_positions /= (beta * sums)[:, None, None, None]
        d_rest /= (beta * sums)[:, None, None]
        normalizers = np.ones(3)
        if self.kind == "mean":
            volume, volume_gradient = _total_volume(self.tets, rest)
            normalizers = steps * np.array([float(volume), float(self.areas.sum()), float(self.areas.sum())])
            d_rest[0] -= np.asarray(volume_gradient) / (beta * float(volume))
        return np.where(empty, 0.0, references + np.log(sums / normalizers) / beta), d_positions, d_rest


# ---- compression (Thrust 6) ------------------------------------------------------------------

@jax.jit
def _singular_values(tets, rows, columns, rest, positions):
    """The three principal stretches of every element's averaged gradient ``(T, 3)``, largest first, and the volumes."""
    averaged, volumes = _averaged(tets, rows, columns, rest, positions)
    return jnp.linalg.svd(averaged, compute_uv=False), volumes


def _compression_sum(rest, positions, tets, rows, columns, mask, beta, reference, limit, weighted):
    averaged, volumes = _averaged(tets, rows, columns, rest, positions)
    safe = jnp.where(mask[:, None, None], averaged, jnp.diag(jnp.array([1.0, 2.0, 3.0])))
    smallest = jnp.sqrt(jnp.linalg.eigvalsh(jnp.swapaxes(safe, 1, 2) @ safe)[:, 0])
    usage = (1.0 - smallest) / (1.0 - limit)
    weight = weighted * volumes + (1.0 - weighted)
    return jnp.sum(jnp.where(mask, weight * jnp.exp(beta * (usage - reference)), 0.0))


_compression_gradient = jax.jit(jax.value_and_grad(_compression_sum, argnums=(0, 1)))


class SmoothCompression:
    """The nonlocal compression of one mesh as a smooth usage, with gradients.

    The quantity is the smallest principal stretch of the deformation gradient averaged over
    ``radius`` (``safety.SafetyMeasures.compression``); its usage is ``(1 - stretch) / (1 -
    limit)``: 0 at rest, 1 at the limit. The smooth maximum, the frozen neighbourhoods and the
    window are those of ``SmoothSafety``. Kept apart from the three measures of ``SmoothSafety``
    so that everything made before Thrust 6 is computed exactly as it was. A limit of 0 (no
    limit) switches it off: usage 0, gradient 0.
    """

    def __init__(self, specimen, limit: float = constraints.LIMITS.min_nonlocal_compression, *,
                 sharpness: float = SHARPNESS, kind: str = KIND, radius: float = safety.RADIUS, window: float = WINDOW):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        measures = safety.SafetyMeasures(specimen, radius)
        self.limit, self.sharpness, self.kind, self.window = float(limit), float(sharpness), kind, float(window)
        self.off = not self.limit > 0.0
        self.rest = measures.rest
        self.tets = jnp.asarray(measures.tets)
        pairs = measures.volume_average.tocoo()
        self.rows, self.columns = jnp.asarray(pairs.row), jnp.asarray(pairs.col)

    def _rest(self, rest):
        return jnp.asarray(self.rest if rest is None else rest)

    def read(self, positions: np.ndarray, rest: np.ndarray | None = None):
        """``(usage (K, T), separation (K, T), smallest stretch (K, T), volumes (T,))`` of every element at every step."""
        rest = self._rest(rest)
        smallest, separation, volumes = [], [], None
        for frame in np.asarray(positions):
            values, volumes = _singular_values(self.tets, self.rows, self.columns, rest, jnp.asarray(frame))
            values = np.asarray(values)
            smallest.append(values[:, 2])
            separation.append(values[:, 1] - values[:, 2])
        smallest = np.array(smallest)
        scale = 1.0 if self.off else 1.0 - self.limit
        return (1.0 - smallest) / scale, np.array(separation), smallest, np.asarray(volumes)

    def _mask(self, usage, separation, smallest):
        reference = float(usage.max())
        mask = (usage > reference - self.window / self.sharpness) & (separation > SEPARATION) & (smallest > SEPARATION)
        if self.off:
            return np.zeros_like(mask), 0.0
        return mask, reference

    def exact(self, positions: np.ndarray, rest: np.ndarray | None = None) -> float:
        """The hard usage: ``(1 - SafetyMeasures.compression) / (1 - limit)`` at its worst step."""
        return 0.0 if self.off else float(self.read(positions, rest)[0].max())

    def usage(self, positions: np.ndarray, rest: np.ndarray | None = None, kind: str | None = None,
              sharpness: float | None = None) -> float:
        """The smooth usage (with another ``kind`` or ``sharpness`` to compare smooth maxima)."""
        usage, separation, smallest, volumes = self.read(positions, rest)
        if self.off:
            return 0.0
        kind, sharpness = kind or self.kind, sharpness or self.sharpness
        mask, reference = self._mask(usage, separation, smallest)
        terms = np.where(mask, np.exp(sharpness * (usage - reference)), 0.0)
        total = float((volumes * terms).sum() / (volumes.sum() * usage.shape[0])) if kind == "mean" else float(terms.sum())
        return reference + np.log(total) / sharpness

    def value_and_gradients(self, positions: np.ndarray, rest: np.ndarray | None = None, mask=None, reference=None):
        """``(usage, d usage / d positions (K, V, 3), d usage / d rest (V, 3))``."""
        positions = np.asarray(positions)
        rest = self._rest(rest)
        d_positions, d_rest = np.zeros(positions.shape), np.zeros(tuple(rest.shape))
        if self.off:
            return 0.0, d_positions, d_rest
        if mask is None:
            mask, reference = self._mask(*self.read(positions, rest)[:3])
        weighted = 1.0 if self.kind == "mean" else 0.0
        beta, total = self.sharpness, 0.0
        for k in range(positions.shape[0]):
            if not mask[k].any():
                continue
            value, (g_rest, g_positions) = _compression_gradient(
                rest, jnp.asarray(positions[k]), self.tets, self.rows, self.columns, jnp.asarray(mask[k]), beta,
                reference, self.limit, weighted)
            total += float(value)
            d_positions[k] = np.asarray(g_positions)
            d_rest += np.asarray(g_rest)
        if total == 0.0:
            return 0.0, d_positions, d_rest
        d_positions /= beta * total
        d_rest /= beta * total
        normalizer = 1.0
        if self.kind == "mean":
            volume, volume_gradient = _total_volume(self.tets, rest)
            normalizer = positions.shape[0] * float(volume)
            d_rest -= np.asarray(volume_gradient) / (beta * float(volume))
        return reference + np.log(total / normalizer) / beta, d_positions, d_rest

    def cost(self, weight: float = 1.0):
        """``state_cost`` that is ``weight`` times the smooth usage (for checking the adjoint)."""
        def cost(positions, rest):
            value, d_positions, d_rest = self.value_and_gradients(positions, rest)
            return weight * value, weight * d_positions, weight * d_rest
        return cost

    def charge(self, weight: float, level: float, record: dict | None = None):
        """``state_cost`` charging the smooth usage beyond ``level``: ``weight * max(usage - level, 0)^2``."""
        def cost(positions, rest):
            value, d_positions, d_rest = self.value_and_gradients(positions, rest)
            over = max(value - level, 0.0)
            if record is not None:
                record.update(compression_usage=value, compression_charge=weight * over ** 2)
            return weight * over ** 2, 2.0 * weight * over * d_positions, 2.0 * weight * over * d_rest
        return cost


# ---- costs of the deformed states, for ``information_gradient.log_det_shape_gradient`` ---------

def measure_cost(smooth: SmoothSafety, measure: int, weight: float = 1.0):
    """``state_cost`` that is ``weight`` times one smooth usage (``NAMES[measure]``): for checking
    the adjoint one measure at a time."""
    def cost(positions, rest):
        values, d_positions, d_rest = smooth.value_and_gradients(positions, rest)
        return weight * values[measure], weight * d_positions[measure], weight * d_rest[measure]
    return cost


def charge(smooth: SmoothSafety, weight: float, level, record: dict | None = None):
    """``state_cost`` that charges the smooth usages beyond ``level`` (one value or three):
    ``weight * sum_m max(usage_m - level_m, 0)^2``. ``record``, if given, receives the usages
    and the charge of the last evaluation under ``"usage"`` and ``"charge"``."""
    level = np.broadcast_to(np.asarray(level, dtype=float), (3,))

    def cost(positions, rest):
        values, d_positions, d_rest = smooth.value_and_gradients(positions, rest)
        over = np.maximum(values - level, 0.0)
        total = weight * float(np.sum(over ** 2))
        if record is not None:
            record.update(usage=values.copy(), charge=total)
        slopes = 2.0 * weight * over
        return total, np.tensordot(slopes, d_positions, axes=1), np.tensordot(slopes, d_rest, axes=1)
    return cost


def add_costs(*costs):
    """One ``state_cost`` that is the sum of several (``None`` entries are skipped)."""
    costs = [cost for cost in costs if cost is not None]

    def cost(positions, rest):
        total, d_positions, d_rest = 0.0, 0.0, 0.0
        for one in costs:
            value, g_positions, g_rest = one(positions, rest)
            total, d_positions, d_rest = total + value, d_positions + np.asarray(g_positions), d_rest + np.asarray(g_rest)
        return total, d_positions, d_rest
    return cost if costs else None


# ---- the two measurements that fix the choices (run from the command line) --------------------

SHARPNESSES = (10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
STUDY = "docs/figures/thrust5_smooth_safety.json"


def _rolled(realization, control, options):
    from diff_mat_char.experiment_design import rollout
    from diff_mat_char.geometry_design import optimize_geometry as geometry

    specimen = realization.specimen
    rest = specimen.rest_positions
    spline = geometry._spline(control, options)
    # Without the rest state ``roll_out`` puts first: the simulated steps, as the adjoint's cost sees them.
    return np.asarray(rollout.roll_out(
        specimen, spline.targets(rest[specimen.moving_vertices], specimen.moving_center, options.dt)).positions)[1:]


def gap_study(sizes=(5.0, 2.5), log=print) -> list[dict]:
    """(a) How far each smooth maximum sits from the exact one, against its sharpness: the bar
    under its best trajectory and the primary candidate, one fresh mesh of each size."""
    from diff_mat_char.geometry_design import designs

    shapes = designs.saved_designs()
    options, rows = designs.OPTIONS, []
    for name in (designs.REFERENCE, designs.PRIMARY):
        shape = shapes[name]
        for size in sizes:
            realization = shape.backend.realize(shape.design, edge_length=size, quadratic=True, dt=options.dt)
            positions = _rolled(realization, shape.control, options)
            smooth = SmoothSafety(realization.specimen, options.hard_limits, sharpness=SHARPNESSES[0])
            found = smooth.read(positions)
            exact = found.exact()
            reference = safety.limit_usage(safety.SafetyMeasures(realization.specimen).over(positions), options.hard_limits)
            row = {"design": name, "edge_length": size, "elements": int(found.stretch.shape[1]),
                   "face_nodes": int(found.peel.shape[1]), "steps": int(found.stretch.shape[0]),
                   "exact": exact.tolist(), "safety_measures": reference.tolist(), "smooth": {}}
            log(f"{name}, {size:g} mm ({row['elements']} elements, {row['face_nodes']} face nodes): exact usage "
                + "  ".join(f"{n} {v:.4f}" for n, v in zip(NAMES, exact))
                + f"  (SafetyMeasures differs by {np.abs(exact - reference).max():.1e})")
            for kind in KINDS:
                for sharpness in SHARPNESSES:
                    values = found.smooth(sharpness, kind)
                    row["smooth"][f"{kind} {sharpness:g}"] = values.tolist()
                    log(f"    {kind:4s} sharpness {sharpness:5g}: smooth minus exact "
                        + "  ".join(f"{v - e:+.4f}" for v, e in zip(values, exact)))
            rows.append(row)
    return rows


def freezing_study(steps=(0.1, 0.25, 0.5, 1.0), directions: int = 3, edge_length: float = 5.0,
                   sharpness: float = SHARPNESS, kind: str = KIND, log=print) -> list[dict]:
    """(b) What freezing the averaging neighbourhoods costs. The primary candidate's mesh is
    carried along free-form-deformation directions by 0.1 to 1 mm of boundary motion, both
    ways, and simulated; the change in each exact usage with neighbourhoods rebuilt on the
    moved mesh is set beside the change with the neighbourhoods of the unmoved mesh."""
    from diff_mat_char.geometry_design import designs

    shape = designs.saved_designs()[designs.PRIMARY]
    options = designs.OPTIONS
    realization = shape.backend.realize(shape.design, edge_length=edge_length, quadratic=True, dt=options.dt)
    base_specimen = realization.specimen
    frozen = SmoothSafety(base_specimen, options.hard_limits, sharpness=sharpness, kind=kind)
    jacobian = realization.motion_jacobian(shape.design)

    def measure(design):
        specimen = base_specimen.with_rest_positions(realization.nodes(design, check=False))
        moved = type("Moved", (), {"specimen": specimen})
        positions = _rolled(moved, shape.control, options)
        rebuilt = SmoothSafety(specimen, options.hard_limits, sharpness=sharpness, kind=kind).read(positions)
        kept = frozen.read(positions, specimen.rest_positions)
        return rebuilt.exact(), kept.exact(), rebuilt.smooth(sharpness, kind), kept.smooth(sharpness, kind)

    start = measure(shape.design)
    log(f"unmoved: exact usage {start[0]}, smooth {start[2]}")
    rng, rows = np.random.default_rng(0), []
    for index in range(directions):
        direction = rng.standard_normal(shape.design.shape)
        motion = np.linalg.norm((jacobian @ direction).reshape(-1, 3), axis=1).max()
        direction /= motion  # one unit of this direction moves the boundary by at most 1 mm
        for step in steps:
            plus, minus = measure(shape.design + step * direction), measure(shape.design - step * direction)
            row = {"direction": index, "boundary_motion": step, "names": list(NAMES)}
            for label, at in (("exact_rebuilt", 0), ("exact_frozen", 1), ("smooth_rebuilt", 2), ("smooth_frozen", 3)):
                row[label] = {"plus": plus[at].tolist(), "minus": minus[at].tolist(),
                              "difference": (plus[at] - minus[at]).tolist()}
            rows.append(row)
            log(f"direction {index}, {step:g} mm: change (plus minus minus) of the exact usage, rebuilt "
                + " ".join(f"{v:+.5f}" for v in row["exact_rebuilt"]["difference"]) + "; frozen "
                + " ".join(f"{v:+.5f}" for v in row["exact_frozen"]["difference"]) + "; smooth rebuilt "
                + " ".join(f"{v:+.5f}" for v in row["smooth_rebuilt"]["difference"]) + "; smooth frozen "
                + " ".join(f"{v:+.5f}" for v in row["smooth_frozen"]["difference"]))
    return rows


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gap", action="store_true", help="smooth against exact maxima, by sharpness")
    parser.add_argument("--freezing", action="store_true", help="what freezing the neighbourhoods costs")
    parser.add_argument("--sharpness", type=float, default=SHARPNESS)
    parser.add_argument("--kind", choices=KINDS, default=KIND)
    parser.add_argument("--out", type=Path, default=Path(STUDY))
    args = parser.parse_args()
    record = json.loads(args.out.read_text()) if args.out.exists() else {}
    if args.gap:
        record["gap"] = gap_study()
        args.out.write_text(json.dumps(record, indent=1))
    if args.freezing:
        record["freezing"] = {"sharpness": args.sharpness, "kind": args.kind,
                              "rows": freezing_study(sharpness=args.sharpness, kind=args.kind)}
        args.out.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
