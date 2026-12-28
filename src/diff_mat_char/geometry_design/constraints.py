"""What a specimen geometry has to satisfy, as hard checks and as differentiable penalties.

Every geometric check works on a *field*: a function from points ``(N, 3)`` to values, negative
inside the specimen, written in JAX. The neural field is one (``field_of(config, params)``); the
tests use analytic ones to build shapes that break each rule on purpose.

| Rule | Hard check | Differentiable |
|---|---|---|
| Mounting interfaces unchanged | ``mounts_unchanged`` | by construction (the mask) |
| Inside the design envelope | ``envelope_margin`` | ``envelope_penalty`` |
| Volume within a band of the bar's | ``volume_fraction`` | ``volume_penalty`` |
| Minimum feature size | ``minimum_feature`` | ``feature_penalty`` |
| One connected body joining the faces | ``connected_bodies`` | no (topology) |
| Largest principal stretch, designable part | ``trajectory_stretch`` | ``stretch_cost`` (in the shape gradient) |
| Wrench and motion limits | ``experiment_design.optimize`` | ``wrench_limit_cost`` (in the shape gradient) |
| Field close to a distance field | ``sdf.eikonal_loss`` | the same |

``check_geometry`` runs the mesh-free ones and returns a ``GeometryReport``; ``geometry_penalty``
is the sum an optimizer adds to its objective. The limits are in ``Limits``; they are assumptions
recorded in ``docs/thrust2-progress.md``, not measured requirements.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from diff_mat_char.geometry_design import sdf

Field = Callable[[jnp.ndarray], jnp.ndarray]


@dataclass(frozen=True)
class Limits:
    """Geometric and mechanical limits on a specimen. Lengths in mm."""

    volume_low: float = 0.70  # of the bar's volume
    volume_high: float = 1.10
    minimum_feature: float = 4.0
    #: Largest principal stretch. 2.5 is the user's decision (2026-12-24) for specimens loaded
    #: fewer than ten times; ``docs/silicone-40a-limits.md`` estimates about 2.0 for one pull
    #: and 1.5 for no flaw growth. The material model's stiffness is constant, the data sheet's
    #: about doubles by a stretch of 2.5: above about 1.5 the model's forces are low.
    max_stretch: float = 2.5
    #: The measures of ``safety``, which hold everywhere, mounting zones included. The stretch
    #: limit is the same number as the pointwise one. The bond is treated as rigid: the user
    #: reports (2026-12-24) that the glued joint has held at loads well above those modelled
    #: here, so peel and shear on the bonded faces are measured and reported but limit nothing.
    #: ``BONDED`` holds the limits the ``t4``, ``t5`` and ``t6`` designs were made and judged
    #: under (0.65 MPa each, half the Young's modulus); ``docs/silicone-40a-limits.md`` estimates
    #: 0.60 MPa for a primed silicone adhesive from published data.
    max_nonlocal_stretch: float = 2.5
    max_peel: float = float("inf")  # MPa, normal traction pulling the specimen off a fixture
    max_shear: float = float("inf")  # MPa, tangential traction on a bonded face
    #: Smallest principal stretch of the averaged deformation gradient (``safety``'s 5 mm
    #: average), everywhere: 1 at rest, 0 when flat; 0 means no limit. 0.65 is the user's
    #: decision (2026-12-27): the plane-strain creasing stretch of a free rubber surface. Below
    #: it the model's response depends on the mesh (``docs/thrust6-progress.md``) and the real
    #: surface folds into self-contact, which the model does not have.
    min_nonlocal_compression: float = 0.65
    #: Largest mean of ``(|grad phi| - 1)^2`` near the surface: how far from a distance field.
    eikonal: float = 0.1


LIMITS = Limits()
#: The limits as they were before Thrust 6: no compression limit. The ``t7`` (rigid bond) designs
#: were made and judged under these.
RIGID = dataclasses.replace(LIMITS, min_nonlocal_compression=0.0)
#: The limits with a bond strength and a stretch of 1.5, as every design up to ``t6`` was made and
#: judged (no compression limit either).
BONDED = dataclasses.replace(RIGID, max_stretch=1.5, max_nonlocal_stretch=1.5, max_peel=0.65, max_shear=0.65)


def field_of(config: sdf.SDFConfig, params) -> Field:
    return lambda points: sdf.phi(config, params, points)


def _grid(low, high, spacing: float) -> np.ndarray:
    """Cell-centre points ``(nx, ny, nz, 3)`` of a regular grid over the box ``[low, high]``."""
    counts = np.maximum(np.round((np.asarray(high) - np.asarray(low)) / spacing).astype(int), 1)
    cell = (np.asarray(high) - np.asarray(low)) / counts
    axes = [low[i] + cell[i] * (np.arange(counts[i]) + 0.5) for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


# ---- mounting interfaces ------------------------------------------------------------------

def mounts_unchanged(field: Field, config: sdf.SDFConfig, samples: int = 4000, seed: int = 0) -> float:
    """Largest difference between the field and the bar's within the two mounting zones. 0 = unchanged."""
    rng = np.random.default_rng(seed)
    low, high = config.envelope_bounds
    worst = 0.0
    for z_range in ((0.0, config.mount_zone), (config.length - config.mount_zone, config.length)):
        points = rng.uniform(low - 2.0, high + 2.0, size=(samples, 3))
        points[:, 2] = rng.uniform(*z_range, size=samples)
        points = jnp.asarray(points)
        worst = max(worst, float(jnp.abs(field(points) - sdf.box_sdf(config, points)).max()))
    return worst


# ---- envelope -----------------------------------------------------------------------------

def _envelope_shell(config: sdf.SDFConfig, spacing: float) -> jnp.ndarray:
    """Points on the four lateral faces of the envelope and one cell beyond them."""
    half = 0.5 * config.envelope
    points = []
    z = np.arange(0.5 * spacing, config.length, spacing)
    s = np.arange(-half - spacing, half + spacing + 1e-9, spacing)
    for offset in (0.0, spacing):
        for sign in (-1.0, 1.0):
            a, b = np.meshgrid(s, z, indexing="ij")
            fixed = np.full(a.shape, sign * (half + offset))
            points.append(np.stack([fixed, a, b], axis=-1).reshape(-1, 3))
            points.append(np.stack([a, fixed, b], axis=-1).reshape(-1, 3))
    return jnp.asarray(np.concatenate(points))


def envelope_margin(field: Field, config: sdf.SDFConfig, spacing: float = 1.0) -> float:
    """Smallest field value on and just beyond the envelope's lateral faces. Negative = sticking out."""
    return float(field(_envelope_shell(config, spacing)).min())


def envelope_penalty(field: Field, config: sdf.SDFConfig, spacing: float = 1.5, clearance: float = 0.5):
    """Mean squared shortfall of ``clearance`` mm between the surface and the envelope's lateral faces."""
    return jnp.mean(jax.nn.relu(clearance - field(_envelope_shell(config, spacing))) ** 2)


# ---- volume -------------------------------------------------------------------------------

def field_volume(field: Field, config: sdf.SDFConfig, spacing: float = 0.5):
    """Volume enclosed by the field inside the envelope, mm^3 (see ``sdf.volume``)."""
    low, high = config.envelope_bounds
    grid = _grid(low, high, spacing)
    cell = float(np.prod((high - low) / np.array(grid.shape[:3])))
    eps = 1.5 * spacing
    t = jnp.clip(-field(jnp.asarray(grid.reshape(-1, 3))) / eps, -1.0, 1.0)
    return jnp.sum(0.5 * (1.0 + t + jnp.sin(jnp.pi * t) / jnp.pi)) * cell


def volume_fraction(field: Field, config: sdf.SDFConfig, spacing: float = 0.5) -> float:
    """Volume as a fraction of the bar's."""
    return float(field_volume(field, config, spacing)) / config.bar_volume


def volume_penalty(field: Field, config: sdf.SDFConfig, limits: Limits = LIMITS, spacing: float = 1.0):
    fraction = field_volume(field, config, spacing) / config.bar_volume
    return jax.nn.relu(fraction - limits.volume_high) ** 2 + jax.nn.relu(limits.volume_low - fraction) ** 2


# ---- minimum feature size -----------------------------------------------------------------

def surface_samples(field: Field, config: sdf.SDFConfig, spacing: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Points on the surface and their inward unit normals: grid nodes near it, put onto it."""
    low, high = config.envelope_bounds
    grid = _grid(low - spacing, high + spacing, spacing).reshape(-1, 3)
    value_and_gradient = jax.jit(jax.vmap(jax.value_and_grad(lambda p: field(p[None])[0])))
    # Near the surface by estimated distance, value over gradient size, so that a field that
    # is not a distance field (scaled, say) is sampled as densely as one that is.
    values, gradients = value_and_gradient(jnp.asarray(grid))
    distance = np.abs(np.asarray(values)) / np.maximum(np.linalg.norm(np.asarray(gradients), axis=1), 1e-6)
    x = jnp.asarray(grid[distance < spacing])
    for _ in range(20):
        value, gradient = value_and_gradient(x)
        x = x - (value / jnp.maximum(jnp.sum(gradient * gradient, axis=1), 1e-12))[:, None] * gradient
    value, gradient = value_and_gradient(x)
    on_surface = np.asarray(jnp.abs(value) < 1.0e-6)
    normals = -np.asarray(gradient / jnp.linalg.norm(gradient, axis=1, keepdims=True))
    return np.asarray(x)[on_surface], normals[on_surface]


#: A ray from the surface along the inward normal has met an *opposing* wall where the field's
#: gradient points along the ray by at least this cosine. A ray that runs along an adjacent
#: face (next to an edge of the bar, say) leaves the solid sideways, with the gradient across
#: it: that is not a thin feature, and it is not counted.
OPPOSING = 0.5


def _along_ray(field: Field, probes, directions):
    """Field values at ``probes`` and the cosine between the field's gradient there and the ray."""
    values, gradients = jax.vmap(jax.value_and_grad(lambda p: field(p[None])[0]))(jnp.asarray(probes))
    norms = jnp.maximum(jnp.linalg.norm(gradients, axis=1), 1e-12)
    return np.asarray(values), np.asarray(jnp.sum(gradients * jnp.asarray(directions), axis=1) / norms)


def minimum_feature(field: Field, config: sdf.SDFConfig, reach: float = 8.0, spacing: float = 1.0,
                    step: float = 0.25) -> float:
    """Smallest thickness of the solid, mm, measured from the surface along the inward normal.

    From every surface sample, walk inwards until the field turns positive through an opposing
    wall (``OPPOSING``): that distance is the local thickness. Returns the smallest, or ``reach``
    if nothing is thinner than that.

    Resolution (measured, ``docs/thrust4-progress.md`` step 2c). *Thickness*: the far wall is
    located by linear interpolation of the field between the last probe inside and the first
    outside, so a wall of a distance field is read to a hundredth of a millimetre (stepping
    alone read up to ``step`` too thick: a 3.8 mm wall as 4.0, which passed). *Extent*: the
    samples are grid nodes within ``spacing`` of the surface, put onto it. With the 1 mm
    default a 2 mm membrane was found in 60 of 60 random placements at each patch size from
    0.5 to 3 mm across; the stated resolution is a thin region 1 mm across. With 2 mm sampling
    (the default until Thrust 4) 1 to 3 of 60 were missed for patches of 0.5 to 1.5 mm. A thin
    feature that no sample's inward ray crosses is not seen, and is then not reported.
    """
    points, normals = surface_samples(field, config, spacing)
    depths = np.arange(step, reach + 1e-9, step)
    probes = points[:, None, :] + depths[None, :, None] * normals[:, None, :]
    directions = np.broadcast_to(normals[:, None, :], probes.shape)
    values, cosines = _along_ray(field, probes.reshape(-1, 3), directions.reshape(-1, 3))
    shape = (len(points), len(depths))
    outside = values.reshape(shape) >= 0.0
    first = np.argmax(outside, axis=1)
    rows = np.arange(len(points))
    through_wall = outside.any(axis=1) & (cosines.reshape(shape)[rows, first] > OPPOSING)
    # Where between the last probe inside and the first outside the field crosses zero. Before
    # the first probe the field is zero at the surface itself (depth 0).
    after = values.reshape(shape)[rows, first]
    before = np.where(first > 0, values.reshape(shape)[rows, np.maximum(first - 1, 0)], 0.0)
    fraction = np.clip(-before / np.maximum(after - before, 1e-12), 0.0, 1.0)
    thickness = depths[first] - step * (1.0 - fraction)
    return float(np.where(through_wall, thickness, reach).min())


def feature_probes(field: Field, config: sdf.SDFConfig, limits: Limits = LIMITS, spacing: float = 2.5,
                   step: float = 0.5) -> jnp.ndarray:
    """Points up to the minimum feature size inside the surface along its inward normals, kept
    where the ray is heading for an opposing wall (``OPPOSING``): past the middle of a wall, or
    already through it. Those are where the field must stay negative.

    Not differentiable (it finds the surface numerically): compute it from concrete parameters,
    outside any ``jax.grad``, and hand it to ``feature_penalty``. Always returns at least one
    point (deep inside the mounting block) so the penalty is defined.
    """
    points, normals = surface_samples(field, config, spacing)
    depths = np.arange(step, limits.minimum_feature + 1e-9, step)
    probes = (points[:, None, :] + depths[None, :, None] * normals[:, None, :]).reshape(-1, 3)
    directions = np.broadcast_to(normals[:, None, :], (len(points), len(depths), 3)).reshape(-1, 3)
    _, cosines = _along_ray(field, probes, directions)
    anchor = np.array([[0.0, 0.0, 0.5 * config.mount_zone]])
    return jnp.asarray(np.concatenate([probes[cosines > OPPOSING], anchor]))


def feature_penalty(field: Field, config: sdf.SDFConfig, limits: Limits = LIMITS, probes=None):
    """Summed squared amount by which the field fails to stay negative at ``probes``
    (``feature_probes``), per hundred probes.

    A wall thinner than the feature size shows as a probe at or beyond its far surface. The
    probes are held fixed, so the gradient acts on the field there: it pushes the far wall away.
    ``probes=None`` finds them from ``field``, which only works outside a ``jax.grad``.
    """
    probes = feature_probes(field, config, limits) if probes is None else probes
    return 0.01 * jnp.sum(jax.nn.relu(field(probes) + 0.25) ** 2)


# ---- topology -----------------------------------------------------------------------------

def connected_bodies(field: Field, config: sdf.SDFConfig, spacing: float = 0.5) -> tuple[int, bool]:
    """``(number of separate solid pieces, whether one piece touches both mounting faces)``.

    On a voxel grid, face-connected. A valid specimen gives ``(1, True)``.

    Resolution: ``spacing``. Two face-adjacent cell centres are at most ``spacing`` apart along
    any direction, so a path of solid cells cannot step over a planar gap at least that wide,
    whatever its orientation: every cut of 0.5 mm or more separates the pieces here (measured
    on random oblique cuts: 20 of 20 at 0.5, 0.6, 0.8 and 1.0 mm; 9 of 20 at 0.4 mm; 0 of 20
    at 0.3 mm). A narrower crack can be missed, and is then reported as one piece. In the other direction, a solid bridge thinner than ``spacing`` can be read
    as a break: a false alarm, never a false pass. The mesh an assessment simulates is checked
    for being in one piece as well (``optimize_geometry.assess_design``).
    """
    low, high = config.envelope_bounds
    # Lateral padding so a piece outside the envelope is still seen; no padding along z, so the
    # first and last slices of cell centres sit just inside the two mounting faces.
    pad = np.array([spacing, spacing, 0.0])
    grid = _grid(low - pad, high + pad, spacing)
    inside = np.asarray(field(jnp.asarray(grid.reshape(-1, 3)))).reshape(grid.shape[:3]) < 0.0
    labels, count = ndimage.label(inside)
    bottom, top = set(np.unique(labels[:, :, 0])) - {0}, set(np.unique(labels[:, :, -1])) - {0}
    return int(count), bool(bottom & top)


# ---- mechanics (need a rollout) -----------------------------------------------------------

def designable_tets(config: sdf.SDFConfig, rest_positions: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Which tets lie in the part of the specimen the design can change: centroid further than
    the mounting zone from both mounting faces. Boolean, one per tet.

    The stretch limit is applied there. At the rim of a bonded face the strain of this model is
    singular: the largest stretch over *all* tets is set by the corner tets and grows without
    bound as the mesh is refined (the bar under the optimized trajectory: 1.38, 1.47, 1.53 at
    5, 2.5 and 1.6 mm), while over the designable part it converges (1.38, 1.35, 1.36). The
    mounting zones are the same in every design, so they do not distinguish designs either.
    """
    z = np.asarray(rest_positions)[np.asarray(tets), 2].mean(axis=1)
    return (z > config.mount_zone) & (z < config.length - config.mount_zone)


def max_principal_stretch(rest_positions: np.ndarray, tets: np.ndarray, positions: np.ndarray) -> float:
    """Largest principal stretch of any of ``tets`` over deformed configurations ``positions``
    ``(K, V, 3)``. Pass the tets the limit applies to (see ``designable_tets``)."""
    rest = rest_positions[tets]
    rest_edges = np.swapaxes(rest[:, 1:] - rest[:, :1], 1, 2)  # columns are edge vectors
    inverse = np.linalg.inv(rest_edges)
    worst = 0.0
    positions = np.asarray(positions)
    # ``positions`` may hold more nodes than ``rest_positions`` (the mid-edge nodes of ten-node
    # tets come after the corners): ``tets`` indexes corners, so the extra ones are not read.
    for frame in positions.reshape(-1, positions.shape[-2], 3):
        now = frame[tets]
        gradient = np.swapaxes(now[:, 1:] - now[:, :1], 1, 2) @ inverse
        worst = max(worst, float(np.linalg.svd(gradient, compute_uv=False)[:, 0].max()))
    return worst


# ---- everything mesh-free at once ---------------------------------------------------------

@dataclass(frozen=True)
class GeometryReport:
    mount_change: float
    envelope_margin: float
    volume_fraction: float
    minimum_feature: float
    bodies: int
    joins_faces: bool
    eikonal: float

    def violations(self, limits: Limits = LIMITS) -> list[str]:
        """The rules this geometry breaks, in words. Empty for a valid one."""
        out = []
        if self.mount_change > 1.0e-9:
            out.append(f"mounting interfaces changed (field differs from the bar's by {self.mount_change:.3g} mm there)")
        if self.envelope_margin < 0.0:
            out.append(f"outside the envelope (field is {self.envelope_margin:.3g} on its faces)")
        if not limits.volume_low <= self.volume_fraction <= limits.volume_high:
            out.append(f"volume {100 * self.volume_fraction:.1f}% of the bar's, outside "
                       f"{100 * limits.volume_low:.0f}% to {100 * limits.volume_high:.0f}%")
        if self.minimum_feature < limits.minimum_feature:
            out.append(f"a feature {self.minimum_feature:.2f} mm thick, under {limits.minimum_feature:g} mm")
        if self.bodies != 1 or not self.joins_faces:
            out.append(f"{self.bodies} separate pieces" + ("" if self.joins_faces else ", none joining the two faces"))
        if self.eikonal > limits.eikonal:
            out.append(f"far from a distance field (Eikonal error {self.eikonal:.3g}, limit {limits.eikonal:g})")
        return out


def eikonal_error(field: Field, config: sdf.SDFConfig, spacing: float = 2.0, band: float = 3.0) -> float:
    """Mean of ``(|grad phi| - 1)^2`` at grid points within ``band`` mm of the surface."""
    low, high = config.envelope_bounds
    grid = _grid(low, high, spacing).reshape(-1, 3)
    near = jnp.asarray(grid[np.abs(np.asarray(field(jnp.asarray(grid)))) < band])
    gradient = jax.vmap(jax.grad(lambda p: field(p[None])[0]))(near)
    return float(jnp.mean((jnp.linalg.norm(gradient, axis=1) - 1.0) ** 2))


def check_geometry(field: Field, config: sdf.SDFConfig) -> GeometryReport:
    """Every mesh-free check of one geometry."""
    bodies, joins = connected_bodies(field, config)
    return GeometryReport(
        mount_change=mounts_unchanged(field, config),
        envelope_margin=envelope_margin(field, config),
        volume_fraction=volume_fraction(field, config),
        minimum_feature=minimum_feature(field, config),
        bodies=bodies,
        joins_faces=joins,
        eikonal=eikonal_error(field, config),
    )


def geometry_penalty(config: sdf.SDFConfig, params, limits: Limits = LIMITS, *, eikonal_weight: float = 1.0,
                     key=None, probes=None):
    """The differentiable penalties of the neural field, summed: zero for a valid, well-behaved one.

    Volume band, envelope and feature size, each a squared shortfall, plus the Eikonal
    regularizer at random points of the envelope. To differentiate it, pass ``probes``
    (``feature_probes`` of the current field, computed outside the gradient).
    """
    field = field_of(config, params)
    key = jax.random.PRNGKey(0) if key is None else key
    return (volume_penalty(field, config, limits) + envelope_penalty(field, config)
            + feature_penalty(field, config, limits, probes)
            + eikonal_weight * sdf.eikonal_loss(config, params, sdf.sample_envelope(config, key, 2000)))


def trajectory_stretch(specimen, spline, solver=None, config: sdf.SDFConfig | None = None) -> float:
    """Largest principal stretch along a trajectory (one rollout): over the designable part of
    the specimen when ``config`` is given (``designable_tets``), else over every tet."""
    from diff_mat_char.experiment_design import rollout

    problem = specimen.problem
    rest = specimen.rest_positions
    tets = np.asarray(problem.mesh.tets)[:, :4]  # of a ten-node tet, its corners: the affine part
    if config is not None:
        tets = tets[designable_tets(config, rest, tets)]
    targets = spline.targets(rest[specimen.moving_vertices], specimen.moving_center, float(problem.solver.dt))
    run = rollout.roll_out(specimen, targets, solver)
    return max_principal_stretch(rest, tets, run.positions)


# ---- the mechanical limits as costs, for ``information_gradient`` -------------------------

def wrench_limit_cost(wrench_limits, target: float = 0.97, weight: float = 1.0):
    """A JAX cost of the wrench trajectory ``(K, 6)``: ``weight`` times the summed squared amount
    by which any component's use of its limit exceeds ``target``. Zero when all stay under it."""
    limits = jnp.asarray(wrench_limits)

    def cost(wrenches):
        return weight * jnp.sum(jax.nn.relu(jnp.abs(wrenches) / limits - target) ** 2)
    return cost


def wrench_usage(wrenches, wrench_limits) -> np.ndarray:
    """Largest use of each wrench limit over a trajectory, as a fraction of it, ``(6,)``."""
    return np.abs(np.asarray(wrenches)).max(axis=0) / np.asarray(wrench_limits)


def _largest_stretch(rest, now):
    """Largest principal stretch of tets with rest corners ``rest`` and deformed ``now``, ``(N, 4, 3)``."""
    rest_edges = jnp.swapaxes(rest[:, 1:] - rest[:, :1], 1, 2)
    gradient = jnp.swapaxes(now[:, 1:] - now[:, :1], 1, 2) @ jnp.linalg.inv(rest_edges)
    cauchy_green = jnp.swapaxes(gradient, 1, 2) @ gradient
    return jnp.sqrt(jnp.linalg.eigvalsh(cauchy_green)[:, -1])


def stretch_cost(tets, target: float = 1.4, weight: float = 1.0):
    """A cost of the deformed states for ``log_det_shape_gradient``: ``weight`` times the summed
    squared amount by which any tet's largest principal stretch exceeds ``target``, over all
    steps. Returns ``(value, d / d positions (K, V, 3), d / d rest (V, 3))``.

    Only the tets over the target enter the differentiated expression: at an undeformed tet the
    principal stretches coincide and the largest one has no derivative.
    """
    tets = np.asarray(tets)

    @jax.jit
    def value_and_gradients(rest_corners, now_corners):
        return jax.value_and_grad(
            lambda r, n: weight * jnp.sum(jax.nn.relu(_largest_stretch(r, n) - target) ** 2), argnums=(0, 1))(
                rest_corners, now_corners)

    def cost(positions, rest):
        positions, rest = np.asarray(positions), np.asarray(rest)
        rest_corners = rest[tets]
        inverse = np.linalg.inv(np.swapaxes(rest_corners[:, 1:] - rest_corners[:, :1], 1, 2))
        d_positions, d_rest, total = np.zeros(positions.shape), np.zeros(rest.shape), 0.0
        steps, which = [], []
        for k, frame in enumerate(positions):
            now = frame[tets]
            gradient = np.swapaxes(now[:, 1:] - now[:, :1], 1, 2) @ inverse
            over = np.nonzero(np.linalg.svd(gradient, compute_uv=False)[:, 0] > target)[0]
            steps.append(np.full(over.size, k))
            which.append(over)
        steps, which = np.concatenate(steps), np.concatenate(which)
        if which.size:
            # Pad to a power of two so the compiled function is reused across calls. The padding
            # is a tet shrunk unequally along the axes: under any target, and with distinct
            # principal stretches, so it adds nothing and differentiates cleanly.
            size = 1 << int(np.ceil(np.log2(which.size)))
            pad = np.repeat(rest_corners[:1], size - which.size, axis=0)
            rest_in = np.concatenate([rest_corners[which], pad])
            now_in = np.concatenate([positions[steps[:, None], tets[which]], pad * np.array([0.5, 0.6, 0.7])])
            value, (g_rest, g_now) = value_and_gradients(jnp.asarray(rest_in), jnp.asarray(now_in))
            total = float(value)
            np.add.at(d_rest, tets[which], np.asarray(g_rest)[:which.size])
            np.add.at(d_positions, (steps[:, None], tets[which]), np.asarray(g_now)[:which.size])
        return total, d_positions, d_rest
    return cost
