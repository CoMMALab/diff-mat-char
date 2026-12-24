"""A free-form-deformation backend: the bar carried by a B-spline control lattice.

A lattice of control points surrounds the designable span of the bar. Each control point has a
displacement ``d_ijk`` (three components, mm), and a point of the bar at lattice coordinates
``(u, v, w)`` moves by

    X' = X + sum_ijk B_i(u) B_j(v) B_k(w) d_ijk,

with clamped cubic B-splines in each direction. The design variables are the displacements of
the free control points; all zero is the bar. The map is *linear* in the design, so its
Jacobian is a constant matrix.

**Lattice resolution** (``Lattice``): 4 x 4 control points across the 20 mm section and 10
layers along the 60 mm between the mounting zones.

* Across: four points per direction is one cubic patch over the section, the fewest a cubic
  spline allows. It can taper, shear, bend, bulge and twist a section; it cannot put two
  separate features across 20 mm, which the 4 mm feature limit would barely admit anyway.
* Along: ten layers give seven knot intervals of 8.6 mm, finer than the spline-section
  backend's 12 mm and about the 10 mm over which the neural field's mounting mask rises.
* The two layers nearest each mounting zone are fixed at zero displacement, so the
  displacement and its first derivative along the axis vanish where the lattice meets the
  mounting zones: the zones, and the mounting faces in them, do not move, and the join is
  smooth. That leaves 6 free layers: 4 x 4 x 6 x 3 = 288 design variables.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

from diff_mat_char.geometry_design import backend as backends
from diff_mat_char.geometry_design import constraints, sdf


@dataclasses.dataclass(frozen=True)
class Lattice:
    across: int = 4  # control points over the section, each of x and y
    along: int = 10  # control layers over the span between the mounting zones
    fixed: int = 2  # layers held at zero at each end of the span


@dataclasses.dataclass(frozen=True)
class Range:
    """The designs the backend accepts."""

    #: mm, of any control point, any component. Not an inversion bound (``gradient`` is) and not
    #: a geometric one: on the primary candidate 5.40 mm of control displacement moves the
    #: surface 2.59 mm, so about 10.4 mm reaches the envelope's 5 mm clearance, and from there
    #: the envelope and feature checks are what refuse a design. Was 6 mm until Thrust 5, with
    #: no measurement behind it (``docs/thrust5-progress.md``, "After the steps").
    displacement: float = 12.0
    #: Largest size (spectral norm) of the displacement gradient anywhere in the bar. Below 1
    #: the continuous map cannot invert; the bound is lower because straight-edged elements
    #: stop following the map earlier (measured: see ``docs/thrust4-progress.md``, step 4).
    gradient: float = 0.5


def _clamped(low: float, high: float, count: int):
    """Knots of a clamped uniform cubic B-spline with ``count`` control values on ``[low, high]``."""
    return np.concatenate([[low] * 3, np.linspace(low, high, count - 2), [high] * 3])


def _basis(x: np.ndarray, low: float, high: float, count: int, derivative: bool = False) -> np.ndarray:
    """Basis values (or first derivatives) at ``x`` clipped to ``[low, high]``: ``(len(x), count)``.

    Outside the span the values are those at its end (so a point there moves with the end of
    the lattice) and the derivatives are zero.
    """
    spline = BSpline(_clamped(low, high, count), np.eye(count), 3)
    x = np.asarray(x, dtype=float)
    inside = np.clip(x, low, high)
    if not derivative:
        return spline(inside)
    values = spline.derivative()(inside)
    values[(x < low) | (x > high)] = 0.0
    return values


class FreeFormDeformation(backends.MapBackend):
    """A clamped cubic B-spline lattice over the bar's designable span."""

    name = "free-form deformation"

    def __init__(self, config: sdf.SDFConfig = sdf.SDFConfig(), lattice: Lattice = Lattice(), limits: Range = Range()):
        super().__init__(config)
        self.lattice, self.range = lattice, limits
        self.free_layers = lattice.along - 2 * lattice.fixed
        self.shape = (lattice.across, lattice.across, self.free_layers, 3)
        self.size = int(np.prod(self.shape))
        half = config.half_extents
        self._box = ((-half[0], half[0]), (-half[1], half[1]), (config.mount_zone, config.length - config.mount_zone))
        # Gauss points for the volume: five per knot interval and direction integrate the
        # determinant of a tricubic map exactly within an interval.
        nodes, weights = np.polynomial.legendre.leggauss(5)

        def rule(low, high, intervals):
            edges = np.linspace(low, high, intervals + 1)
            centre, half_width = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
            return ((centre[:, None] + half_width[:, None] * nodes[None, :]).reshape(-1),
                    (half_width[:, None] * weights[None, :]).reshape(-1))

        axes = [rule(*self._box[0], lattice.across - 3), rule(*self._box[1], lattice.across - 3),
                rule(*self._box[2], lattice.along - 3)]
        grid = np.stack(np.meshgrid(*(a[0] for a in axes), indexing="ij"), axis=-1).reshape(-1, 3)
        measure = np.einsum("i,j,k->ijk", *(a[1] for a in axes)).reshape(-1)
        self._quadrature = (self._gradient_weights(grid), jnp.asarray(measure))
        self._span_volume = float(np.prod([high - low for low, high in self._box]))
        # Points on the four side faces over the span, 1 mm apart, in opposite pairs.
        self._faces = self._face_samples(1.0)

    # ---- the lattice ---------------------------------------------------------------------------

    def _axis_bases(self, points: np.ndarray, derivative: int | None = None):
        across, along = self.lattice.across, self.lattice.along
        counts = (across, across, along)
        bases = [_basis(points[:, axis], *self._box[axis], counts[axis], derivative == axis) for axis in range(3)]
        bases[2] = bases[2][:, self.lattice.fixed: along - self.lattice.fixed]  # the fixed layers are zero
        return bases

    def _weights(self, points: np.ndarray, derivative: int | None = None) -> jnp.ndarray:
        """``(N, across * across * free layers)``: each free control point's weight at ``points``
        (or the derivative of that weight along one axis)."""
        points = np.asarray(points, dtype=float)
        bx, by, bz = self._axis_bases(points, derivative)
        return jnp.asarray(np.einsum("ni,nj,nk->nijk", bx, by, bz).reshape(len(points), -1))

    def _gradient_weights(self, points: np.ndarray):
        return tuple(self._weights(points, axis) for axis in range(3))

    def _control(self, design):
        return jnp.asarray(design).reshape(-1, 3)

    # ---- the map -------------------------------------------------------------------------------

    def transform(self, points, design):
        """The bar's points ``(N, 3)`` under the design: linear in the design."""
        return points + self._weights(np.asarray(points)) @ self._control(design)

    def _gradients(self, weights, design):
        """Displacement gradients ``(N, 3, 3)``, ``[n, i, j] = d u_i / d X_j``."""
        control = self._control(design)
        return jnp.stack([w @ control for w in weights], axis=2)

    def local_volume(self, points: np.ndarray, design) -> np.ndarray:
        gradients = self._gradients(self._gradient_weights(np.asarray(points)), design)
        return np.asarray(jnp.linalg.det(jnp.eye(3) + gradients))

    # ---- volume, checks, penalties --------------------------------------------------------------

    def _volume(self, design):
        weights, measure = self._quadrature
        determinant = jnp.linalg.det(jnp.eye(3) + self._gradients(weights, design))
        # The mounting zones keep their volume; the span's is the integral of the determinant.
        return 1.0 + (jnp.sum(measure * determinant) - self._span_volume) / self.frame.bar_volume

    def volume(self, design: np.ndarray) -> tuple[float, np.ndarray]:
        """Volume as a fraction of the bar's and its gradient: the integral of the map's
        determinant by Gauss quadrature, exact for this piecewise polynomial map."""
        value, gradient = jax.value_and_grad(self._volume)(jnp.asarray(design))
        return float(value), np.asarray(gradient)

    def _face_samples(self, spacing: float):
        (x0, x1), (y0, y1), (z0, z1) = self._box
        z = np.linspace(z0, z1, int(round((z1 - z0) / spacing)) + 1)
        out = []
        for axis, (low, high), (other_low, other_high) in ((0, (x0, x1), (y0, y1)), (1, (y0, y1), (x0, x1))):
            other = np.linspace(other_low, other_high, int(round((other_high - other_low) / spacing)) + 1)
            grid = np.stack(np.meshgrid(other, z, indexing="ij"), axis=-1).reshape(-1, 2)
            pair = []
            for value in (low, high):
                points = np.zeros((len(grid), 3))
                points[:, axis], points[:, 1 - axis], points[:, 2] = value, grid[:, 0], grid[:, 1]
                pair.append((jnp.asarray(points), self._weights(points)))
            out.append(tuple(pair))
        return out

    def _moved_faces(self, design):
        control = self._control(design)
        return [tuple(points + weights @ control for points, weights in pair) for pair in self._faces]

    def _envelope_margin(self, design):
        half = 0.5 * self.frame.envelope
        return jnp.min(jnp.stack([jnp.min(half - jnp.max(jnp.abs(face[:, :2]), axis=1))
                                  for pair in self._moved_faces(design) for face in pair]))

    def minimum_feature(self, design) -> float:
        """Smallest distance between the two faces of an opposite pair, mm: sampled 1 mm apart
        on each face, nearest sample to nearest sample (so it reads at most about 0.03 mm over
        a 4 mm wall, and a thin region narrower than about 1 mm across may be missed)."""
        smallest = np.inf
        for first, second in self._moved_faces(design):
            distance, _ = cKDTree(np.asarray(second)).query(np.asarray(first))
            smallest = min(smallest, float(distance.min()))
        return smallest

    def gradient_size(self, design) -> float:
        """Largest spectral norm of the displacement gradient at the volume's Gauss points."""
        gradients = np.asarray(self._gradients(self._quadrature[0], design))
        return float(np.linalg.norm(gradients, ord=2, axis=(1, 2)).max())

    def report(self, design: np.ndarray) -> constraints.GeometryReport:
        """The mesh-free checks. Mounting faces and topology are the bar's by construction."""
        return constraints.GeometryReport(
            mount_change=0.0, envelope_margin=float(self._envelope_margin(design)),
            volume_fraction=self.volume(design)[0], minimum_feature=self.minimum_feature(design),
            bodies=1, joins_faces=True, eikonal=0.0)

    def out_of_range(self, design) -> str:
        largest = float(np.abs(np.asarray(design)).max()) if self.size else 0.0
        if largest > self.range.displacement:
            return f"a control point displaced by {largest:.2f} mm, over {self.range.displacement:g}"
        size = self.gradient_size(design)
        if size > self.range.gradient:
            return f"a displacement gradient of size {size:.2f}, over {self.range.gradient:g}"
        return ""

    def penalties(self, options):
        """``penalty(design) -> (value, gradient)``: volume band, envelope and feature size, each
        aimed inside its limit by ``options``' margins, and the edges of the accepted range."""
        limits = options.hard_limits
        margin = min(options.volume_margin, (limits.volume_high - limits.volume_low) / 3.0)
        low, high = limits.volume_low + margin, limits.volume_high - margin
        feature = limits.minimum_feature + options.feature_margin
        accepted = self.range
        half = 0.5 * self.frame.envelope

        def total(design):
            relu = jax.nn.relu
            fraction = self._volume(design)
            band = relu(fraction - high) ** 2 + relu(low - fraction) ** 2
            faces = self._moved_faces(design)
            # 1 mm of clearance to the envelope, as the field's penalty keeps.
            envelope = sum(jnp.mean(relu(1.0 - (half - jnp.max(jnp.abs(face[:, :2]), axis=1))) ** 2)
                           for pair in faces for face in pair)
            # Each face sample against its partner straight across the section.
            thin = sum(jnp.mean(relu(feature - jnp.sqrt(jnp.sum((second - first) ** 2, axis=1) + 1e-12)) ** 2)
                       for first, second in faces)
            gradients = self._gradients(self._quadrature[0], design)
            # A smooth stand-in for the spectral norm the range is stated in: the Schatten 8-norm,
            # between 1 and 3^(1/8) = 1.15 times it. (The Frobenius norm used until Thrust 5 reads
            # up to 1.73 times it: 0.462 on the primary candidate, whose spectral norm is 0.383,
            # so the penalty acted well inside the accepted range.)
            squared = jnp.einsum("nki,nkj->nij", gradients, gradients)
            fourth = squared @ squared
            size = (jnp.einsum("nij,nji->n", fourth, fourth) + 1e-24) ** 0.125
            edge = (jnp.mean(relu(size - 0.9 * accepted.gradient) ** 2)
                    + jnp.mean(relu(jnp.abs(design) - 0.9 * accepted.displacement) ** 2))
            return (options.volume_weight * band + options.envelope_weight * envelope
                    + options.feature_weight * thin + 100.0 * options.envelope_weight * edge)

        compiled = jax.jit(jax.value_and_grad(total))

        def penalty(design: np.ndarray):
            value, gradient = compiled(jnp.asarray(design))
            return float(value), np.asarray(gradient)

        return penalty
