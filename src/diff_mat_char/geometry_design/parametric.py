"""A parametric geometry backend: the bar's cross-section varied along its axis by splines.

Each cross-section of the bar (a 20 mm square at height ``z``) is scaled to half-widths
``a(z)`` and ``b(z)``, turned by ``psi(z)`` about the axis and moved to ``(cx(z), cy(z))``:

    X' = (cx(z), cy(z), z) + R_z(psi(z)) (a(z) / a0 * x, b(z) / a0 * y, 0),      a0 = 10 mm.

Five functions of ``z``, each a clamped cubic B-spline over the span between the mounting
zones times the mounting mask of ``sdf`` (zero within a mounting zone, one mid-span), so the
two mounting faces and the zones behind them are the bar's whatever the design. The design
variables are the splines' control values as *departures from the bar*: ``a - a0`` and
``b - a0`` in mm, ``cx`` and ``cy`` in mm, ``psi`` in radians; all zero is the bar, and
``a = b = w(z)`` with the rest zero is a plain taper.

It is a smooth map of the bar (``backend.MapBackend``), so the rest-position adjoint is reused
unchanged, and several things are exact that a field can only sample: ``z`` is not moved, so
the map's Jacobian determinant is ``a b / a0^2`` and the volume is an integral over ``z``;
the topology is the bar's; the thinnest wall is ``2 min(a, b)``.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline

from diff_mat_char.geometry_design import backend as backends
from diff_mat_char.geometry_design import constraints, sdf

#: The five functions, in the order their control values are stored.
FUNCTIONS = ("a", "b", "cx", "cy", "psi")


@dataclasses.dataclass(frozen=True)
class Range:
    """The designs the backend accepts. Lengths in mm, the twist in radians."""

    half_width_low: float = 2.5  # a, b: above half the minimum feature size (4 mm)
    half_width_high: float = 14.0  # inside the 30 mm envelope
    offset: float = 4.0  # |cx|, |cy|
    twist: float = 0.6  # |psi|, about 34 degrees
    #: Largest rate at which a corner of the cross-section may move sideways along the axis
    #: (mm per mm). The map itself never inverts (its determinant is ``a b / a0^2``), but
    #: straight-edged elements do where the section changes sharply: over random and
    #: alternating designs on 5, 2.5 and 1.6 mm meshes, the worst element keeps 0.39 of the
    #: volume the map gives it at a rate of 0.5, 0.21 at 0.75, and inverts at 1.0.
    shear: float = 0.5


def _basis(z: np.ndarray, low: float, high: float, count: int) -> np.ndarray:
    """Clamped uniform cubic B-spline basis at ``z`` (clipped to ``[low, high]``): ``(len(z), count)``."""
    interior = np.linspace(low, high, count - 2)
    knots = np.concatenate([[low] * 3, interior, [high] * 3])
    inside = np.clip(np.asarray(z, dtype=float), low, high)
    return np.stack([BSpline.basis_element(knots[i:i + 5], extrapolate=False)(inside) for i in range(count)], axis=1)


class SectionSpline(backends.MapBackend):
    """Spline cross-sections ``a(z), b(z), cx(z), cy(z), psi(z)``: ``5 * controls`` design variables."""

    name = "section splines"

    def __init__(self, config: sdf.SDFConfig = sdf.SDFConfig(), controls: int = 8, limits: Range = Range()):
        super().__init__(config)
        self.controls = controls
        self.size = len(FUNCTIONS) * controls
        self.range = limits
        self.half_width = float(config.half_extents[0])
        self._span = (config.mount_zone, config.length - config.mount_zone)
        # A fine set of stations along the axis for the integrals and the mesh-free checks.
        self._stations = np.linspace(0.0, config.length, 801)
        self._station_basis = jnp.asarray(self._masked_basis(self._stations))

    # ---- the five functions -------------------------------------------------------------------

    def _masked_basis(self, z: np.ndarray) -> np.ndarray:
        """Basis times the mounting mask at heights ``z``: ``(len(z), controls)``."""
        basis = np.nan_to_num(_basis(z, *self._span, self.controls))
        # ``basis_element`` is zero at the very end of the last interval: close the partition.
        basis[np.asarray(z) >= self._span[1], -1] = 1.0
        return basis * self._mask(np.asarray(z, dtype=float))[:, None]

    def _mask(self, z: np.ndarray) -> np.ndarray:
        """``sdf.mount_mask`` at heights ``z``, in NumPy (heights are constants of a mesh, and
        this is evaluated while JAX traces the map)."""
        config = self.frame

        def smoothstep(t):
            t = np.clip(t, 0.0, 1.0)
            return t * t * t * (t * (6.0 * t - 15.0) + 10.0)

        return (smoothstep((z - config.mount_zone) / config.transition)
                * smoothstep((config.length - config.mount_zone - z) / config.transition))

    def functions(self, design, basis):
        """``(a, b, cx, cy, psi)`` at the heights of ``basis``."""
        control = jnp.asarray(design).reshape(len(FUNCTIONS), self.controls)
        values = basis @ control.T
        return (self.half_width + values[:, 0], self.half_width + values[:, 1], values[:, 2], values[:, 3], values[:, 4])

    def profile(self, design, stations: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """The five functions along the axis, for plots and reports."""
        stations = self._stations if stations is None else np.asarray(stations)
        basis = self._station_basis if stations is self._stations else jnp.asarray(self._masked_basis(stations))
        return {"z": stations, **{name: np.asarray(value) for name, value in zip(FUNCTIONS, self.functions(design, basis))}}

    # ---- the map ------------------------------------------------------------------------------

    def transform(self, points, design):
        """The bar's points ``(N, 3)`` under the design. JAX; the identity in the mounting zones."""
        basis = jnp.asarray(self._masked_basis(np.asarray(points)[:, 2]))
        return self._transform(points, design, basis)

    def _transform(self, points, design, basis):
        a, b, cx, cy, psi = self.functions(design, basis)
        # x (1 + (a - a0) / a0), not x a / a0: exactly x where the design does not act.
        x = points[:, 0] + points[:, 0] * (a - self.half_width) / self.half_width
        y = points[:, 1] + points[:, 1] * (b - self.half_width) / self.half_width
        cosine, sine = jnp.cos(psi), jnp.sin(psi)
        return jnp.stack([cx + cosine * x - sine * y, cy + sine * x + cosine * y, points[:, 2]], axis=1)

    # ---- volume, checks, penalties -------------------------------------------------------------

    def _volume(self, design):
        a, b, *_ = self.functions(design, self._station_basis)
        return jnp.trapezoid(a * b, jnp.asarray(self._stations)) / (self.half_width ** 2 * self.frame.length)

    def volume(self, design: np.ndarray) -> tuple[float, np.ndarray]:
        """Volume as a fraction of the bar's, and its gradient: exact, the integral of ``a b``."""
        value, gradient = jax.value_and_grad(self._volume)(jnp.asarray(design))
        return float(value), np.asarray(gradient)

    def _envelope_margin(self, design):
        """Smallest distance from a cross-section's corner to the envelope's wall, over the axis."""
        a, b, cx, cy, psi = self.functions(design, self._station_basis)
        cosine, sine = jnp.cos(psi), jnp.sin(psi)
        extent_x = jnp.abs(cx) + jnp.abs(cosine) * a + jnp.abs(sine) * b
        extent_y = jnp.abs(cy) + jnp.abs(sine) * a + jnp.abs(cosine) * b
        return 0.5 * self.frame.envelope - jnp.maximum(extent_x, extent_y)

    def report(self, design: np.ndarray) -> constraints.GeometryReport:
        """The mesh-free checks. Mounting faces and connectivity hold by construction; the volume
        is exact; the thinnest wall is twice the smallest half-width (a section turned or moved
        along the axis is sheared, not thinned, at first order)."""
        a, b, *_ = self.functions(design, self._station_basis)
        return constraints.GeometryReport(
            mount_change=0.0, envelope_margin=float(jnp.min(self._envelope_margin(design))),
            volume_fraction=self.volume(design)[0], minimum_feature=float(2.0 * jnp.minimum(a, b).min()),
            bodies=1, joins_faces=True, eikonal=0.0)

    def _corners(self, design):
        """The four corners of every station's cross-section, ``(4, stations, 2)``."""
        a, b, cx, cy, psi = self.functions(design, self._station_basis)
        cosine, sine = jnp.cos(psi), jnp.sin(psi)
        return jnp.stack([jnp.stack([cx + cosine * sx * a - sine * sy * b, cy + sine * sx * a + cosine * sy * b], axis=1)
                          for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)])

    def _shear(self, design):
        """Rate at which each corner moves sideways along the axis, ``(4, stations - 1)``."""
        step = self._stations[1] - self._stations[0]
        moved = jnp.diff(self._corners(design), axis=1)
        # A corner that does not move (the mounting zones) has no direction of motion: the tiny
        # floor keeps the gradient of its zero rate defined (zero).
        return jnp.sqrt(jnp.sum(moved * moved, axis=2) + 1.0e-24) / step

    def shear(self, design) -> float:
        return float(jnp.max(self._shear(design)))

    def local_volume(self, points: np.ndarray, design) -> np.ndarray:
        """The map's Jacobian determinant at ``points`` ``(N, 3)``: ``a b / a0^2`` at their heights."""
        a, b, *_ = self.functions(design, jnp.asarray(self._masked_basis(np.asarray(points)[:, 2])))
        return np.asarray(a * b) / self.half_width ** 2

    def out_of_range(self, design) -> str:
        a, b, cx, cy, psi = (np.asarray(value) for value in self.functions(design, self._station_basis))
        limits = self.range
        rate = self.shear(design)
        if rate > limits.shear:
            return f"the section changes by {rate:.2f} mm per mm along the axis, over {limits.shear:g}"
        if min(a.min(), b.min()) < limits.half_width_low or max(a.max(), b.max()) > limits.half_width_high:
            return f"a half-width of {min(a.min(), b.min()):.2f} to {max(a.max(), b.max()):.2f} mm, outside the range"
        if max(np.abs(cx).max(), np.abs(cy).max()) > limits.offset:
            return f"an offset of {max(np.abs(cx).max(), np.abs(cy).max()):.2f} mm, outside the range"
        if np.abs(psi).max() > limits.twist:
            return f"a twist of {np.abs(psi).max():.2f} rad, outside the range"
        return ""

    def penalties(self, options):
        """``penalty(design) -> (value, gradient)``: volume band, envelope and feature size, each
        aimed inside its limit by ``options``' margins, and the edges of the accepted range."""
        limits = options.hard_limits
        margin = min(options.volume_margin, (limits.volume_high - limits.volume_low) / 3.0)
        low, high = limits.volume_low + margin, limits.volume_high - margin
        feature = limits.minimum_feature + options.feature_margin
        accepted = self.range

        def total(design):
            a, b, cx, cy, psi = self.functions(design, self._station_basis)
            fraction = self._volume(design)
            relu = jax.nn.relu
            band = relu(fraction - high) ** 2 + relu(low - fraction) ** 2
            # 1 mm of clearance to the envelope, as the field's penalty keeps.
            envelope = jnp.mean(relu(1.0 - self._envelope_margin(design)) ** 2)
            thin = jnp.mean(relu(feature - 2.0 * a) ** 2 + relu(feature - 2.0 * b) ** 2)
            # The last tenth of the accepted range costs, so a step stops short of its edge.
            edge = (jnp.mean(relu(jnp.abs(cx) - 0.9 * accepted.offset) ** 2 + relu(jnp.abs(cy) - 0.9 * accepted.offset) ** 2)
                    + 100.0 * jnp.mean(relu(jnp.abs(psi) - 0.9 * accepted.twist) ** 2)
                    + jnp.mean(relu(a - 0.95 * accepted.half_width_high) ** 2 + relu(b - 0.95 * accepted.half_width_high) ** 2))
            sharp = jnp.mean(relu(self._shear(design) - 0.9 * accepted.shear) ** 2)
            return (options.volume_weight * band + options.envelope_weight * envelope
                    + options.feature_weight * thin + options.envelope_weight * (edge + 100.0 * sharp))

        compiled = jax.jit(jax.value_and_grad(total))

        def penalty(design: np.ndarray):
            value, gradient = compiled(jnp.asarray(design))
            return float(value), np.asarray(gradient)

        return penalty
