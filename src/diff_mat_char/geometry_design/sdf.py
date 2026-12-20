"""The specimen as a residual neural signed-distance field.

    phi(X) = phi_box(X) + m(X) * f_theta(X)

``phi_box`` is the exact signed distance to the rectangular bar (negative inside). ``f_theta`` is
a small MLP, and ``m`` a smooth mask that is exactly zero within ``mount_zone`` of each mounting
face. So

* with the MLP's last layer at zero (how it starts) the specimen is exactly the bar;
* whatever the weights, the geometry within ``mount_zone`` of the two faces bonded to the
  fixtures is the bar's: the mounting interfaces cannot change.

The specimen is ``{X : phi(X) <= 0}``. Once the residual is non-zero ``phi`` is no longer an
exact distance, only a field whose zero level set is the boundary; ``eikonal_loss`` is the
regularizer that keeps it close to one.

Frame: the bar's axis is z, its fixed face at z = 0 and its driven face at z = ``length``; the
cross-section is centred on the axis. This is the frame of ``experiment_design.specimen``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class SDFConfig:
    """Everything about the field but its weights. Lengths in mm."""

    width: float = 20.0  # bar cross-section, x and y
    length: float = 80.0  # bar length, z
    #: The residual is zero within this distance of each mounting face.
    mount_zone: float = 10.0
    #: Beyond the mount zone the mask rises smoothly from 0 to 1 over this distance.
    transition: float = 10.0
    #: Cross-section of the design envelope (x and y); the sampling box for integrals.
    envelope: float = 30.0
    hidden: tuple[int, ...] = (32, 32, 32)

    @property
    def half_extents(self) -> np.ndarray:
        return np.array([0.5 * self.width, 0.5 * self.width, 0.5 * self.length])

    @property
    def center(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.5 * self.length])

    @property
    def bar_volume(self) -> float:
        return self.width * self.width * self.length

    @property
    def envelope_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        half = 0.5 * self.envelope
        return np.array([-half, -half, 0.0]), np.array([half, half, self.length])


def box_sdf(config: SDFConfig, x):
    """Exact signed distance from ``x`` ``(..., 3)`` to the bar; negative inside."""
    q = jnp.abs(x - config.center) - config.half_extents
    deepest = jnp.max(q, axis=-1)
    squared = jnp.sum(jnp.maximum(q, 0.0) ** 2, axis=-1)
    # Two branches, chosen so that the derivative is right ON the surface, where normals are
    # read: inside and on the bar the distance is the largest component of q (slope exactly 1
    # along the nearest face's normal); outside it is the length of the positive part. The
    # textbook one-line form, |max(q, 0)| + min(max q, 0), has the same values but puts two
    # kinks on the surface, where automatic differentiation returns half the normal, and takes
    # a square root of zero everywhere inside, whose derivative is 0 * inf.
    outside = deepest > 0.0
    return jnp.where(outside, jnp.sqrt(jnp.where(outside, squared, 1.0)), deepest)


def _smoothstep(t):
    """0 for t <= 0, 1 for t >= 1, and twice continuously differentiable in between."""
    t = jnp.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def mount_mask(config: SDFConfig, x):
    """The residual's weight: exactly 0 within ``mount_zone`` of either mounting face, 1 mid-span."""
    z = x[..., 2]
    low = _smoothstep((z - config.mount_zone) / config.transition)
    high = _smoothstep((config.length - config.mount_zone - z) / config.transition)
    return low * high


def init_params(config: SDFConfig, key) -> list[tuple[jnp.ndarray, jnp.ndarray]]:
    """MLP weights ``[(W, b), ...]``. Hidden layers are random; the last layer is zero.

    A zero last layer makes the residual vanish identically, so the field starts as the bar
    exactly, while leaving the gradient with respect to that layer non-zero: training moves.
    """
    sizes = (3, *config.hidden, 1)
    params = []
    for index, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, subkey = jax.random.split(key)
        last = index == len(sizes) - 2
        scale = 0.0 if last else jnp.sqrt(2.0 / fan_in)
        params.append((scale * jax.random.normal(subkey, (fan_out, fan_in)), jnp.zeros((fan_out,))))
    return params


def residual(config: SDFConfig, params, x):
    """The MLP ``f_theta`` at ``x`` ``(..., 3)``, in mm, on coordinates normalized to about [-1, 1]."""
    half = np.array([0.5 * config.envelope, 0.5 * config.envelope, 0.5 * config.length])
    h = (x - config.center) / half
    for weight, bias in params[:-1]:
        h = jax.nn.softplus(h @ weight.T + bias)
    weight, bias = params[-1]
    return (h @ weight.T + bias)[..., 0]


def phi(config: SDFConfig, params, x):
    """The field at ``x`` ``(..., 3)``: negative inside the specimen."""
    return box_sdf(config, x) + mount_mask(config, x) * residual(config, params, x)


def phi_gradient(config: SDFConfig, params, x):
    """Spatial gradient of the field at points ``(N, 3)``: the outward normal direction on the surface."""
    return jax.vmap(jax.grad(lambda point: phi(config, params, point)))(x)


def project_to_level_set(config: SDFConfig, params, points, iterations: int = 20) -> np.ndarray:
    """Move ``points`` ``(N, 3)`` onto ``phi = 0`` along the field's gradient (Newton on phi).

    For points already close to the surface this is the nearest surface point to first order.
    Returns a NumPy array; not for differentiation.
    """
    value_and_gradient = jax.jit(jax.vmap(jax.value_and_grad(lambda p: phi(config, params, p))))
    x = jnp.asarray(points)
    for _ in range(iterations):
        value, gradient = value_and_gradient(x)
        x = x - (value / jnp.sum(gradient * gradient, axis=1))[:, None] * gradient
    return np.array(x)  # a writable copy


def _smooth_heaviside(s, eps):
    """0 below -eps, 1 above eps, smooth between: the indicator of ``s > 0`` blurred over ``2 eps``."""
    t = jnp.clip(s / eps, -1.0, 1.0)
    return 0.5 * (1.0 + t + jnp.sin(jnp.pi * t) / jnp.pi)


def volume(config: SDFConfig, params, spacing: float = 0.5, smoothing: float | None = None):
    """Volume of the specimen, mm^3, by the midpoint rule on a grid over the design envelope.

    The indicator of the interior is blurred over ``smoothing`` (default: 1.5 grid spacings), which
    makes the result differentiable in the weights. No mesh is involved.
    """
    low, high = config.envelope_bounds
    counts = np.maximum(np.round((high - low) / spacing).astype(int), 1)
    cell = (high - low) / counts
    axes = [low[i] + cell[i] * (np.arange(counts[i]) + 0.5) for i in range(3)]
    points = jnp.asarray(np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3))
    eps = 1.5 * float(cell.max()) if smoothing is None else smoothing
    return jnp.sum(_smooth_heaviside(-phi(config, params, points), eps)) * float(np.prod(cell))


def sample_envelope(config: SDFConfig, key, count: int):
    """``count`` points uniform in the design envelope."""
    low, high = config.envelope_bounds
    return jnp.asarray(low) + jax.random.uniform(key, (count, 3)) * jnp.asarray(high - low)


def eikonal_loss(config: SDFConfig, params, points):
    """Mean of ``(|grad phi| - 1)^2`` over ``points``: zero for an exact distance field."""
    norms = jnp.linalg.norm(phi_gradient(config, params, points), axis=-1)
    return jnp.mean((norms - 1.0) ** 2)


def save(path, config: SDFConfig, params) -> None:
    """Write the field (configuration and weights) to one ``.npz``."""
    arrays = {}
    for index, (weight, bias) in enumerate(params):
        arrays[f"weight_{index}"] = np.asarray(weight)
        arrays[f"bias_{index}"] = np.asarray(bias)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, config_json=np.array(json.dumps(asdict(config))), layers=np.array(len(params)), **arrays)


def load(path) -> tuple[SDFConfig, list[tuple[jnp.ndarray, jnp.ndarray]]]:
    with np.load(path) as data:
        raw = json.loads(str(data["config_json"]))
        raw["hidden"] = tuple(raw["hidden"])
        params = [(jnp.asarray(data[f"weight_{i}"]), jnp.asarray(data[f"bias_{i}"]))
                  for i in range(int(data["layers"]))]
    return SDFConfig(**raw), params
