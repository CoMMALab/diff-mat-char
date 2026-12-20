"""Six-DoF motion of the driven fixture: a pose spline and the vertex targets it prescribes.

A pose is ``(translation, rotation vector)``, six numbers. It moves a point ``X`` of the
driven face to

    b(X) = c0 + translation + exp([rotation]x) (X - c0)

where ``c0`` is the centre of the face at rest: the fixture rotates about the point the
sensor frame sits on and that point is carried by the translation. Everything here is JAX,
so a pose trajectory is differentiable in its control points.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

#: Uniform cubic B-spline basis: a segment is ``[t^3, t^2, t, 1] @ BASIS @ four control points``.
_BASIS = jnp.array(
    [[-1.0, 3.0, -3.0, 1.0],
     [3.0, -6.0, 3.0, 0.0],
     [-3.0, 0.0, 3.0, 0.0],
     [1.0, 4.0, 1.0, 0.0]]
) / 6.0


def rotation_matrix(rotation_vector):
    """``exp([w]x)`` by Rodrigues' formula, for ``(..., 3)`` rotation vectors; smooth at zero."""
    w = jnp.asarray(rotation_vector)
    angle_sq = jnp.sum(w * w, axis=-1)[..., None, None]
    small = angle_sq < 1.0e-12
    safe = jnp.where(small, 1.0, angle_sq)
    angle = jnp.sqrt(safe)
    # sin(a)/a and (1 - cos(a))/a^2, with their series where the angle vanishes.
    a = jnp.where(small, 1.0 - angle_sq / 6.0, jnp.sin(angle) / angle)
    b = jnp.where(small, 0.5 - angle_sq / 24.0, (1.0 - jnp.cos(angle)) / safe)
    zero = jnp.zeros_like(w[..., 0])
    skew = jnp.stack(
        [jnp.stack([zero, -w[..., 2], w[..., 1]], axis=-1),
         jnp.stack([w[..., 2], zero, -w[..., 0]], axis=-1),
         jnp.stack([-w[..., 1], w[..., 0], zero], axis=-1)],
        axis=-2,
    )
    return jnp.eye(3, dtype=w.dtype) + a * skew + b * (skew @ skew)


def rigid_targets(poses, rest_points, center):
    """Where each rest point is carried by each pose: ``(K, 6)`` and ``(M, 3)`` give ``(K, M, 3)``."""
    poses = jnp.asarray(poses)
    center = jnp.asarray(center)
    arms = jnp.asarray(rest_points) - center
    rotations = rotation_matrix(poses[:, 3:])
    return center + poses[:, None, :3] + jnp.einsum("kij,mj->kmi", rotations, arms)


@dataclass(frozen=True)
class PoseSpline:
    """A cubic B-spline pose trajectory that starts at rest and ends at rest.

    ``control`` is ``(n, 6)``: translations in mm, rotation vectors in rad. The curve starts
    at the zero pose with zero velocity and acceleration, is shaped by the control points in
    order, and ends at the last one with zero velocity. It does not pass through the interior
    control points; it stays inside their convex hull, which makes bounds on the control
    points bounds on the pose.
    """

    control: jnp.ndarray
    duration: float

    def _padded(self):
        control = jnp.asarray(self.control)
        if control.ndim != 2 or control.shape[1] != 6:
            raise ValueError(f"control must have shape (n, 6), got {control.shape}")
        start = jnp.zeros((3, 6), dtype=control.dtype)
        return jnp.concatenate([start, control, control[-1:], control[-1:]], axis=0)

    def poses(self, times):
        """Poses ``(K, 6)`` at ``times`` (s); times outside ``[0, duration]`` are held at the ends."""
        padded = self._padded()
        segments = padded.shape[0] - 3
        s = jnp.clip(jnp.asarray(times) / self.duration, 0.0, 1.0) * segments
        index = jnp.clip(jnp.floor(s).astype(jnp.int32), 0, segments - 1)
        t = s - index
        powers = jnp.stack([t**3, t**2, t, jnp.ones_like(t)], axis=-1)  # (K, 4)
        window = padded[index[:, None] + jnp.arange(4)]  # (K, 4, 6)
        return jnp.einsum("ka,ab,kbj->kj", powers, _BASIS, window)

    def step_times(self, dt: float) -> np.ndarray:
        """End-of-step times covering the trajectory: ``dt, 2 dt, ..., >= duration``."""
        steps = int(np.ceil(self.duration / dt - 1.0e-9))
        return dt * np.arange(1, steps + 1)

    def targets(self, rest_points, center, dt: float):
        """Driven-vertex positions at the end of every step, ``(K, M, 3)``."""
        return rigid_targets(self.poses(self.step_times(dt)), rest_points, center)
