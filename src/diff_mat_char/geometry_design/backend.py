"""What a geometry representation must offer the shape optimizer, and the neural SDF as one.

``optimize_geometry`` climbs the information objective without knowing how the specimen's shape
is described. It talks to a *backend* (the representation) and to *realizations* (one mesh of a
design, able to follow the design at fixed connectivity):

``Backend``
    * ``frame``: the bar the specimen is cut from (``sdf.SDFConfig``): its dimensions, the
      mounting zones, the envelope. The same for every representation.
    * ``realize(design, edge_length=, quadratic=, dt=) -> Realization``: a conforming mesh made
      afresh from the design, as a simulation specimen. Used for the optimization mesh and,
      separately, for every validation and assessment mesh.
    * ``penalties(options) -> penalty``, with ``penalty(design) -> (value, gradient)``: the
      design's own soft constraints (volume, envelope, feature size, regularity), each aimed a
      little inside its hard limit.
    * ``report(design) -> constraints.GeometryReport``: the mesh-free hard checks.
    * ``volume(design) -> (fraction of the bar's volume, gradient)``: for equal-volume mode.
    * ``design_of(native)`` / ``native(design)``: between the flat vector of design variables
      the optimizer works in and whatever the representation stores (network weights, control
      points).

``Realization``
    * ``specimen``, ``points`` (element corners), ``tets`` (corner connectivity), ``boundary``
      (node indices whose motion measures a step).
    * ``nodes(design, check=True)``: corner rest positions of this mesh at ``design``; raises
      ``MotionError`` if the mesh cannot follow that far.
    * ``pull(design, rest_gradient)``: a gradient with respect to corner rest positions, pulled
      back to the design variables.
    * ``motion_jacobian(design)``: d boundary nodes / d design, ``(3 B, n)``: the metric in
      which the optimizer measures a step.
    * ``travel(nodes)``: how far the boundary has moved since the mesh was made (mm).

The information adjoint, the merit, the step control and the validation logic are shared
(``optimize_geometry``); nothing here touches them.

``NeuralSDF`` is the first backend: the residual neural signed distance field of ``sdf``, meshed
by dual contouring and fTetWild, its mesh moved with the level set by ``MeshMotion``. That is
piecewise-differentiable shape optimization with periodic remeshing: no gradient passes
through the contouring or the mesher.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from diff_mat_char.geometry_design import constraints, mesh_motion, sdf, tetmesh


class MotionError(RuntimeError):
    """A realization's mesh cannot follow the design this far."""


class NeuralSDFRealization:
    """One fTetWild mesh of a neural field, following the field's level set at fixed connectivity."""

    def __init__(self, backend: "NeuralSDF", design: np.ndarray, built: tetmesh.GeometrySpecimen):
        self.backend = backend
        self.built = built
        self.motion = mesh_motion.MeshMotion(backend.frame, backend.native(design), built.points, built.tets,
                                             built.boundary_vertices)
        self._jacobian: tuple[bytes, np.ndarray] | None = None

    @property
    def specimen(self):
        return self.built.specimen

    @property
    def points(self) -> np.ndarray:
        return self.built.points

    @property
    def tets(self) -> np.ndarray:
        return self.built.tets

    @property
    def boundary(self) -> np.ndarray:
        return self.motion.boundary

    def nodes(self, design: np.ndarray, check: bool = True) -> np.ndarray:
        try:
            return self.motion.positions(self.backend.native(design), check=check)
        except mesh_motion.MeshMotionError as error:
            raise MotionError(str(error)) from error

    def motion_jacobian(self, design: np.ndarray) -> np.ndarray:
        key = np.asarray(design).tobytes()
        if self._jacobian is None or self._jacobian[0] != key:
            self._jacobian = (key, self.motion.boundary_jacobian(self.backend.native(design)))
        return self._jacobian[1]

    def pull(self, design: np.ndarray, rest_gradient: np.ndarray) -> np.ndarray:
        on_boundary = self.motion.boundary_cotangent(rest_gradient)
        return self.motion_jacobian(design).T @ on_boundary.reshape(-1)

    def travel(self, nodes: np.ndarray) -> float:
        return self.motion.travel(nodes)


class NeuralSDF:
    """The residual neural signed distance field as a geometry backend."""

    name = "neural SDF"

    def __init__(self, config: sdf.SDFConfig, template=None):
        self.frame = config
        template = sdf.init_params(config, jax.random.PRNGKey(0)) if template is None else template
        flat, self._unravel = ravel_pytree(template)
        self.size = int(flat.shape[0])
        self._volume = None

    # ---- design variables --------------------------------------------------------------------

    def design_of(self, params) -> np.ndarray:
        return np.asarray(ravel_pytree(params)[0])

    def native(self, design):
        return self._unravel(jnp.asarray(design))

    def bar(self) -> np.ndarray:
        """The design that is the plain bar."""
        return self.design_of(sdf.init_params(self.frame, jax.random.PRNGKey(0)))

    # ---- meshes ------------------------------------------------------------------------------

    def realize(self, design: np.ndarray, *, edge_length: float, quadratic: bool, dt: float) -> NeuralSDFRealization:
        built = tetmesh.build_specimen(self.frame, self.native(design), edge_length=edge_length,
                                       grid_spacing=min(2.5, edge_length), dt=dt, quadratic=quadratic)
        return NeuralSDFRealization(self, design, built)

    def adopt(self, design: np.ndarray, built: tetmesh.GeometrySpecimen) -> NeuralSDFRealization:
        """A realization around a mesh that already exists."""
        return NeuralSDFRealization(self, design, built)

    # ---- the design's own constraints --------------------------------------------------------

    def report(self, design: np.ndarray) -> constraints.GeometryReport:
        return constraints.check_geometry(constraints.field_of(self.frame, self.native(design)), self.frame)

    def volume(self, design: np.ndarray) -> tuple[float, np.ndarray]:
        """Volume as a fraction of the bar's, and its gradient in the design variables.

        The same smoothed count on the same 0.5 mm grid as the hard check (``report``), so a
        design put on the bar's volume here passes that check. (A 1 mm grid disagreed with it
        by more than 1% on the irregular fields a long step produces.) Relative to the count
        of the bar's own field, 0.15% under the exact volume, so that the bar measures 1.
        """
        if self._volume is None:
            config = self.frame
            count = lambda params: constraints.field_volume(constraints.field_of(config, params), config, 0.5)
            reference = float(count(sdf.init_params(config, jax.random.PRNGKey(0))))
            self._volume = jax.jit(jax.value_and_grad(lambda params: count(params) / reference))
        value, gradient = self._volume(self.native(design))
        return float(value), np.asarray(ravel_pytree(gradient)[0])

    def penalties(self, options):
        """``penalty(design) -> (value, gradient in the design variables)``: the weighted
        penalties on the field, each aimed inside its limit by ``options``' margins."""
        config = self.frame
        limits = options.hard_limits
        # In equal-volume mode the band is narrower than the usual margin: keep the inner band
        # a third of the way in from each end.
        margin = min(options.volume_margin, (limits.volume_high - limits.volume_low) / 3.0)
        inner = dataclasses.replace(
            limits, volume_low=limits.volume_low + margin, volume_high=limits.volume_high - margin,
            minimum_feature=limits.minimum_feature + options.feature_margin)

        def total(params, probes, key):
            shape = constraints.field_of(config, params)
            return (options.volume_weight * constraints.volume_penalty(shape, config, inner)
                    + options.envelope_weight * constraints.envelope_penalty(shape, config)
                    + options.feature_weight * constraints.feature_penalty(shape, config, inner, probes)
                    + options.eikonal_weight * sdf.eikonal_loss(config, params, sdf.sample_envelope(config, key, 2000)))

        compiled = jax.jit(jax.value_and_grad(total))
        key = jax.random.PRNGKey(0)  # one fixed sample for the Eikonal term: the merit is deterministic

        def penalty(design: np.ndarray):
            params = self.native(design)
            probes = constraints.feature_probes(constraints.field_of(config, params), config, inner)
            # Padded with copies of its last point (deep in the mounting block, where the penalty
            # is zero) to a multiple of 4096, so the compiled penalty is reused from call to call.
            probes = jnp.concatenate([probes, jnp.repeat(probes[-1:], -len(probes) % 4096, axis=0)])
            value, gradient = compiled(params, probes, key)
            return float(value), np.asarray(ravel_pytree(gradient)[0])

        return penalty


# ---- backends that are a smooth map of the bar ------------------------------------------------

class MapRealization:
    """A mesh of the bar carried along by a smooth map ``X -> transform(X, design)``.

    Its connectivity never needs remaking for the map's sake (``remesh_travel`` is infinite):
    every node follows the design exactly. ``nodes`` refuses a design at which an element has
    lost four fifths of its volume or more.
    """

    #: Travel after which the optimizer must remake the mesh: never, for a map.
    remesh_travel = np.inf

    def __init__(self, backend: "MapBackend", design: np.ndarray, built: tetmesh.GeometrySpecimen):
        self.backend = backend
        self.reference = np.array(built.points)  # the bar's corner nodes
        self.tets = built.tets
        self.boundary = np.asarray(built.boundary_vertices)
        self._reference_volumes = tetmesh.tet_volumes(self.reference, self.tets)
        self.points = self._moved(design)
        self.specimen = built.specimen.with_rest_positions(self.points)
        self._start = self.points[self.boundary].copy()
        on_boundary = jnp.asarray(self.reference[self.boundary])
        everywhere = jnp.asarray(self.reference)
        self._jacobian = jax.jit(jax.jacfwd(lambda d: backend.transform(on_boundary, d).reshape(-1)))
        self._pull = jax.jit(lambda d, g: jax.vjp(lambda v: backend.transform(everywhere, v), d)[1](g)[0])

    def _moved(self, design) -> np.ndarray:
        return np.asarray(self.backend.transform(jnp.asarray(self.reference), jnp.asarray(design)))

    def nodes(self, design: np.ndarray, check: bool = True) -> np.ndarray:
        moved = self._moved(design)
        if check:
            problem = self.backend.out_of_range(design)
            if problem:
                raise MotionError(problem)
            ratio = self.volume_ratio(design, moved)
            if ratio < 0.2:
                raise MotionError(f"an element has {ratio:.2f} of the volume the map gives it")
        return moved

    def volume_ratio(self, design, moved: np.ndarray | None = None) -> float:
        """Smallest ratio, over the elements, of an element's volume to what the map's own
        Jacobian determinant at its centroid would give it: 1 for an affine map, below 1 where
        straight-edged elements cannot follow the map, negative where one has inverted."""
        moved = self._moved(design) if moved is None else moved
        centroids = self.reference[self.tets].mean(axis=1)
        expected = self._reference_volumes * self.backend.local_volume(centroids, design)
        return float((tetmesh.tet_volumes(moved, self.tets) / expected).min())

    def motion_jacobian(self, design: np.ndarray) -> np.ndarray:
        return np.asarray(self._jacobian(jnp.asarray(design)))

    def pull(self, design: np.ndarray, rest_gradient: np.ndarray) -> np.ndarray:
        return np.asarray(self._pull(jnp.asarray(design), jnp.asarray(rest_gradient)))

    def travel(self, nodes: np.ndarray) -> float:
        return float(np.linalg.norm(nodes[self.boundary] - self._start, axis=1).max())


class MapBackend:
    """A geometry backend whose specimen is the bar under a smooth map of space.

    A subclass gives ``size`` (number of design variables), ``transform(points, design)`` in
    JAX (the identity within the mounting zones), ``local_volume(points, design)`` (the map's
    Jacobian determinant there), ``volume``, ``report``, ``penalties`` and
    ``out_of_range(design)`` (a message, or ``""``). The design that is the bar is zero. A mesh
    is the bar's, made afresh by the mesher, with its nodes moved by the map: the mounting
    faces, their labels and the topology are the bar's by construction.
    """

    name = "map"
    size = 0

    def __init__(self, config: sdf.SDFConfig):
        self.frame = config
        self._bar = sdf.init_params(config, jax.random.PRNGKey(0))

    def design_of(self, native) -> np.ndarray:
        return np.asarray(native, dtype=np.float64).reshape(-1)

    def native(self, design):
        return np.asarray(design, dtype=np.float64)

    def bar(self) -> np.ndarray:
        return np.zeros(self.size)

    def out_of_range(self, design) -> str:
        return ""

    def realize(self, design: np.ndarray, *, edge_length: float, quadratic: bool, dt: float) -> MapRealization:
        built = tetmesh.build_specimen(self.frame, self._bar, edge_length=edge_length,
                                       grid_spacing=min(2.5, edge_length), dt=dt, quadratic=quadratic)
        return MapRealization(self, design, built)

    def adopt(self, design: np.ndarray, built) -> MapRealization:
        """A realization around a mesh of the bar that already exists (``specimen``, ``points``,
        ``tets``, ``boundary_vertices``)."""
        return MapRealization(self, design, built)
