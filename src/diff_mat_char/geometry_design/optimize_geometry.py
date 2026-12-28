"""Optimize the specimen's shape for a fixed fixture trajectory.

The optimizer does not know how the shape is described. It drives a geometry backend
(``backend``: design variables, meshes that follow the design, the design's own penalties and
hard checks); the information adjoint, the merit, the step control and the validation logic
here are shared by every backend. ``optimize_shape`` and ``assess_design`` take a backend;
``optimize_geometry`` and ``assess`` are the same for the neural SDF, by its weights.

The objective is ``log det`` of the Fisher information
of the wrench trajectory about ``(mu, lam)``, with every constraint in it from the first update:

* wrench limits and the stretch limit, as costs carried through the same reverse pass as
  ``log det`` (``information_gradient``), each aimed a little inside its limit;
* the design's own penalties (for the neural SDF: volume band, envelope, minimum feature size
  and the Eikonal regularizer on the field), likewise aimed a little inside.

Penalties only steer. What decides whether a shape counts is the hard check, ``assess``: the
mesh-free geometric checks, the wrench and motion limits and the stretch limit, all at their
stated values. The optimizer returns the best shape that passed it.

Each update is a step of steepest ascent measured in boundary motion (see
``optimize_geometry``), sized so that no boundary node moves more than an eighth of a mesh size,
and kept only if the merit rose on the same mesh. The mesh follows the field at fixed
connectivity (``MeshMotion``) and is remade by the mesher before its boundary has travelled a
quarter of a mesh size. Remeshing is forward-only: no gradient passes through it. The method is
piecewise-differentiable shape optimization with periodic remeshing.

The optimization mesh decides the steps; it does not decide what is kept. With
``Options.validation_meshes`` set, every few accepted steps the current field is meshed afresh
several times at the validation size (``validate``), and a shape replaces the retained one only
if its mean ``log det`` over those meshes is higher and every hard limit holds on each of them
(``retains``). The optimizer never sees the validation meshes' gradients.

    uv run python -m diff_mat_char.geometry_design.optimize_geometry --updates 200 --evaluations 400
    uv run python -m diff_mat_char.geometry_design.optimize_geometry --compare
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from diff_mat_char.experiment_design import information, optimize, rollout, sensitivities
from diff_mat_char.experiment_design.observations import MINI40_SI_40_2, SensorNoise
from diff_mat_char.experiment_design.trajectory import PoseSpline
from diff_mat_char.geometry_design import backend as backends
from diff_mat_char.geometry_design import constraints, information_gradient, safety, safety_gradient, sdf, tetmesh

DESIGNS = Path(__file__).resolve().parents[3] / "assets" / "designs"
GEOMETRY_PATH = DESIGNS / "geometry_d_optimal.npz"
HISTORY_PATH = DESIGNS / "geometry_d_optimal.json"


#: See ``Options.safety_gradient_weight``.
SAFETY_GRADIENT_WEIGHT = 30.0


@dataclass(frozen=True)
class Options:
    """Settings of one geometry optimization. Lengths in mm."""

    edge_length: float = 2.5  # tet size the optimizer works on
    #: Ten-node tets (locking-free at nu = 0.45), on every mesh made here. Linear tets remain
    #: the default for the older callers, but nothing reported may come from them: besides
    #: log det, the interface tractions read about twice too high on them (5 mm, the bar under
    #: Thrust 1's trajectory: peel 0.96 MPa against 0.49, shear 0.86 against 0.36), so the bar
    #: itself is outside the traction limits there.
    quadratic: bool = False
    #: Fresh meshes of the current field on which a shape is judged before it is retained;
    #: 0 retains whatever the optimization mesh accepted inside its limits.
    validation_meshes: int = 0
    validation_edge_length: float = 2.5
    validation_every: int = 3  # accepted steps between validations
    validation_patience: int = 2  # validations in a row without a retained shape, then stop
    updates: int = 40  # accepted steps
    evaluations: int = 120  # rollouts with gradient, accepted or not
    #: Of the mean diagonal of J^T J: regularizes the shape-space metric. At 1e-3 (Thrust 2) the
    #: step is so curved that half the trials realize under half the predicted gain; 1e-2 to 1
    #: realize 0.8 to 1.2 of it until a limit is reached (Thrust 3, step 4).
    damping: float = 1.0e-2
    smallest_travel: float = 0.004  # of a mesh size: below this a step is not worth a rollout
    update_travel: float = 0.125  # of a mesh size: most a boundary node moves in one update
    #: Of a mesh size: travel since the mesh was made that triggers a remesh. No more than
    #: ``tetmesh.EDGE_REACH``: nodes nearer than that to a sharp edge were put on it, and the
    #: rest can follow the field only until a neighbouring face has moved in past them.
    remesh_travel: float = tetmesh.EDGE_REACH
    # Where the costs start to act, inside the hard limits, and how hard.
    wrench_target: float = 0.97
    wrench_weight: float = 2.0e3
    stretch_target: float = 2.35  # 90% of the way from 1 to the limit (2.5), as 1.45 was for 1.5
    stretch_weight: float = 2.0e3
    #: The mesh-convergent measures of ``safety`` (nonlocal stretch, peel, shear), as a fraction
    #: of their limits. The trajectory phase keeps them under this target. The shape phase
    #: charges a trial's merit for exceeding the larger of this target and the level *its own
    #: mesh started at*: on a 5 mm optimization mesh one trajectory reads anywhere from 0.81 to
    #: 0.94 of a limit depending on the mesh, so a fixed level would stop the optimizer on some
    #: meshes for no reason of the shape's (it did: a run stood still at the bar, every trial
    #: gaining log det and refused). No gradient carries the charge, so it is kept gentle; the
    #: hard limits are judged on the validation meshes. 0.9: peel rises about 3.6% per mesh
    #: refinement and the optimization mesh is two refinements coarser than the finest.
    safety_target: float = 0.9
    safety_weight: float = 2.0e2
    #: Steer the shape phase by the gradient of the safety measures instead (Thrust 5): the
    #: smooth usages of ``safety_gradient`` (a log-sum-exp over elements, face nodes and steps)
    #: are charged beyond ``safety_target`` inside the objective the adjoint differentiates,
    #: ``safety_gradient_weight * sum_m max(usage_m - target, 0)^2``, so the ascent direction
    #: knows what a step does to them. The level is the target on every mesh: with a gradient a
    #: mesh that starts above it is steered back, not stopped. The hard limits are still judged
    #: with the exact measures, on the validation meshes. The default since the close of
    #: Thrust 5 (the user's decision); ``False`` is the earlier behaviour, a charge on the
    #: merit that no gradient carries.
    safety_gradient: bool = True
    #: Set from a measurement (``docs/thrust5-progress.md``, step 4): at a usage of 1 the
    #: charge's gradient is as large as the merit's own, in the optimizer's metric.
    safety_gradient_weight: float = SAFETY_GRADIENT_WEIGHT
    volume_margin: float = 0.02  # of the bar's volume, inside each end of the band
    volume_weight: float = 1.0e4
    feature_margin: float = 1.0  # mm above the minimum feature size
    feature_weight: float = 20.0
    envelope_weight: float = 20.0
    eikonal_weight: float = 10.0
    duration: float = 2.0
    dt: float = 2.0e-2
    limits: constraints.Limits = constraints.LIMITS
    #: Hold the volume at the bar's: the volume band becomes 1 +- ``volume_tolerance``, every
    #: step is taken tangent to the constant-volume surface, and each trial is put back on it.
    equal_volume: bool = False
    volume_tolerance: float = 0.005  # of the bar's volume: the hard limit in equal-volume mode

    @property
    def hard_limits(self) -> constraints.Limits:
        """``limits``, with the volume band narrowed to the bar's volume in equal-volume mode."""
        if not self.equal_volume:
            return self.limits
        return dataclasses.replace(self.limits, volume_low=1.0 - self.volume_tolerance,
                                   volume_high=1.0 + self.volume_tolerance)
    rig: optimize.Limits = optimize.RIG_LIMITS
    noise: SensorNoise = MINI40_SI_40_2


@dataclass
class Assessment:
    """One shape under one trajectory on one mesh, against every hard limit."""

    log_det: float
    information: np.ndarray
    #: Largest use of each rig limit, ``optimize.CONSTRAINT_NAMES`` order.
    usage: np.ndarray
    stretch: float
    geometry: constraints.GeometryReport
    violations: list[str] = field(default_factory=list)
    vertices: int = 0
    #: Nonlocal stretch and interface tractions (``safety``): everywhere, mounting zones included.
    safety: safety.Safety | None = None

    @property
    def feasible(self) -> bool:
        return not self.violations


def _violations(geometry, usage, stretch, options: Options, safe: safety.Safety | None = None) -> list[str]:
    """Every hard limit broken, in words. ``safe``: the mesh-convergent measures of ``safety``,
    judged where they were computed (assessments and validation meshes)."""
    out = geometry.violations(options.hard_limits)
    for name, use in zip(optimize.CONSTRAINT_NAMES, usage):
        if use > 1.0:
            out.append(f"{name} at {100 * use:.1f}% of its limit")
    if stretch > options.hard_limits.max_stretch:
        out.append(f"largest principal stretch {stretch:.3f}, over {options.hard_limits.max_stretch:g}")
    if safe is not None:
        limits = options.hard_limits
        if safe.stretch > limits.max_nonlocal_stretch:
            out.append(f"nonlocal stretch {safe.stretch:.3f}, over {limits.max_nonlocal_stretch:g}")
        if safe.peel > limits.max_peel:
            out.append(f"peel traction {safe.peel:.3f} MPa on a bonded face, over {limits.max_peel:g}")
        if safe.shear > limits.max_shear:
            out.append(f"shear traction {safe.shear:.3f} MPa on a bonded face, over {limits.max_shear:g}")
        if safe.compression < limits.min_nonlocal_compression:
            out.append(f"nonlocal compression {safe.compression:.3f}, under {limits.min_nonlocal_compression:g}")
    return out


def _motion_usage(spline: PoseSpline, options: Options) -> tuple[float, float]:
    times = np.concatenate([[0.0], spline.step_times(options.dt)])
    translation = np.asarray(spline.poses(times))[:, :3]
    velocity = np.diff(translation, axis=0) / options.dt
    acceleration = np.diff(np.vstack([np.zeros(3), velocity]), axis=0) / options.dt
    return (float(np.linalg.norm(velocity, axis=1).max()) / options.rig.speed,
            float(np.linalg.norm(acceleration, axis=1).max()) / options.rig.acceleration)


def _spline(control, options: Options) -> PoseSpline:
    control = np.asarray(control, dtype=np.float64)
    return PoseSpline(jnp.asarray(control.reshape(-1, 6)), options.duration)


def mesh_pieces(tets: np.ndarray, nodes: int) -> int:
    """How many separate bodies a tetrahedral mesh is (nodes joined through shared elements)."""
    from diff_vbd.solver.newton_mk.stepping import connected_components

    return int(np.unique(connected_components(tets, nodes)).size)


def assess_design(backend, design, control, options: Options = Options(), *,
                  edge_length: float | None = None, realization=None) -> Assessment:
    """Mesh the design afresh (or use ``realization``), run the trajectory, and check every hard limit."""
    if realization is None:
        realization = backend.realize(design, edge_length=edge_length or options.edge_length,
                                      quadratic=options.quadratic, dt=options.dt)
    spline = _spline(control, options)
    result = sensitivities.tangent_sensitivities(realization.specimen, spline)
    # One more rollout for the deformed states: the pointwise stretch of the designable part
    # (what the optimizer's cost sees) and the mesh-convergent measures that hold everywhere.
    specimen = realization.specimen
    rest = specimen.rest_positions
    run = rollout.roll_out(specimen, spline.targets(rest[specimen.moving_vertices], specimen.moving_center, options.dt))
    tets = realization.tets
    stretch = constraints.max_principal_stretch(
        realization.points, tets[constraints.designable_tets(backend.frame, realization.points, tets)], run.positions)
    safe = safety.SafetyMeasures(specimen).over(run.positions)
    # The mesh-free connectivity check has a resolution (``constraints.connected_bodies``);
    # the mesh that was simulated is checked exactly.
    pieces = mesh_pieces(np.asarray(specimen.problem.mesh.tets), rest.shape[0])
    info = information.fisher_information(result.jacobian, options.noise)
    usage = np.concatenate([constraints.wrench_usage(result.wrenches, options.rig.wrench),
                            _motion_usage(spline, options)])
    geometry = backend.report(design)
    violations = _violations(geometry, usage, stretch, options, safe)
    if pieces != 1:
        violations.append(f"the simulated mesh is in {pieces} separate pieces")
    return Assessment(information.log_det(info), info, usage, stretch, geometry, violations,
                      realization.points.shape[0], safe)


def assess(config: sdf.SDFConfig, params, control, options: Options = Options(), *,
           edge_length: float | None = None, built: tetmesh.GeometrySpecimen | None = None) -> Assessment:
    """``assess_design`` for a neural field given by its weights (``built``: a mesh of it to use)."""
    backend = backends.NeuralSDF(config, params)
    design = backend.design_of(params)
    return assess_design(backend, design, control, options, edge_length=edge_length,
                         realization=None if built is None else backend.adopt(design, built))


# ---- validation: meshes the optimizer did not see --------------------------------------------

@dataclass
class Validation:
    """One shape on several fresh meshes at the validation size."""

    log_dets: list[float]
    violations: list[str]  # of any of the meshes
    seconds: float = 0.0
    edge_length: float = 0.0

    @property
    def mean(self) -> float:
        return float(np.mean(self.log_dets))

    @property
    def sd(self) -> float:
        return float(np.std(self.log_dets, ddof=1)) if len(self.log_dets) > 1 else float("nan")

    @property
    def feasible(self) -> bool:
        return not self.violations

    def record(self) -> dict:
        return {"log_dets": list(self.log_dets), "mean": self.mean, "sd": self.sd, "violations": list(self.violations),
                "seconds": self.seconds, "edge_length": self.edge_length}


def validate(backend, design, control, options: Options = Options()) -> Validation:
    """``assess_design`` on ``options.validation_meshes`` fresh meshes of size ``options.validation_edge_length``."""
    started = time.perf_counter()
    log_dets, violations = [], []
    for _ in range(options.validation_meshes):
        result = assess_design(backend, design, control, options, edge_length=options.validation_edge_length)
        log_dets.append(result.log_det)
        violations += [v for v in result.violations if v not in violations]
    return Validation(log_dets, violations, time.perf_counter() - started, options.validation_edge_length)


def retains(best: Validation | None, candidate: Validation) -> bool:
    """Whether ``candidate`` replaces the retained shape: every hard limit holds on every one of
    its validation meshes, and its mean ``log det`` over them is higher than the retained one's.

    The two means come from different draws of the mesher, so each carries mesh noise (sd over
    root n); selection on a noisy mean is biased upward, which is why a finished design is
    assessed again on meshes that took no part in choosing it.
    """
    return candidate.feasible and (best is None or candidate.mean > best.mean)


# ---- the optimizer --------------------------------------------------------------------------

@dataclass
class ShapeResult:
    """What ``optimize_shape`` returns, for any backend."""

    backend: object
    design: np.ndarray  # the retained design variables: inside every hard limit
    best: dict  # its history row
    history: list[dict]  # every evaluation, accepted or not
    options: Options
    validation: Validation | None = None  # of ``design``, when validation meshes were used


@dataclass
class Result:
    config: sdf.SDFConfig
    params: list  # the last accepted weights that satisfied every hard limit
    best: dict  # its history row
    history: list[dict]  # every evaluation, accepted or not
    options: Options
    validation: Validation | None = None  # of ``params``, when validation meshes were used


@dataclass
class _Point:
    """One evaluated design on one mesh: its merit, its gradient in the design variables, its record."""

    design: np.ndarray
    merit: float
    ascent: np.ndarray  # d merit / d design
    row: dict
    jacobian: np.ndarray | None = None  # d boundary nodes / d design, on this mesh


def optimize_geometry(config: sdf.SDFConfig, params, control, options: Options = Options(), *,
                      log=print, checkpoint=None, validator=None) -> Result:
    """``optimize_shape`` for a neural field, by its weights: ``checkpoint`` and ``validator``
    receive weights, and the result holds them."""
    backend = backends.NeuralSDF(config, params)
    result = optimize_shape(
        backend, backend.design_of(params), control, options, log=log,
        checkpoint=None if checkpoint is None else (lambda design, row, history: checkpoint(backend.native(design), row, history)),
        validator=None if validator is None else (lambda design: validator(backend.native(design))))
    return Result(config, backend.native(result.design), result.best, result.history, options, result.validation)


def optimize_shape(backend, design, control, options: Options = Options(), *,
                   log=print, checkpoint=None, validator=None) -> ShapeResult:
    """Climb ``log det`` in the backend's design variables under ``control``, inside every constraint.

    ``checkpoint(design, row, history)`` is called at every retained design, so a long run can
    be stopped and its last such design used.

    The merit is ``log det`` minus the wrench and stretch costs and the design's own penalties. A
    step is the merit's steepest ascent *measured in boundary motion*,

        d theta = (J^T J + lambda I)^-1 d merit / d theta,    J = d boundary nodes / d theta,

    so it does not depend on how the backend happens to parametrize the shape. Its length is
    set by how far the boundary actually travels. A step is kept only if the merit, evaluated
    on the same mesh, went up; otherwise the travel is halved. The travel also follows how well
    the gradient predicted the step (``ratio`` in the history: realized over predicted change of
    the merit): the response is strongly curved along this direction (Thrust 3, step 3), so a
    step that rose by less than a quarter of the prediction is followed by a shorter one.

    With ``options.validation_meshes`` (or a ``validator(design) -> Validation``), what is
    returned is the last shape that ``retains`` kept, judged on meshes made afresh from the
    field at the validation size; the run stops after ``validation_patience`` validations in a
    row that kept nothing.
    """
    if validator is None and options.validation_meshes > 0:
        def validator(at):
            return validate(backend, at, control, options)
    spline = _spline(control, options)
    speed, acceleration = _motion_usage(spline, options)
    penalty = backend.penalties(options)
    wrench_cost = constraints.wrench_limit_cost(options.rig.wrench, options.wrench_target, options.wrench_weight)
    design = np.asarray(design, dtype=np.float64)
    size = options.edge_length
    history: list[dict] = []
    state = {"meshes": 0, "safety_start": {}}

    def remesh(at):
        realization = backend.realize(at, edge_length=size, quadratic=options.quadratic, dt=options.dt)
        state["meshes"] += 1
        # The stretch limit applies to the designable part (``constraints.designable_tets``).
        limited = realization.tets[constraints.designable_tets(backend.frame, realization.points, realization.tets)]
        # The smooth safety measures of this mesh (its neighbourhoods and bonded faces), if they steer.
        smooth = safety_gradient.SmoothSafety(realization.specimen, options.hard_limits) if options.safety_gradient else None
        # The smooth compression of this mesh, where there is a compression limit (Thrust 6).
        floor = options.hard_limits.min_nonlocal_compression
        squeeze = (safety_gradient.SmoothCompression(realization.specimen, floor)
                   if options.safety_gradient and floor > 0.0 else None)
        return (realization, constraints.stretch_cost(limited, options.stretch_target, options.stretch_weight), limited,
                smooth, squeeze)

    def evaluate(at, mesh, note) -> _Point | None:
        """The merit and its gradient at ``at`` on ``mesh``; ``None`` if the design cannot be simulated."""
        realization, stretch_cost, limited, smooth, squeeze = mesh
        started = time.perf_counter()
        charged: dict = {}
        state_cost = stretch_cost if smooth is None else safety_gradient.add_costs(
            stretch_cost, safety_gradient.charge(smooth, options.safety_gradient_weight, options.safety_target, charged),
            None if squeeze is None else squeeze.charge(options.safety_gradient_weight, options.safety_target, charged))
        try:
            nodes = realization.nodes(at)
            moved = realization.specimen.with_rest_positions(nodes)
            gradient = information_gradient.log_det_shape_gradient(
                moved, spline, noise=options.noise,
                wrench_cost=wrench_cost, state_cost=state_cost)
        except (RuntimeError, FloatingPointError) as error:
            log(f"    not evaluated ({type(error).__name__}: {str(error)[:100]})")
            return None
        penalty_value, penalty_gradient = penalty(at)
        geometry = backend.report(at)
        usage = np.concatenate([constraints.wrench_usage(gradient.wrenches, options.rig.wrench),
                                [speed, acceleration]])
        stretch = constraints.max_principal_stretch(nodes, limited, gradient.positions)
        # The measures that hold everywhere, on this mesh: judged like the other limits, and
        # charged to the merit beyond their target (without a gradient: see ``Options``).
        safe = safety.SafetyMeasures(moved).over(gradient.positions)
        safety_use = safety.limit_usage(safe, options.hard_limits)
        compression_use = safety.compression_usage(safe, options.hard_limits)  # 0 without a compression limit
        # Charged beyond the target or beyond where this mesh started, whichever is higher.
        if smooth is None:
            every = np.append(safety_use, compression_use)
            level = np.maximum(options.safety_target, state["safety_start"].setdefault(state["meshes"], every))
            safety_cost = options.safety_weight * float(np.sum(np.maximum(every - level, 0.0) ** 2))
            stretch_charge, outside = gradient.state_cost, safety_cost
        else:
            # The charge is already inside ``gradient.objective``, with its gradient.
            safety_cost = charged["charge"] + charged.get("compression_charge", 0.0)
            stretch_charge, outside = gradient.state_cost - safety_cost, 0.0
        # With validation meshes, they are where these limits are judged: this coarser mesh's
        # reading of them only steers. Without, this mesh is all there is.
        violations = _violations(geometry, usage, stretch, options, safe if validator is None else None)
        merit = float(gradient.objective - float(penalty_value)) - outside
        row = {
            "evaluation": len(history), "mesh": state["meshes"], "vertices": int(nodes.shape[0]), "note": note,
            "log_det": float(gradient.log_det), "merit": merit,
            "wrench_cost": gradient.wrench_cost, "stretch_cost": stretch_charge,
            "field_penalty": float(penalty_value), "usage": float(usage.max()), "stretch": float(stretch),
            "safety": safe.record(), "safety_use": safety_use.tolist(), "safety_cost": safety_cost,
            "smooth_safety_use": None if smooth is None else charged["usage"].tolist(),
            "compression_use": compression_use, "smooth_compression_use": charged.get("compression_usage"),
            "volume": geometry.volume_fraction, "feature": geometry.minimum_feature,
            "envelope_margin": geometry.envelope_margin, "eikonal": geometry.eikonal,
            "travel": realization.travel(nodes), "violations": violations, "accepted": False,
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        log(f"  {row['evaluation']:3d} mesh {row['mesh']:2d} {note:9s} log det {row['log_det']:.3f}  merit {merit:.3f} "
            f"(wrench {row['wrench_cost']:.3f} stretch {row['stretch_cost']:.3f} safety {safety_cost:.3f} field {row['field_penalty']:.3f})  "
            f"use {row['usage']:.3f}  stretch {stretch:.3f}  safety {safety_use.max():.2f}  compression {safe.compression:.3f}  volume {100 * row['volume']:.1f}%  "
            f"feature {row['feature']:.1f}  travel {row['travel']:.2f}  {row['seconds']:.0f} s"
            + ("" if not violations else f"  VIOLATES: {'; '.join(violations)}"))
        ascent = realization.pull(at, gradient.rest_gradient) - penalty_gradient
        return _Point(at, merit, ascent, row, realization.motion_jacobian(at))

    def metric(point: _Point) -> np.ndarray:
        """Boundary motion's metric in the design variables, regularized: ``J^T J + lambda I``."""
        gram = point.jacobian.T @ point.jacobian
        damping = options.damping * np.trace(gram) / gram.shape[0] + 1e-30
        return gram + damping * np.eye(gram.shape[0])

    def direction(point: _Point):
        """``(step, solve)``. ``step`` is the steepest ascent of the merit in the metric of
        boundary motion. In equal-volume mode it is that ascent within the tangent of the
        constant-volume surface, and ``solve`` applies the metric's inverse (used to put a
        trial back on that surface along the shortest volume-changing direction); else ``None``."""
        matrix = metric(point)
        if not options.equal_volume:
            return np.linalg.solve(matrix, point.ascent), None
        factor = linalg.cho_factor(matrix)
        solve = lambda vector: linalg.cho_solve(factor, vector)
        step = solve(point.ascent)
        _, normal = backend.volume(point.design)
        restoring = solve(normal)
        return step - (normal @ step) / (normal @ restoring) * restoring, solve

    def at_bar_volume(trial: np.ndarray, solve) -> np.ndarray | None:
        """``trial`` put back on the bar's volume by Newton steps, each along the metric's
        shortest volume-changing direction *at the current point* (a direction fixed at the
        start can turn nearly tangent on a long step, and the iteration then wanders).
        ``None`` if the volume is not within a fiftieth of the tolerance after eight steps:
        the caller shortens the step."""
        if solve is None:
            return trial
        for _ in range(8):
            fraction, normal = backend.volume(trial)
            if abs(fraction - 1.0) < 0.02 * options.volume_tolerance:
                return trial
            restoring = solve(normal)
            trial = trial - (fraction - 1.0) / (normal @ restoring) * restoring
        fraction, _ = backend.volume(trial)
        return trial if abs(fraction - 1.0) < 0.02 * options.volume_tolerance else None

    def trial_along(point: _Point, step: np.ndarray, realization, travel: float, ceiling: float,
                    restoring: np.ndarray | None = None):
        """``(design moved along step, the multiple of step taken)``, sized so that the boundary
        travels ``travel`` mm in this update (measured) and the multiple stays under ``ceiling``;
        ``None`` when the mesh cannot follow even a tenth of that travel."""
        before = realization.nodes(point.design, check=False)[realization.boundary]
        predicted = float(np.linalg.norm((point.jacobian @ step).reshape(-1, 3), axis=1).max())
        if not predicted > 0.0:
            return None
        scale = min(travel / predicted, ceiling)
        for _ in range(8):
            trial = at_bar_volume(point.design + scale * step, restoring)
            if trial is None:  # could not be put back on the bar's volume from this far
                scale *= 0.5
                continue
            try:
                after = realization.nodes(trial)[realization.boundary]
            except backends.MotionError:
                scale *= 0.5
                continue
            moved = float(np.linalg.norm(after - before, axis=1).max())
            if moved <= 1.25 * travel:
                return (trial, scale) if moved >= 0.1 * travel else None
            scale *= max(0.5, travel / moved) * 0.95
        return None

    retained = {"shape": None, "validation": None, "failures": 0, "since": 0}

    def keep(candidate: _Point) -> None:
        """An accepted shape inside every limit on the optimization mesh: retain it, or (with
        validation meshes) put it to them first when its turn has come."""
        if candidate.row["violations"]:
            return
        if validator is None:
            retained["shape"] = (candidate.design, candidate.row)
        else:
            if retained["shape"] is not None and retained["since"] < options.validation_every:
                return
            if "validation" in candidate.row:  # the same shape, already judged (a remesh)
                return
            found = validator(candidate.design)
            retained["since"] = 0
            candidate.row["validation"] = found.record()
            kept = retains(retained["validation"], found)
            candidate.row["validation"]["retained"] = kept
            before = retained["validation"]
            log(f"  validation at {found.edge_length:g} mm: log det {found.mean:.3f} (sd {found.sd:.3f}, "
                f"{len(found.log_dets)} meshes, {found.seconds:.0f} s)"
                + ("" if before is None else f" against {before.mean:.3f} retained")
                + (": retained" if kept else ": NOT retained")
                + ("" if found.feasible else f"  VIOLATES: {'; '.join(found.violations)}"))
            if not kept:
                retained["failures"] += 1
                return
            retained["shape"], retained["validation"], retained["failures"] = (candidate.design, candidate.row), found, 0
        if checkpoint is not None:
            checkpoint(*retained["shape"], history)

    def exhausted() -> bool:
        return validator is not None and retained["failures"] >= options.validation_patience

    mesh = remesh(design)
    point = evaluate(design, mesh, "start")
    if point is None:
        raise RuntimeError("the starting shape could not be simulated")
    point.row["accepted"] = True
    keep(point)
    retained["failures"] = 0  # the start is the reference, not an attempt
    largest = options.update_travel * size
    travel, updates, fresh_mesh = largest, 0, True
    ceiling = np.inf  # half the multiple of the step that was last refused from this point
    while updates < options.updates and len(history) < options.evaluations and not exhausted():
        step, restoring = direction(point)
        found = trial_along(point, step, mesh[0], travel, ceiling, restoring)
        candidate = evaluate(found[0], mesh, "trial") if found is not None else None
        if candidate is not None:
            predicted = float(point.ascent @ step) * found[1]
            candidate.row["ratio"] = (candidate.merit - point.merit) / predicted if predicted > 0.0 else float("nan")
        if candidate is not None and candidate.merit > point.merit:
            ratio = candidate.row["ratio"]
            point, updates, fresh_mesh, ceiling = candidate, updates + 1, False, np.inf
            point.row["accepted"] = True
            retained["since"] += 1
            keep(point)
            if not ratio < 0.5:  # well predicted (or no prediction): reach further next time
                travel = min(largest, 1.5 * travel)
            elif ratio < 0.25:
                travel *= 0.5
            # A realization may say how far it can follow the design before its mesh must be
            # remade (a map of the bar: any distance); else the neural field's edge-snapping rule.
            if point.row["travel"] > getattr(mesh[0], "remesh_travel", options.remesh_travel * size) - largest:
                mesh = remesh(point.design)
                moved = evaluate(point.design, mesh, "remeshed")
                if moved is None:
                    break
                if "validation" in point.row:
                    moved.row["validation"] = point.row["validation"]
                point, fresh_mesh = moved, True
                point.row["accepted"] = True
            continue
        travel *= 0.5
        if found is not None:
            ceiling = 0.5 * found[1]
        if travel < options.smallest_travel * size:
            if fresh_mesh:
                log("  no uphill step of any useful size on a fresh mesh: stopping")
                break
            # Perhaps the mesh, not the shape, is what stands in the way: try once on a new one.
            mesh = remesh(point.design)
            moved = evaluate(point.design, mesh, "remeshed")
            if moved is None:
                break
            if "validation" in point.row:
                moved.row["validation"] = point.row["validation"]
            point, fresh_mesh, travel, ceiling = moved, True, largest, np.inf
            point.row["accepted"] = True
    if validator is not None and retained["since"] > 0 and not exhausted():
        retained["since"] = options.validation_every  # the last accepted shape has not been judged yet
        keep(point)
    if retained["shape"] is None:
        raise RuntimeError("no accepted shape satisfied every constraint"
                           + (" on the validation meshes" if validator is not None else ""))
    return ShapeResult(backend, retained["shape"][0], retained["shape"][1], history, options, retained["validation"])


def compare_with_bar(config: sdf.SDFConfig, params, control, options: Options = Options(), *,
                     edge_length: float, repeats: int = 3, log=print) -> dict:
    """The shape and the bar under ``control``, each on ``repeats`` fresh meshes of size ``edge_length``.

    The mesher is not reproducible, so every mesh is a new draw: the spread of ``log det`` over
    the repeats is the mesh noise that a gain has to clear. Returns the per-mesh figures and a
    summary: ``gain`` (difference of the means), ``noise`` (the larger of the two standard
    deviations) and ``worst_gain`` (the shape's worst mesh against the bar's best).
    """
    bar = sdf.init_params(config, jax.random.PRNGKey(0))
    out = {"edge_length": edge_length}
    for name, weights in (("bar", bar), ("shape", params)):
        rows = []
        for index in range(repeats):
            result = assess(config, weights, control, options, edge_length=edge_length)
            rows.append({"log_det": result.log_det, "usage": float(result.usage.max()), "stretch": result.stretch,
                         "vertices": result.vertices, "violations": result.violations,
                         "standard_errors": np.sqrt(np.diag(np.linalg.inv(result.information))).tolist(),
                         "volume": result.geometry.volume_fraction, "feature": result.geometry.minimum_feature})
            log(f"  {edge_length:g} mm {name:5s} mesh {index}: log det {result.log_det:.3f}  use {rows[-1]['usage']:.3f}  "
                f"stretch {result.stretch:.3f}  {result.vertices} vertices"
                + ("" if result.feasible else f"  VIOLATES: {'; '.join(result.violations)}"))
        out[name] = rows
    values = {name: np.array([row["log_det"] for row in out[name]]) for name in ("bar", "shape")}
    out["gain"] = float(values["shape"].mean() - values["bar"].mean())
    out["noise"] = float(max(values["shape"].std(ddof=1), values["bar"].std(ddof=1))) if repeats > 1 else float("nan")
    out["worst_gain"] = float(values["shape"].min() - values["bar"].max())
    out["feasible"] = all(not row["violations"] for row in out["shape"])
    return out


def save_result(result: Result, geometry_path=GEOMETRY_PATH, history_path=HISTORY_PATH, extra: dict | None = None):
    sdf.save(geometry_path, result.config, result.params)
    record = {
        "options": {k: v for k, v in dataclasses.asdict(result.options).items()
                    if isinstance(v, (int, float, str))},
        "validation": None if result.validation is None else result.validation.record(),
        "best": result.best, "history": result.history, **(extra or {}),
    }
    Path(history_path).write_text(json.dumps(record, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--updates", type=int, default=Options.updates)
    parser.add_argument("--evaluations", type=int, default=Options.evaluations)
    parser.add_argument("--edge-length", type=float, default=Options.edge_length)
    parser.add_argument("--quadratic", action="store_true", help="ten-node tets on every mesh")
    parser.add_argument("--damping", type=float, default=Options.damping)
    parser.add_argument("--validation-meshes", type=int, default=Options.validation_meshes,
                        help="fresh meshes at --validation-edge-length that decide what is retained (0: none)")
    parser.add_argument("--validation-edge-length", type=float, default=Options.validation_edge_length)
    parser.add_argument("--validation-every", type=int, default=Options.validation_every)
    parser.add_argument("--equal-volume", action="store_true", help="hold the volume at the bar's")
    parser.add_argument("--trajectory", default="optimized", help="name in the Thrust 1 design file")
    parser.add_argument("--start", type=Path, default=None, help="a saved geometry to continue from (default: the bar)")
    parser.add_argument("--out", type=Path, default=GEOMETRY_PATH)
    parser.add_argument("--compare", action="store_true",
                        help="do not optimize: put the saved geometry (--out) and the bar on fresh meshes "
                             "at 2.5 mm (5 each) and 1.6 mm (3 each) and record the comparison beside it")
    args = parser.parse_args()
    if args.compare:
        config, params = sdf.load(args.out)
        control = optimize.load_controls(optimize.DESIGN_PATH)[args.trajectory]
        record = json.loads(args.out.with_suffix(".json").read_text())
        record["comparison"] = {}
        for size, repeats in ((2.5, 5), (1.6, 3)):
            result = compare_with_bar(config, params, control, edge_length=size, repeats=repeats)
            print(f"{size:g} mm: gain {result['gain']:.3f}, mesh noise (sd) {result['noise']:.3f}, worst shape "
                  f"minus best bar {result['worst_gain']:.3f}, inside every limit: {result['feasible']}")
            record["comparison"][f"{size:g}"] = result
            args.out.with_suffix(".json").write_text(json.dumps(record, indent=1))
        return
    options = Options(updates=args.updates, edge_length=args.edge_length, evaluations=args.evaluations,
                      quadratic=args.quadratic, damping=args.damping, equal_volume=args.equal_volume, validation_meshes=args.validation_meshes,
                      validation_edge_length=args.validation_edge_length, validation_every=args.validation_every)
    if args.start is None:
        config = sdf.SDFConfig()
        params = sdf.init_params(config, jax.random.PRNGKey(0))
    else:
        config, params = sdf.load(args.start)
    control = optimize.load_controls(optimize.DESIGN_PATH)[args.trajectory]
    history_path = args.out.with_suffix(".json")

    def checkpoint(weights, row, history):
        save_result(Result(config, weights, row, history, options), args.out, history_path,
                    {"trajectory": args.trajectory})

    result = optimize_geometry(config, params, control, options, checkpoint=checkpoint)
    save_result(result, args.out, history_path, {"trajectory": args.trajectory})
    print(f"result: evaluation {result.best['evaluation']}, log det {result.best['log_det']:.3f} "
          f"(start {result.history[0]['log_det']:.3f}); saved {args.out}")


if __name__ == "__main__":
    main()
