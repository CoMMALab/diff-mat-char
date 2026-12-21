"""How the wrench trajectory changes when the specimen's undeformed shape changes.

``wrench_shape_tangent`` carries a direction in the nodal rest coordinates through a whole
rollout with the solver's forward derivative (``diff_vbd`` ``tangent``, ``d_rest_positions``),
the same way ``experiment_design.sensitivities`` carries the material parameters. With
``MeshMotion.jvp`` in front of it, that is the derivative of the wrench along a direction in
the neural field's weights.

Forward mode: one direction per call. It is the reference for the reverse-mode gradient of the
information objective, and the tool for looking at one design direction.
"""

from __future__ import annotations

import numpy as np

from diff_vbd.solver.newton_mk import tangent

from diff_mat_char.experiment_design import observations, rollout, sensitivities
from diff_mat_char.experiment_design.specimen import Specimen
from diff_mat_char.experiment_design.trajectory import PoseSpline


def wrench_shape_tangent(specimen: Specimen, spline: PoseSpline, d_rest_positions, *,
                         solver=None) -> tuple[np.ndarray, np.ndarray]:
    """``(wrenches (K, 6), d wrenches (K, 6))`` along a change ``d_rest_positions`` ``(V, 3)`` of the rest nodes.

    The rollout starts from the rest state, so the first step's previous position moves with the
    rest positions. The two held faces must not move (the mounting interfaces are fixed): then
    the prescribed targets, and the frame the wrench is read in, do not depend on the shape, and
    the wrench is linear in the constraint reactions as in ``observations.to_sensor_frame``.
    """
    d_rest = np.asarray(d_rest_positions, dtype=np.float64)
    if specimen.quadratic and d_rest.shape[0] == specimen.corner_count:
        # Quadratic tets: the direction is given on the corners; mid-edge nodes follow as midpoints.
        from diff_mat_char.geometry_design.information_gradient import spread_from_corners

        d_rest = spread_from_corners(specimen, d_rest)
    if d_rest.shape != specimen.rest_positions.shape:
        raise ValueError(f"d_rest_positions must have shape {specimen.rest_positions.shape}, got {d_rest.shape}")
    held = np.concatenate([specimen.base_vertices, specimen.moving_vertices])
    if np.abs(d_rest[held]).max() > 0.0:
        raise ValueError("d_rest_positions moves a held face; the mounting interfaces are fixed")

    carried = {"position": d_rest, "velocity": np.zeros_like(d_rest)}  # of the state before each step
    d_reactions = []

    def observer(solver_, problem, state, result):
        lin = tangent.linearize_step(solver_, problem, state, result,
                                     resolved_ratio=sensitivities.TANGENT_TRUST_RATIO,
                                     resolved_absolute=rollout.STOP_ABSOLUTE)
        pushed = lin.tangent(d_rest_positions=d_rest, d_previous_position=carried["position"],
                             d_previous_velocity=carried["velocity"])
        carried["position"], carried["velocity"] = pushed.position, pushed.velocity
        d_reactions.append(np.asarray(pushed.reaction))

    measurement = observations.measure(specimen, spline, solver, observer=observer)
    d_wrenches = observations.to_sensor_frame(
        specimen, np.stack(d_reactions), measurement.run.positions[1:], measurement.poses)
    return measurement.wrenches, d_wrenches
