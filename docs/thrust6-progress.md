# Thrust 6: mesh-robust information-optimal specimen and trajectory co-design

Branch `thrust6-mesh-robust`, cut from `thrust5-ffd-safety-adjoint` at `cb4258d`
(2026-12-25). Submodule `external/diff-vbd` at `37c693b` (branch `experiment-design`).
The brief is the user's Thrust 6 document; its stages and gates are followed in order.

## Rules carried over

- A negative result is a result. No mesh realization is discarded, no claim criterion is
  changed after the fact, no tolerance loosened, no parameter tuned to a result.
- Earlier thrusts stay reproducible: `designs.OPTIONS`/`STEERED` pin `constraints.BONDED`;
  `designs.RIGID_OPTIONS` is the rigid-bond rule set (stretch 2.5, no bond limit), which is
  the experimental assumption of this thrust (a design assumption, not a failure threshold).
- Solver changes go in diff-vbd on `experiment-design`, separately from changes here, and
  only after a minimal reproducing test.
- The mesher (fTetWild) has no seed and is not reproducible: for every diagnostic run the
  mesh itself is saved, which is the only record that reproduces it.

## Status

| Gate | Step | State |
|---|---|---|
| 1 Diagnosis | 1 reproduce and isolate the mesh-dependent response | in progress |
| 1 Diagnosis | 2 audit of the ten-node element and the safety measurements | not started |
| 2 Qualification | 3 spatial and temporal convergence | not started |
| 2 Qualification | 4 mesh-consistent constraints | not started |
| 3 Optimization | 5 FFD admissible design space | not started |
| 3 Optimization | 6 mesh-robust optimization | not started |
| 3 Optimization | 7 controlled experiments | not started |
| 4 Validation | 8 parameter recovery | not started |
| 5 Release | 9 manufacturing candidate | not started |
| - | 10 figures and data | not started |

## What was known going in (from Thrusts 4 and 5)

- Two groups of meshes for one design and trajectory. For the rigid-bond FFD joint design
  (`t7_ffd_joint`): 5 of 11 meshes read a pointwise stretch of 1.51 to 1.55 with Fy at 95%
  of its limit, 6 of 11 read 1.96 to 2.31 with Fy at 95 to 103%; log det varies by up to 1.0
  between meshes at 2.5 mm. The averaged stretch is 1.46 to 1.49 on all of them.
- The pointwise stretch is measured over the designable part only
  (`constraints.designable_tets`: element centroids outside the two mounting zones), from
  the affine map of each ten-node element's four corners.
- An FFD mesh is a fresh mesh of the bar with its corner nodes moved by the map; mid-edge
  nodes are the midpoints of the moved corners (the element is subparametric).
- The material is the stable neo-Hookean of diff-vbd, which stays defined through element
  inversion.

## Hypotheses at the start (none assumed)

H1 a measurement artefact of the corner-based stretch on a quadratic element;
H2 a local collapse or inversion of a few elements (the stable energy admits it) that feeds
   back into the reaction force;
H3 two discrete equilibria of the whole specimen (a buckling or snap-through of the designed
   shape) selected by mesh detail;
H4 incomplete nonlinear convergence on some meshes;
H5 poor elements produced by mapping a bar mesh through a strongly distorting FFD;
H6 an error in the reaction or sensitivity measurement.

## Step 1: reproduce and isolate

**Method.** `geometry_design/diagnose.py` (new; changes nothing else): for a saved design it
makes fresh meshes, runs the trajectory, and saves per mesh the mesh, the wrench and
sensitivity histories, the Fisher information with its spectrum in log-parameter
coordinates, solver passes and residuals per step, the nonlocal stretch and tractions per
step, element quality, and per step the largest stretch and smallest determinant of the
deformation gradient measured three ways: from the corners (the current measure), at the
four quadrature points of the quadratic interpolation, and at the ten nodes. Output:
`runs/thrust6/diagnose/<design>/<size>/mesh_NNN.npz` and `index.jsonl` (not in git; too
large). Tests of the kinematics: `tests/test_geometry_design_diagnose.py` (homogeneous
deformation reads the same three ways; a quadratic field is differentiated exactly by the
element and not by its corners).

Not yet collected: elastic and kinetic energy histories, Krylov iteration counts (the
rollout reports passes and the final residual per step), the minimum deformation
determinant is collected; peak GPU memory is the driver's figure after the run.

**Runs.** linbox03 (RTX 4090, shared with another user's training job from 2026-12-25),
`~/t5logs/diag1.sh`: the rigid-bond joint design at 2.5 and 1.8 mm, ten meshes each; then
all seven designs at 2.5 mm, at 5 and 3.5 mm, and at 1.8 mm, ten meshes each.
