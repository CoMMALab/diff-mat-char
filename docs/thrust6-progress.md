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

### Step 1, first result: "ffd, joint, rigid bond" on ten 2.5 mm meshes (2026-12-25)

Run on linbox03, code at `24c77e6`, data in `runs/thrust6/diagnose/ffd_joint_rigid_bond/2.5/`
(not in git; copied to this machine). Every mesh converged at every step (residual at most
1.0e-10, the floor is 1e-7).

| Mesh | log det | weak eigenvalue | stretch: corner / quadrature / nodes | min det F at nodes, all elements | Fy use | passes, max in a step |
|---|---|---|---|---|---|---|
| 0 | 32.027 | 3.98e5 | 1.533 / 1.501 / 1.669 | 0.365 | 0.949 | 831, 21 |
| 1 | 32.405 | 6.27e5 | 2.207 / 2.380 / 3.671 | -0.595 | 0.997 | 800, 37 |
| 2 | 31.651 | 2.71e5 | 1.537 / 1.519 / 1.551 | 0.433 | 0.949 | 784, 20 |
| 3 | 31.689 | 2.82e5 | 1.557 / 1.547 / 1.577 | 0.377 | 0.949 | 746, 17 |
| 4 | 31.758 | 3.02e5 | 1.517 / 1.512 / 1.622 | 0.479 | 0.949 | 778, 18 |
| 5 | 31.668 | 2.75e5 | 1.544 / 1.531 / 1.665 | 0.470 | 0.950 | 809, 19 |
| 6 | 32.215 | 4.83e5 | 1.561 / 1.547 / 1.794 | 0.124 | 0.949 | 776, 18 |
| 7 | 32.100 | 4.59e5 | 2.157 / 2.373 / 3.659 | -0.334 | 1.017 | 750, 25 |
| 8 | 31.644 | 2.69e5 | 1.517 / 1.512 / 1.550 | 0.462 | 0.949 | 826, 21 |
| 9 | 31.672 | 2.77e5 | 1.538 / 1.521 / 1.551 | 0.436 | 0.949 | 789, 18 |

The strong eigenvalue is 6.4e8 to 6.9e8 on all ten. Averaged stretch 1.460 to 1.467 on all ten.

What the data show:

1. **The two groups reproduce.** Two of ten meshes (1 and 7) read a stretch of 2.16 to 2.21
   and Fy at 100 to 102% of its limit; eight read 1.52 to 1.56 and Fy at 95%.
2. **It is not a measurement artefact of the corner map (H1 rejected for this design).** On
   meshes 1 and 7 the stretch at the quadrature points (2.37 to 2.38) and at the nodes (3.66)
   is higher than the corner reading, and the determinant of the deformation gradient is
   negative at element nodes: the quadratic elements are locally inverted.
3. **It is not incomplete convergence in the residual sense (H4 not supported).** Residuals
   are at the same level in both groups. The step where the event happens takes more passes
   (37 on mesh 1, 25 on mesh 7, against 6 to 20 elsewhere).
4. **It is a sudden local event.** On mesh 1 the histories match the other meshes to 0.1%
   until step 66 of 100. Between steps 67 and 68 (one time step of 0.01 s) the minimum
   determinant at the nodes goes from 0.27 to -0.60, six elements collapse, and Fz drops from
   3.90 N to 2.31 N while the undisturbed meshes continue to 4.28 N. On mesh 7 the same
   happens at steps 67 to 72. After the event the wrench stays apart for the rest of the
   trajectory (largest departure: Fz by 34 to 40% of its peak, Fy by 6 to 8%, torque about z
   by 7 to 28%).
5. **Where.** At the edge of the moving mount (z = 69 to 70.5 mm, the mounting zone starts at
   70 mm), on the side x = -5 to -10, y = +5 to +10 mm. That is the compressed side: the
   undisturbed meshes peak in stretch at the opposite corner (x = +9.5, y = -9.5). The
   collapsed elements are six to nine elements of ordinary quality (0.40 to 0.83), half of
   them inside the mounting zone.
6. **The material there is compressed far more than it is stretched anywhere.** On every
   mesh, collapsed or not, the smallest principal stretch near the moving mount on that side
   is 0.17 to 0.20 (the material squeezed to a fifth of its thickness in one direction). No
   limit in the design problem measures compression; the stretch limit looks at the largest
   principal stretch only, and only outside the mounting zones.
7. **The information itself depends on how close a mesh is to the event.** Among the eight
   meshes that did not collapse, the log det rises as the minimum determinant falls: 31.64 to
   31.76 where it is 0.43 or above, 32.03 at 0.365, 32.22 at 0.124. The whole spread is in the
   weak eigenvalue (2.7e5 to 6.3e5). Some of the information gain of this design comes from
   sitting next to this instability.

Reading so far (not yet a classification): a local collapse under compression at the bonded
edge that feeds back into the reaction (H2), possibly the discrete form of a real fold or
crease that the model cannot represent because it has no self-contact (H3). Poor elements
(H5) are not supported: the collapsed elements have ordinary quality. Open, to be settled by
the remaining runs: whether the bar and the primary candidate show the same compression and
the same event, how the fraction of collapsed meshes changes with mesh size, and whether the
event depends on the time step.
