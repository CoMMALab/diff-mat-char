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
| 1 Diagnosis | 1 reproduce and isolate the mesh-dependent response | reproduced and classified (surface instability under compression at the mount edge); coarse sizes and remaining designs still running |
| 1 Diagnosis | 2 audit of the ten-node element and the safety measurements | element audit done (2a to 2d); patch tests of the brief's list and the traction audit open |
| 2 Qualification | 3 spatial and temporal convergence | started: same-mesh reruns at dt 0.02, 0.01, 0.005 |
| 2 Qualification | 4 mesh-consistent constraints | groundwork: averaged compression measured and reported; its limit awaits the user |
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
   until step 66 of 100. Between steps 67 and 68 (one time step of 0.02 s; the trajectory is 100 steps, 2 s) the minimum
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

### Step 1, second result: the bar against the rigid-bond design (2026-12-25)

The run order on linbox03 was changed (script `~/t5logs/diag2.sh`): a mesh at 2.5 mm costs
about 8.5 minutes of wall time there (meshing 60 to 220 s, sensitivities 115 to 195 s,
rollout 26 to 62 s, the rest measurement and saving, on a machine with a load of 20 to 33),
and one at 1.8 mm about 38 minutes (305 + 841 + 285 s before measurement). The bar and the
primary candidate at 2.5 mm now come first. The one 1.8 mm mesh of "ffd, joint, rigid bond"
that finished before the change collapsed too: stretch corner 2.309 / quadrature 2.346 /
nodes 2.888, minimum node determinant -0.095, Fy 101.4%, log det 31.876, 63 passes in the
worst step.

The bar under its best trajectory, first seven 2.5 mm meshes: log det 30.595 to 30.604,
stretch corner 1.404 to 1.416 / quadrature 1.400 to 1.412 / nodes 1.417 to 1.425, minimum
node determinant 0.536 to 0.579, Fy 95.7% on all, at most 19 passes in a step. No collapse,
no second group, and the three stretch readings agree within 0.02.

Smallest principal stretch at element nodes over the trajectory (1 = undeformed, 0 = flat):

| Design, mesh | whole body | where | designable part |
|---|---|---|---|
| bar, meshes 0 to 3 | 0.28 to 0.31 | corner of the clamped moving face (x -9, y 9.5, z 78.5) | 0.62 to 0.63 |
| rigid-bond design, mesh 2 (no collapse) | 0.17 | same corner | 0.32 |
| rigid-bond design, mesh 3 (no collapse) | 0.19 | same corner | 0.31 |
| rigid-bond design, mesh 6 (near collapse) | 0.12 | edge of the mounting zone (z 69.3) | 0.12 |
| rigid-bond design, mesh 7 (collapsed) | 0.00 | edge of the mounting zone (z 70.1) | 0.02 |

So the bar is compressed to 0.62 in its designable part and the rigid-bond design, before any
collapse, to 0.31: the optimized shape and trajectory doubled the compression at the edge of
the moving mount, and the collapse is where that compression runs away. The corner of the
clamped face reads 0.3 even on the bar; that point is a corner singularity of the clamped
boundary and its value is expected to depend on the mesh.

### Step 1, third result: the primary candidate (2026-12-25)

Bar, all ten 2.5 mm meshes: log det 30.595 to 30.611, no collapse (minimum node determinant
0.516 to 0.579).

Primary candidate ("ffd, joint"), first eight 2.5 mm meshes: log det 31.451 to 31.471, stretch
corner 1.450 to 1.469 / quadrature 1.441 to 1.459 / nodes 1.464 to 1.473, minimum node
determinant 0.455 to 0.522, Fy 95.5% on all, at most 21 passes in a step. No collapse and no
second group. Smallest principal stretch (meshes 0 to 2): 0.25 to 0.26 at the corner of the
clamped face, 0.41 to 0.47 in the designable part.

| Design | compression in the designable part | meshes collapsed at 2.5 mm | log det range at 2.5 mm |
|---|---|---|---|
| bar, its best trajectory | 0.62 to 0.63 | 0 of 10 | 0.016 |
| ffd, joint (primary) | 0.41 to 0.47 | 0 of 8 so far | 0.020 |
| ffd, joint, rigid bond | 0.31 to 0.32 before collapse | 2 of 10 (and 1 of 1 at 1.8 mm) | 0.76 |

The order of the three designs in compression is the order in which the mesh dependence
appears. Still open for the primary candidate: its 1.8 mm meshes (earlier record: log det
31.48 to 31.62 on six meshes, a spread seven times that at 2.5 mm).

Primary candidate, all ten 2.5 mm meshes: log det 31.451 to 31.471, 0 of 10 collapsed.

### Step 1, fourth result: the collapsed state is cheaper only under the element's 4-point rule (2026-12-25)

The megakernel integrates the energy of a ten-node element with four quadrature points (exact
for degree 2). On the collapsed meshes the determinant is negative at nodes while positive at
all four quadrature points, so I integrated the stable neo-Hookean energy of the saved
displacement fields a second way: 165 interior points per element on a uniform barycentric
lattice (scratch analysis, not yet a committed tool; same material constants).

Rigid-bond design, 2.5 mm, total elastic energy in mJ:

| Mesh, step | 4-point rule (what the solver minimizes) | dense sampling | difference | elements with inverted volume |
|---|---|---|---|---|
| 1 (collapses at 68), step 60 | 283.68 | 284.35 | +0.24% | 0 |
| 1, step 67 | 352.46 | 353.47 | +0.29% | 0 |
| 1, step 68 | 351.61 | 359.24 | +2.17% | 4 |
| 1, step 100 | 374.21 | 391.19 | +4.54% | 6 (0.27 mm3) |
| 7 (collapsed), step 100 | 372.40 | 393.70 | +5.72% | 11 (0.29 mm3) |
| 2 (not collapsed), step 100 | 384.82 | 385.84 | +0.26% | 0 |
| 6 (near collapse), step 100 | 384.39 | 385.55 | +0.30% | 0 |

- Away from the event the 4-point rule is 0.24 to 0.30% below the dense value on every mesh.
- In the collapsed state it is 17 to 21 mJ below, and the shortfall sits in a few elements
  whose dense energy is two to five times what the solver charges them (one element: charged
  2.6 mJ, dense 5.9 mJ).
- Under the 4-point rule the collapsed end state is 10 to 12 mJ cheaper than the uncollapsed
  one (372 to 374 against 384 to 385). Under dense sampling it is 5 to 8 mJ dearer (391 to
  394 against 386). The spread between the two uncollapsed meshes is 0.4 mJ.

So the collapse lowers the energy the solver sees, and raises the energy of the same
displacement field integrated finely. The elements fold between their quadrature points,
where the rule does not look. This points to under-integration of the quadratic element
under strong compression as the mechanism (a numerical artefact of the discretization, the
brief's "quadrature error" and "local element inversion" together), and away from a physical
buckling. It is not yet proven: the proof is a minimal problem solved with the 4-point rule
and with a higher rule (Step 2), and that test comes before any change to diff-vbd.

### Step 1, fifth result: a static re-solve of the patch around the collapse (2026-12-25)

Method (scratch script, CPU, float64, to become a committed tool in Step 2): take the saved
mesh, cut out the elements whose centroid lies within 7 mm of (-8.5, 9.3, 69.7) (325 to 361
elements, 386 to 436 free nodes), hold the patch's outer nodes at their saved positions of a
given step, and minimize the patch's elastic energy over the free nodes with L-BFGS (gradient
below 2e-6). Two integration rules: the solver's 4 points, and 32 points (the same rule in
each of the 8 sub-tetrahedra of a regular refinement). Two starts: the saved state, and the
saved state of step 60 (before the event). Inertia is left out; the check on that is that the
4-point solve started from the saved state stays on it (it does, within 0.0001 mm).

| Mesh, boundary data | Rule | Start | min node det | elements inverted at a node | patch energy 4-pt / 32-pt, mJ |
|---|---|---|---|---|---|
| 2 (never collapsed), step 100 | 4 | saved | 0.750 | 0 | 41.87 / 41.88 |
| 2, step 100 | 4 | step 60 | -0.088 | 3 | 47.23 / 61.47 |
| 2, step 100 | 32 | saved | 0.744 | 0 | 41.87 / 41.87 |
| 2, step 100 | 32 | step 60 | 0.744 | 0 | 41.87 / 41.87 |
| 6 (near collapse), step 100 | 4 | saved | 0.226 | 0 | 43.46 / 43.51 |
| 6, step 100 | 4 | step 60 | -0.485 | 3 | 47.86 / 58.89 |
| 6, step 100 | 32 | saved | 0.293 | 0 | 43.46 / 43.49 |
| 6, step 100 | 32 | step 60 | 0.293 | 0 | 43.46 / 43.49 |
| 1 (collapsed at 68), step 67 | 4 | both | 0.271 | 0 | 39.25 / 39.28 |
| 1, step 67 | 32 | both | 0.321 | 0 | 39.26 / 39.27 |
| 1, step 100 | 4 | saved | -0.240 | 3 | 48.43 / 59.66 |
| 1, step 100 | 4 | step 60 | -0.224 | 3 | 45.16 / 65.33 |
| 1, step 100 | 32 | saved | -0.121 | 2 | 50.78 / 53.78 |
| 1, step 100 | 32 | step 60 | -0.043 | 2 | 52.40 / 54.02 |

What this establishes:

- **With the 4-point rule the discrete problem has more than one equilibrium.** On meshes 2
  and 6, which never collapsed in the rollout, the same boundary data admit the uncollapsed
  state and a second, collapsed state with elements inverted at their nodes. Which one a
  solve reaches depends on where it starts.
- **With the 32-point rule the second equilibrium is gone on those meshes**: both starts reach
  the same uncollapsed state, which differs from the 4-point one by 0.01 to 0.09 mm.
- **On the mesh that did collapse, the finer rule does not undo it** with the collapsed
  rollout's boundary data: two elements stay inverted at a node (-0.04 to -0.12 against
  -0.24). Those boundary data already contain the collapse of the surroundings, so this case
  does not separate the two effects. It does show that under this much compression the
  element can invert at its nodes even when integrated finely.

Classification for Gate 1 (evidence above; confirmation in a minimal committed test is Step 2):
the two-population response is **spurious collapsed equilibria of the ten-node element
integrated with four points, under strong compression at the edge of the moving mount**. The
brief's categories: quadrature error leading to local element inversion, which then changes
the reaction (multiple discrete equilibria that the continuum problem, integrated finely,
does not show in the cases tested). Not supported: a stretch-measurement artefact,
incomplete convergence, poor element quality, a reaction-measurement error. Not tested yet:
time-step dependence, and whether the real material folds at this compression (the model has
no self-contact, so it could not show it).

Two remedies follow, to be weighed in Steps 2 and 4, neither taken yet:
1. integrate the element more finely in diff-vbd (a solver change, on `experiment-design`,
   only after the minimal test; cost to be measured);
2. limit compression in the design problem (smallest principal stretch or determinant at the
   nodes, mounting zone edge included), so that designs stay out of the regime. The bar sits
   at 0.62, the primary candidate at 0.41 to 0.47, the collapsing design at 0.31.

### Step 1, sixth result: 1.8 mm, and the rigid-bond bar (2026-12-25)

"ffd, joint, rigid bond" at 1.8 mm, five meshes (four on this machine in
`runs/thrust6/diagnose_local`, one on linbox03):

| Mesh | log det | stretch corner / quadrature / nodes | min det at quadrature / nodes | Fy use | most passes in a step |
|---|---|---|---|---|---|
| linbox03 0 | 31.876 | 2.309 / 2.346 / 2.888 | 0.190 / -0.095 | 1.014 | 63 |
| local 0 | 31.769 | 1.551 / 1.681 / 2.153 | 0.268 / -0.260 | 0.948 | 93 |
| local 1 | 31.654 | 1.512 / 1.637 / 1.896 | 0.240 / -0.056 | 0.948 | 31 |
| local 2 | 31.794 | 2.665 / 2.288 / 2.874 | 0.232 / -0.186 | 1.032 | 49 |
| local 3 | 33.249 | 2.252 / 2.363 / 3.166 | 0.262 / -0.264 | 1.020 | 55 |

- All five meshes have elements inverted at a node (2 of 10 at 2.5 mm). The collapse becomes
  the rule as the mesh is refined, not the exception.
- On two of the five the corner reading (1.51 to 1.55, the measure the limit is judged by)
  shows nothing, while the nodes read 1.9 to 2.2 and a negative determinant. At this size
  the corner measure under-reports.
- The log det ranges from 31.65 to 33.25: a spread of 1.6 on one design.

"bar, its best trajectory, continued, rigid bond", nine 2.5 mm meshes: log det 30.703 to
30.725, minimum node determinant 0.528 to 0.545, Fy 94.9 to 95.1%, no collapse.

### Step 1, seventh result: the primary candidate at 1.8 mm, and the repaired rigid-bond design (2026-12-25)

"ffd, joint" (primary) at 1.8 mm, first three meshes (this machine): log det 31.495, 31.484,
31.505; stretch corner 1.462 to 1.470 / quadrature 1.453 to 1.455 / nodes 1.472 to 1.494; Fy
95.3 to 95.4%; at most 26 passes in a step. The minimum node determinant over the trajectory
is -0.03, -0.12, -0.10, so there is an inverted node here too, but of a different kind: one
element at the corner of the clamped moving face (x -9.8, y 9.1, z 79.7, inside the mounting
zone, where the prescribed boundary meets the free surface), between steps 50 and 100, with
no visible effect on the wrench or the information (log det range 0.021). In the designable
part the smallest principal stretch is 0.45 to 0.49 and nothing collapses.

"ffd, joint_fine, rigid bond" (the trajectory scaled by 0.98) at 2.5 mm, first seven meshes:
six read log det 31.501 to 31.527 with minimum node determinant 0.40 to 0.51; one (mesh 4)
reads **log det 32.525** with node determinant -0.366 and node stretch 1.915, while its
corner stretch is 1.527 and Fy 92.6%. That mesh passes every limit as judged today and
reports a log det 1.0 above its siblings. The limits as measured do not see the event.

Collapse counts so far (an element inverted at a node, outside the corner of the clamped face):

| Design | 2.5 mm | 1.8 mm |
|---|---|---|
| bar, its best trajectory | 0 of 10 | pending |
| bar, continued, rigid bond | 0 of 10 | - |
| ffd, joint (primary) | 0 of 10 | 0 of 5 (one element inverted at the clamped corner on each; log det 31.484 to 31.508) |
| ffd, joint_fine, rigid bond | 1 of 7 | - |
| ffd, joint, rigid bond | 2 of 10 | 5 of 5 |

## Step 2: audit of the ten-node element (started 2026-12-25)

### 2a. Two minimal problems that do NOT reproduce the collapse (negative results)

Scratch scripts, CPU, float64, stable neo-Hookean with the specimen's constants.

1. **One element, corners held at a homogeneous compressed state, mid-edge nodes free.** The
   Hessian over the mid-edge nodes turns negative already at mild compression (uniaxial
   stress between 0.8 and 0.6, confined at 0.8), identically for the 4-point and the 32-point
   rule. This is not a test of the rule: all ten nodes of a tetrahedron lie on its boundary,
   so freeing the mid-edge nodes frees part of the boundary. Discarded as a diagnostic.
2. **A cube of 12 elements around a centre node, every boundary node on a homogeneous
   plane-strain compression (stretch 0.6 down to 0.2), the 9 interior nodes free.** 40 random
   starts per case (interior nodes displaced by 15% and 50% of the cube's half-width), both
   rules: every solve returned to the homogeneous state, no inverted node, no state of lower
   energy. Under a homogeneous state held on the whole boundary, the 4-point rule produces no
   spurious equilibrium even at a stretch of 0.2.

So under-integration alone, in the interior of a compressed body, does not produce the
collapse. What the specimen has and these problems lack: a **free surface** under
compression next to a clamped zone (the collapsed elements sit at x = -9.7, y = +9.9, on
the edge of the 20 mm cross-section) and a strain gradient.

That matters for the reading of Step 1. A compressed free surface of a neo-Hookean solid is
physically unstable: wrinkling (Biot) at a stretch of 0.54 in plane strain and 0.44 in
uniaxial compression, creasing earlier, near 0.65 in plane strain (literature values for the
incompressible material, quoted from memory, to be checked against a source before they are
used as a limit). The designs here reach 0.31 to 0.47 at that surface. Beyond the threshold
the continuum problem has no preferred wavelength, so a discrete solution depends on the
mesh by its nature, and the real specimen would fold on itself, which the model cannot
represent (no self-contact).

Revised reading (replaces "away from a physical buckling" in the fourth result): the event
is a **surface instability under compression at the mount edge**, whose discrete form
depends on the mesh and on the integration rule. The 4-point rule makes it easier to reach
(a second equilibrium on meshes where the 32-point rule has one), but the 32-point rule does
not remove it on the mesh that collapsed. Both remedies stay on the table; the compression
limit now has a physical basis as well as a numerical one.

Next in Step 2: a block with a free surface under plane-strain compression, critical stretch
with each rule and at several mesh sizes against the Biot value; then the patch tests the
brief lists, and the re-solve tool committed with a regression test.

### 2b. A block with a free surface under plane-strain compression (2026-12-25)

Scratch script, CPU, float64. A block 2 x 1 (length x height) of ten-node elements (cubes
split into six), n elements through the height: ends prescribed in x and sliding, bottom
held in z and sliding, plane strain in y, top free. The homogeneous compressed state
satisfies every condition. The smallest eigenvalue of the energy Hessian at that state, over
the free degrees of freedom, changes sign at a critical stretch (at the homogeneous state
the Hessian's integrand is of degree 2, so the 4-point rule is exact and the threshold does
not depend on the rule):

| Elements through the height | Elements | Critical stretch |
|---|---|---|
| 2 | 48 | 0.469 |
| 4 | 192 | 0.514 |
| 6 | 432 | 0.526 |
| 8 | 768 | 0.530 |

- The threshold rises toward about 0.53 to 0.54 as the mesh is refined. The classical
  surface (Biot) instability of an incompressible neo-Hookean half-space in plane strain is
  at 0.544 (from memory; this material is compressible, nu 0.45, and the stable form, so
  the limit need not coincide).
- **A coarser mesh is stable to deeper compression than a finer one.** That is the pattern
  in the specimen: 2 of 10 meshes collapse at 2.5 mm, 5 of 5 at 1.8 mm.
- Past the threshold (0.01 to 0.08 below it), following the unstable direction, both rules
  go to a state far from the homogeneous one (node displacements of several element sizes,
  energy 26 to 62% of the homogeneous value) with elements at or past inversion; the 4-point
  rule inverts elements in 4 of 6 cases, the 32-point rule in 2 of 6. Neither rule yields a
  mesh-independent answer there.

Conclusion of 2a and 2b: the element reproduces a real instability of the continuum
problem, the surface instability of a compressed free surface. The response after it is not
a property of the model that converges with the mesh (and the physical specimen would fold
into self-contact). The integration rule changes how the post-instability state looks, not
whether it happens. **The design problem has to keep the specimen above the threshold; a
finer integration rule does not cure it.**

### 2c. The audit as committed code (2026-12-25)

`src/diff_mat_char/geometry_design/element_audit.py` holds the three problems (the
free-surface block, the held cube, the patch re-solve of a saved rollout) with the solver's
energy density and both rules; `tests/test_geometry_design_element_audit.py` pins: the
density equals diff-vbd's on random states including inverted ones; the two rules agree on a
homogeneous state and differ on a folded element; the free-surface thresholds 0.4694 and
0.5136 (two and four elements through the height) and their order; the held cube has no
second equilibrium at a stretch of 0.3 with either rule. 4 passed (with the 3 of `diagnose`:
7 passed in 35 s). The committed patch re-solve reproduces the scratch numbers on mesh 2
(4-point from step 60: node determinant -0.088, 3 elements inverted; 32-point: 0.744, none).

    uv run python -m diff_mat_char.geometry_design.element_audit --threshold 2 4 6 8
    uv run python -m diff_mat_char.geometry_design.element_audit --patch runs/thrust6/diagnose/ffd_joint_rigid_bond/2.5/mesh_002.npz --step 100 --start-step 60

### 2d. The literature values, checked (2026-12-25)

For an incompressible neo-Hookean half-space (web search, 2026-12-25):

| Instability | Plane strain | Uniaxial compression | Equibiaxial |
|---|---|---|---|
| wrinkling (Biot 1963, linear perturbation), stretch | 0.54 (strain 0.456) | 0.44 | 0.66 |
| creasing (Gent and Cho, experiment; Hong, Zhao and Suo 2009; Hohlfeld and Mahadevan), stretch | 0.65 (strain 0.35) | 0.56 (strain 0.44) | - |

Creasing is the one seen in experiments; it is a finite-amplitude instability that a linear
stability analysis (and a smooth finite-element solution without self-contact and without an
imperfection) does not find, which is why the discrete threshold of 2b tends to the wrinkling
value and not to the creasing one. Sources:
Hong, Zhao, Suo, "Formation of creases on the surfaces of elastomers and gels"
(http://zhao.mit.edu/wp-content/uploads/2019/01/24.pdf); the Harvard thesis "Mechanical
Instabilities of Soft Materials: Creases, Wrinkles, Folds..."
(https://dash.harvard.edu/bitstreams/2c82aaaa-aac0-434c-b889-4a98a9249d86/download); "Wrinkle
surface instability of an inhomogeneous elastic block with graded stiffness"
(https://royalsocietypublishing.org/rspa/article/473/2200/20160882/79895/); the review
"Mechanical Instabilities: From Failure Mechanism to Functionality"
(https://zhaolab.stanford.edu/sites/g/files/sbiybj21256/files/media/file/mechanical-instabilities-reviewpaper.pdf).

Against these: the bar reads 0.62 in its designable part (just past the plane-strain
creasing value, above every wrinkling value), the primary candidate 0.41 to 0.47, the
rigid-bond design 0.31. These are pointwise node values next to a clamped zone, where the
strain concentrates, so they overstate the compression of the surface at the scale of a
crease; a compression measure for the design problem has to be averaged the way the stretch
is (Step 4), and its limit is a decision for the user.

## Step 4 groundwork: a compression measure, measured before it is defined (2026-12-25)

Scratch analysis on the saved rollouts: the smallest principal stretch of the element-mean
deformation gradient, pointwise (r = 0) and averaged by rest volume over a radius r around
each element (the same operator as the averaged stretch of `safety.py`), over all elements,
mounting zones included. "Before" is the minimum over steps 0 to 65 (before any collapse),
"whole" over the trajectory.

| Design, size (meshes) | r = 0, before | r = 5 mm, before | r = 5 mm, whole | r = 2.5 mm, whole | r = 1.5 mm, whole |
|---|---|---|---|---|---|
| bar, 2.5 mm (3) | 0.532 to 0.540 | 0.697 to 0.698 | 0.690 to 0.692 | 0.630 to 0.635 | 0.583 to 0.590 |
| primary, 2.5 mm (3) | 0.488 to 0.492 | 0.655 to 0.659 | 0.653 to 0.657 | 0.589 to 0.592 | 0.525 to 0.552 |
| primary, 1.8 mm (3) | 0.216 to 0.468 | 0.641 to 0.649 | 0.640 to 0.646 | 0.566 to 0.584 | 0.448 to 0.557 |
| rigid bond, 2.5 mm, not collapsed (6) | 0.453 to 0.489 | 0.648 to 0.655 | 0.627 to 0.636 | 0.543 to 0.567 | 0.494 to 0.522 |
| rigid bond, 2.5 mm, collapsed (2) | 0.436 to 0.478 | 0.649 to 0.650 | 0.443 to 0.450 | 0.003 to 0.029 | 0.034 to 0.057 |
| rigid bond, 1.8 mm, all collapsed (3) | 0.168 to 0.432 | 0.632 to 0.640 | 0.355 to 0.583 | 0.001 to 0.190 | 0.000 to 0.046 |

- The pointwise value does not converge (0.49 at 2.5 mm, 0.22 to 0.47 at 1.8 mm on the same
  design): it sits at the corner singularity of the clamped face. It cannot carry a limit.
- The 5 mm average is consistent between meshes to about 0.005 at one size and drifts by
  about 0.01 from 2.5 to 1.8 mm. Smaller radii drift more.
- On it the three designs order as bar 0.69, primary 0.64 to 0.66, rigid bond 0.63 before it
  collapses. The collapse appears between 0.63 and 0.65 on this measure, which happens to be
  the plane-strain creasing stretch (0.65).
- **The primary candidate sits at the edge of the regime**, not safely outside it: 0.653 to
  0.657 at 2.5 mm and 0.640 to 0.646 at 1.8 mm. Its clean record at 2.5 mm and its single
  inverted element at the clamped corner at 1.8 mm are consistent with that.

Not yet done: the measure as code in `safety.py` and `diagnose.py`, its smooth form and
gradient, its convergence over all sizes (5 to 1.8 mm), and the limit value (a decision for
the user; the candidates are the creasing stretch 0.65 and the wrinkling stretch 0.54, on
the 5 mm average).

Addendum to 2b (same block, Poisson ratio 0.499 instead of 0.45): no threshold above 0.4 with
two elements through the height, 0.472 with four, 0.487 with six. The nearly incompressible
block is stable to deeper compression at a given mesh and approaches its limit more slowly;
the trend with refinement is the same.

## Step 3 (started): the collapse does not depend on the time step (2026-12-25)

`diagnose --rerun FILE --dt ...` rebuilds the specimen from a saved mesh file (exactly the
saved mesh, checked node for node) and rolls the same trajectory out with another time step.
Rigid-bond joint design, four saved 2.5 mm meshes:

| Mesh | dt 0.02 s (100 steps) | dt 0.01 s (200) | dt 0.005 s (400) |
|---|---|---|---|
| 1 (collapsed) | node det -0.595, first inverted at 1.360 s | -0.597, 1.360 s | -0.614, 1.355 s |
| 7 (collapsed) | -0.334, 1.340 s | -0.334, 1.330 s | -0.335, 1.330 s |
| 6 (near collapse) | +0.124, never | +0.124, never | +0.124, never |
| 2 (clean) | +0.433, never | +0.433, never | +0.433, never |

- The rerun at 0.02 s reproduces the original run to the printed digits (-0.595, -0.334,
  0.124, 0.433): the rollout is repeatable on a given mesh.
- A mesh that collapses does so at the same physical time (within one step) and to the same
  depth at all three time steps; a mesh that does not collapse does not at any of them. The
  event is a property of the mesh and the load path, not of the time integration.
- Averaged compression (5 mm) over the trajectory: 0.443 and 0.450 on the collapsed meshes,
  0.628 and 0.636 on the others, the same at every time step.
- Cost: 20, 33 to 34 and 58 to 60 s per rollout at 2.5 mm (787, 1218 and 2202 passes).

The bar at 1.8 mm (three meshes, this machine): log det 30.593, 30.624, 30.612; stretch
corner 1.407 to 1.418; Fy 95.5 to 95.7%; no inverted node (minimum node determinant 0.381,
0.011, 0.038, at the corner of the clamped face). The bar's spread at 1.8 mm (0.031) is
twice that at 2.5 mm (0.016).

"ffd, joint_fine, rigid bond" at 2.5 mm, all ten meshes: eight at log det 31.501 to 31.527,
two outliers at 32.525 (node det -0.366) and 32.039 (node det +0.240, node stretch 1.729),
both with corner stretch 1.51 to 1.53 and Fy 92.3 to 92.6%, inside every limit as judged
today.

## A viewer without Blender (2026-12-27, at the user's request)

`src/diff_mat_char/geometry_design/view.py` writes one self-contained HTML page per rollout
(WebGL, nothing loaded from the network, about 6 MB at 2.5 mm): the deforming surface through
the mid-edge nodes, coloured by largest or smallest principal stretch, time slider, wrench
readout with each limit's peak use, mesh lines, the undeformed outline, orbit / pan / zoom,
`?t=1.4` in the address to open paused at a time. It reads a mesh file saved by `diagnose`
(seconds) or rolls a named design out on a fresh mesh. Tests: `tests/test_geometry_design_view.py`
(3 passed). Checked by rendering in Firefox under a virtual display.

    uv run python -m diff_mat_char.geometry_design.view --mesh runs/thrust6/diagnose/ffd_joint/2.5/mesh_000.npz
    uv run python -m diff_mat_char.geometry_design.view --design "ffd, joint" --size 5

## State on 2026-12-27

- linbox03: every stage that could run has finished. Stages c (5 and 3.5 mm, all designs) and
  d (three designs at 2.5 mm) did not run: the name "ffd, joint_continued, wide range" is not
  a saved design there, and the argument check refused the whole stage. To rerun with the
  names that exist.
- Primary candidate at 1.8 mm, ten meshes on this machine: log det 31.463 to 31.582.
  Rigid-bond joint design at 1.8 mm, ten on this machine: inverted at a node on all ten.
- Suite on `7dcda65` (this machine, alone on the GPU, 64 min): 346 passed, 5 skipped, the 9
  known errors, the known legacy GPU failure, and two more failures, both finite-difference
  comparisons on a fresh mesh that missed their tolerance narrowly:
  `test_geometry_design_ffd.py::test_the_information_gradient_in_the_design_variables_matches_finite_differences`
  (8.8e-6 against an allowed 4.0e-6) and
  `test_geometry_design_shape_sensitivity.py::test_wrench_derivative_along_a_field_direction_matches_finite_differences_of_rollouts`
  (5.05e-4 against 5.0e-4). Rerun alone: the second passed, the first failed again (9.4e-6).
  Nothing these tests exercise was changed in Thrust 6; whether the first is a regression or
  a mesh-dependent margin is being checked by running it three times here and three times on
  `cb4258d` (`runs/t6logs/retest_ffd.log`). Not resolved yet.

The FFD information-gradient test, rerun (2026-12-27): 3 of 3 passed on the current code and
3 of 3 on `cb4258d`. With the two failures before, 2 of 5 on the current code: a margin that
depends on the fresh mesh the test makes, not a regression (nothing it exercises differs
between the two commits). The test's tolerance is left alone; a fixed mesh for it is a
candidate fix, not done.

## Step 4: the compression limit and its differentiable form (2026-12-27)

**Decision (user, 2026-12-27): the compression limit is 0.65** on the 5 mm averaged smallest
principal stretch, everywhere, mounting zones included.

What changed in code, and what is pinned:

- `constraints.Limits.min_nonlocal_compression = 0.65` (0 means no limit). `constraints.RIGID`
  is the limit set as it was before (no compression limit); `constraints.BONDED` derives from
  it. `designs.OPTIONS` / `STEERED` (BONDED) and `designs.RIGID_OPTIONS` (now RIGID) therefore
  judge every earlier design exactly as before; the demo's rows and claims are unchanged.
  Only `Options()` with the default limits (new Thrust 6 work) carries the new limit.
- `safety.Safety` has a `compression` field (the trajectory's minimum), written to records;
  `safety.compression_usage(found, limits)` is `(1 - compression) / (1 - limit)`: 0 at rest,
  1 at the limit, 0 when there is none. `optimize_geometry._violations` and the demo's
  "safety" control report it.
- `safety_gradient.SmoothCompression`: the same quantity as a smooth maximum over elements
  and steps with gradients with respect to the deformed positions and the rest positions,
  kept apart from the three measures of `SmoothSafety` so that those are computed as before.
  Same frozen neighbourhoods, window and sharpness; elements whose two smallest principal
  stretches coincide, or whose smallest is zero, are left out of the sum. `cost` and `charge`
  give `state_cost`s for the geometry adjoint.

Checks:

- Gradients against central differences of the same smooth function, along random directions
  in positions and in rest positions, linear and quadratic bar, both smooth maxima: within
  1e-6 relative (the tolerance of the existing three measures). 31 passed in the two test
  files (cuda-marked adjoint tests not included in this run), 58 passed in the files around
  limits, the demo's judgement and the new tools.
- Gap of each smooth maximum to the exact usage, on saved rollouts (the brief's comparison of
  the unnormalized and the weighted log-sum-exp):

| Rollout | exact usage (compression) | lse, sharpness 80 / 160 / 320 | volume-weighted mean, 80 / 160 / 320 |
|---|---|---|---|
| bar, 2.5 mm | 0.883 (0.691) | +0.052 / +0.020 / +0.007 | -0.127 / -0.070 / -0.037 |
| primary, 2.5 mm, mesh 0 | 0.984 (0.656) | +0.049 / +0.020 / +0.008 | -0.132 / -0.071 / -0.037 |
| primary, 2.5 mm, mesh 1 | 0.992 (0.653) | +0.039 / +0.015 / +0.006 | -0.138 / -0.074 / -0.038 |
| primary, 1.8 mm (every 4th step kept) | 1.029 (0.640) | +0.022 / +0.005 / +0.001 | -0.158 / -0.086 / -0.044 |
| bar, 1.8 mm (every 4th step kept) | 0.908 (0.682) | +0.035 / +0.010 / +0.002 | -0.140 / -0.078 / -0.042 |

  The unnormalized log-sum-exp at 160 sits 0.015 to 0.020 of the limit above the exact value
  at 2.5 mm (the same band as the three measures in Thrust 5); the weighted mean sits 0.07 to
  0.09 below, four times further, and its gap drifts with the mesh by about as much as the
  log-sum-exp's. The steering maximum stays the log-sum-exp at 160. (The 1.8 mm rows have a
  quarter of the steps, so their log-sum-exp gap is not comparable with the 2.5 mm rows.)
- Cost of one value with gradients: 3.4 s at 2.5 mm (101 steps), 7.9 s at 1.8 mm (26 steps).

**Consequence for the primary candidate.** Under the limit of 0.65 its usage is 0.98 to 0.99
at 2.5 mm (inside) and 1.03 at 1.8 mm (compression 0.640: outside, by 0.010). By the claim
rule (inside every limit on every mesh at both sizes) the primary candidate does not pass
the new limit at 1.8 mm. The bar passes at both sizes (0.88 and 0.91). The full table over
all saved meshes is the next thing to compute.

Not yet done: the charge wired into the optimizer and the trajectory search, the usage in
the co-design's constraint vector, the adjoint check through the FFD map on a rollout, the
suite on this code.

### Every saved rollout against the compression limit of 0.65 (2026-12-28)

The trajectory minimum of the 5 mm averaged compression, from the saved positions (at 1.8 mm
every fourth step is kept, so those minima can only be too high):

| Design | Size | Meshes | Compression | Below 0.65 | log det | Meshes with an inverted node |
|---|---|---|---|---|---|---|
| bar, its best trajectory | 5 mm | 3 | 0.710 to 0.718 | 0 | 30.710 to 30.747 | 0 |
| bar, its best trajectory | 2.5 mm | 10 | 0.687 to 0.694 | 0 | 30.595 to 30.611 | 0 |
| bar, its best trajectory | 1.8 mm | 13 | 0.681 to 0.684 | 0 | 30.593 to 30.641 | 1 |
| bar, continued, rigid bond | 2.5 mm | 10 | 0.676 to 0.687 | 0 | 30.703 to 30.730 | 0 |
| ffd, joint (primary) | 2.5 mm | 10 | 0.649 to 0.661 | 1 | 31.451 to 31.471 | 0 |
| ffd, joint (primary) | 1.8 mm | 20 | 0.623 to 0.651 | 19 | 31.458 to 31.582 | 14 |
| ffd, joint_fine, rigid bond | 2.5 mm | 10 | 0.623 to 0.639 | 10 | 31.501 to 32.525 | 1 |
| ffd, joint, rigid bond | 2.5 mm | 10 | 0.443 to 0.636 | 10 | 31.644 to 32.405 | 2 |
| ffd, joint, rigid bond | 1.8 mm | 20 | 0.293 to 0.619 | 20 | 31.565 to 33.249 | 20 |

- The bar is inside the limit on all 36 meshes, with a margin of 0.03 to 0.07.
- **The primary candidate is outside the limit on 1 of 10 meshes at 2.5 mm and on 19 of 20 at
  1.8 mm.** Under the limit decided on 2026-12-27 it is not an admissible design. It keeps its
  place in the record under the limits it was made for; under the new limits there is, at
  this point, no admissible design that beats the bar.
- The measure drifts toward more compression as the mesh is refined: the bar reads 0.714,
  0.691, 0.683 at 5, 2.5, 1.8 mm; the primary candidate 0.655 and 0.640 at 2.5 and 1.8 mm.
  The drift from 2.5 to 1.8 mm is 0.008 on the bar and 0.015 on the primary candidate; it has
  not stopped, so a design must be judged at 1.8 mm, as the stretch already is.
- The limit separates what the earlier limits could not: every mesh whose log det was
  inflated by a collapse is below 0.65.

### The compression in the optimizer and in the trajectory problem (2026-12-28)

- Suite on `2c91206` (this machine, 66 min): **362 passed, 5 skipped, the 9 known errors, no
  failure** (the legacy GPU test passed this time, and both mesh-dependent finite-difference
  tests passed).
- `optimize_geometry.optimize_shape`: where the limits carry a compression limit and the
  safety gradient is on, the smooth compression is charged beyond the safety target with the
  safety gradient's weight, inside the objective and with its gradient, beside the three
  measures; without the gradient it joins the after-the-fact charge. Each row records
  `compression_use` and `smooth_compression_use`, and the log prints the compression.
- `codesign.ShapeDesignProblem`: the usage vector has a thirteenth entry, "compression",
  against the safety target; it is exactly 0 under limits without a compression limit, so
  trajectory searches under the earlier limits follow the same path.
- Adjoint check (`test_the_adjoint_carries_the_smooth_compression_to_the_ffd_design_variables`):
  the smooth compression usage as a state cost of the information gradient, pulled back
  through the FFD map, against central differences of full rollouts on the same mesh, three
  directions, within 2e-4 relative: passed.
- Tests of the three affected files: 38 passed and 2 failed at first; both were the tests'
  own expectations. One asserted twelve usage entries (now thirteen). The other compared a
  derivative of 6.3e-5 with its central difference to 1e-6 relative and missed by a
  difference of 1.05e-10, which is the round-off of the difference itself (values of order
  1, step 1e-6); it now also allows 3e-10 absolute, with that reasoning written in the
  test. After the two changes: 12 passed (the affected tests), with the 38 unchanged.

## Step 6 (started): designs under the compression limit (2026-12-28)

`designs.COMPRESSION = "t8"`: files `t8_...`, names ending ", compression limit", optimized
and judged under `designs.COMPRESSION_OPTIONS` (the rigid-bond rules with
`constraints.LIMITS`: stretch 2.5, rigid bond, compression 0.65; safety gradient on, so the
compression steers the shape phase and counts in the trajectory phase).
`designs.options_of(name)` gives the rules a saved design is judged under; the demo and
`extend` use it. The baseline under these rules is the rigid-bond bar ("bar, its best
trajectory, continued, rigid bond": 30.703 to 30.730 at 2.5 mm, compression 0.676 to 0.687).

Runs, in order:

1. `--backend ffd --mode joint_fine --tag t8 --from-tag t4`: the primary candidate's shape
   with its trajectory scaled down in steps of 2% until three fresh 1.8 mm meshes are inside
   every limit, compression included. The cheapest admissible design: it measures what the
   primary candidate is worth once it obeys the limit. Running on this machine
   (`runs/t6logs/t8_fine.log`).
2. `--backend ffd --mode joint_continued --tag t8 --start-scale s`: geometry and trajectory
   phases from the primary candidate, steered by the compression. `s` from run 1.
3. The same from the bar (`--mode joint --tag t8`), to see whether the optimizer reaches the
   same place without the primary candidate as a start.

### Run 1 in progress, and the first 5 mm rows (2026-12-28, 02:15)

Run 1, first attempt (scale 1.000, three fresh 1.8 mm meshes, every step read): log det
31.481 (sd 0.012), compression 0.647, 0.643, 0.649: outside the limit on all three. An attempt
costs about 55 minutes here; the next is scale 0.980.

5 mm meshes (linbox03, ten each), log det and compression:

| Design | log det | compression |
|---|---|---|
| bar, its best trajectory | 30.646 to 30.747 | 0.693 to 0.718 |
| ffd, joint (primary) | 31.487 to 31.594 | 0.678 to 0.688 |
| ffd, joint, steered | 31.542 to 31.604 | 0.663 to 0.694 |
| ffd, joint, wide range | 31.757 to 31.835 | 0.663 to 0.683 |
| ffd, joint_continued, wide range | 31.745 to 31.914 | 0.652 to 0.676 |

The compression read on the 5 mm mesh the optimizer works on is about 0.03 higher than at
2.5 mm and 0.04 higher than at 1.8 mm (primary: 0.683, 0.655, 0.640). A design steered to
the safety target on the 5 mm mesh (usage 0.9, compression 0.685) lands near 0.645 at 1.8 mm,
outside the limit; the validation meshes and the repair catch that today, at the price of a
scaled-down trajectory. A margin measured from this offset is a candidate for the
"conservative single-mesh" formulation of Step 6; not applied yet.

### Run 1: the primary candidate's shape with its trajectory repaired under the compression limit (2026-12-28)

`designs --backend ffd --mode joint_fine --tag t8 --from-tag t4`, three fresh 1.8 mm meshes per
attempt, 100 minutes in all. Saved as `assets/designs/t8_ffd_joint_fine.*` ("ffd, joint_fine,
compression limit").

| Trajectory scale | log det (sd), 1.8 mm | compression | verdict |
|---|---|---|---|
| 1.000 | 31.481 (0.012) | 0.647, 0.643, 0.649 | outside on all three |
| 0.980 | 31.355 (0.003) | one mesh at 0.650 (below the limit in the next digit) | outside on one |
| 0.960 | 31.226 (0.014): 31.218, 31.217, 31.241 | inside | inside every limit |

- Obeying the compression limit costs the primary candidate 0.26 in log det (31.48 to 31.23):
  each 2% of trajectory scale is worth about 0.13.
- At 31.23 it is still about 0.5 above the bar under the same rules (30.70 to 30.73 at
  2.5 mm, 30.737 +- 0.016 on the six 1.8 mm meshes of the earlier record). This is three
  meshes at one size; the claim rule needs it on fresh meshes at both sizes, not done yet.
- Run 2 (continuation from the primary candidate at scale 0.96, compression steering the
  shape phase) started at 03:05 on this machine: `runs/t6logs/t8_continued.log`.

### Run 2 in progress: the geometry phase under the compression limit (2026-12-28, 04:04)

From the primary candidate with its trajectory at 0.96. On the 5 mm optimization mesh the
geometry phase took log det from about 31.30 to 31.505 in 17 evaluations, with the
compression moving from 0.696 to 0.691 (above the steering target, 0.685, so the charge
stayed at zero: the shape gained information without spending compression). On three fresh
2.5 mm meshes per check: 31.204 at the start, then 31.302, 31.350, (31.412 refused: one mesh
at compression 0.648), 31.475, **31.501 (sd 0.006) retained**, inside every limit. The
validation refused one step for the compression limit and the phase recovered on the next.
The trajectory phase started from 31.485 with the compression as the binding target
(usage 1.008 of the target).

### Run 2: continued from the primary candidate under the compression limit (2026-12-28)

`designs --backend ffd --mode joint_continued --tag t8 --start-scale 0.96`, 110 minutes, saved
as `assets/designs/t8_ffd_joint_continued.*` ("ffd, joint_continued, compression limit").

| Stage | log det, three fresh 2.5 mm meshes | note |
|---|---|---|
| start (primary candidate's shape, trajectory at 0.96) | 31.204 | |
| after the geometry phase | 31.501 (sd 0.006) | compression on the 5 mm mesh 0.696 to 0.691 |
| after the trajectory phase (150 trajectories) | **31.645 (sd 0.009)**: 31.636, 31.653, 31.646 | inside every limit at scale 1.000; compression is the binding target (usage 0.999) |

The geometry phase gained 0.30 and the trajectory phase 0.14 at 2.5 mm, all inside the
compression limit as read there. For comparison at 2.5 mm: the primary candidate (which does
not obey the limit) 31.451 to 31.471; the rigid-bond bar 30.703 to 30.730.

Not yet established: 1.8 mm, where the compression reads about 0.015 lower. The repair at
1.8 mm is running (`--mode joint_continued_fine --tag t8`, `runs/t6logs/t8_continued_fine.log`;
`fine_repair` now takes the mode of the design it repairs, so the result is
`t8_ffd_joint_continued_fine.*`).

## Step 3: spatial convergence from the diagnostic meshes (2026-12-28, 05:55; stage c still running)

Ten fresh meshes per cell unless noted; mean (sd) of log det, mean compression (5 mm average,
trajectory minimum), mean pointwise corner stretch of the designable part, mean averaged
stretch. Elements: about 2,100 at 5 mm, 8,500 at 3.5 mm, 17,600 at 2.5 mm, 73,100 at 1.8 mm.

| Design | Size | log det (sd) | range | compression | stretch | averaged stretch |
|---|---|---|---|---|---|---|
| bar, its best trajectory | 5 | 30.710 (0.030) | 30.646 to 30.747 | 0.708 | 1.417 | 1.380 |
| | 3.5 | 30.660 (0.013) | 30.639 to 30.682 | 0.698 | 1.412 | 1.388 |
| | 2.5 | 30.603 (0.005) | 30.595 to 30.611 | 0.691 | 1.412 | 1.394 |
| | 1.8 (13) | 30.621 (0.014) | 30.593 to 30.641 | 0.683 | 1.411 | 1.400 |
| ffd, joint (primary) | 5 | 31.544 (0.034) | 31.487 to 31.594 | 0.683 | 1.450 | 1.412 |
| | 3.5 | 31.512 (0.019) | 31.481 to 31.536 | 0.661 | 1.444 | 1.420 |
| | 2.5 | 31.460 (0.006) | 31.451 to 31.471 | 0.656 | 1.460 | 1.429 |
| | 1.8 (20) | 31.494 (0.029) | 31.458 to 31.582 | 0.640 | 1.462 | 1.434 |
| ffd, joint, rigid bond | 5 | 31.663 (0.025) | 31.639 to 31.718 | 0.660 | 1.502 | 1.445 |
| | 2.5 | 31.883 (0.280) | 31.644 to 32.405 | 0.593 | 1.667 | 1.464 |
| | 1.8 (20) | 31.950 (0.452) | 31.565 to 33.249 | 0.326 | 2.094 | 1.473 |
| ffd, joint_fine, rigid bond | 5 | 31.492 (0.039) | 31.433 to 31.554 | 0.666 | 1.484 | 1.435 |
| | 2.5 | 31.665 (0.345) | 31.501 to 32.525 | 0.633 | 1.524 | 1.455 |
| ffd, joint, steered | 5 | 31.561 (0.018) | 31.542 to 31.604 | 0.678 | 1.441 | 1.400 |
| | 3.5 | 31.542 (0.018) | 31.508 to 31.573 | 0.660 | 1.432 | 1.412 |
| ffd, joint, wide range | 5 | 31.795 (0.028) | 31.757 to 31.835 | 0.672 | 1.462 | 1.413 |
| | 3.5 | 31.787 (0.015) | 31.761 to 31.809 | 0.656 | 1.463 | 1.428 |
| ffd, joint_continued, wide range | 5 | 31.836 (0.051) | 31.745 to 31.914 | 0.668 | 1.426 | 1.388 |

Readings:

- **Designs above a compression of about 0.65 converge; designs below do not.** The bar's and
  the primary candidate's mesh-to-mesh sd falls with refinement to 2.5 mm (0.030, 0.013,
  0.005 and 0.034, 0.019, 0.006) and their means move by 0.05 to 0.11 from 5 to 2.5 mm. The
  rigid-bond designs' sd grows by a factor of ten from 5 to 2.5 mm and again at 1.8 mm.
- **The gain over the bar is steadier than either number.** Primary minus bar: 0.834, 0.852,
  0.857, 0.873 at 5, 3.5, 2.5, 1.8 mm.
- **1.8 mm is not simply "more converged" than 2.5 mm for these two designs:** both means rise
  again (bar +0.018, primary +0.034) and both sds grow (0.014, 0.029). The primary candidate
  at 1.8 mm is below the compression limit on 19 of 20 meshes, and the bar has an inverted
  node at the corner of the clamped face on 1 of 13: the fine mesh resolves the corner
  singularity of the clamp and the onset of the surface instability, which the coarser
  meshes smooth over.
- The compression and the averaged stretch drift monotonically with refinement and have not
  stopped at 1.8 mm (bar: 0.708, 0.698, 0.691, 0.683 and 1.380, 1.388, 1.394, 1.400). The
  pointwise corner stretch of the designable part is flat for the bar (1.411 to 1.417).
- Cost per mesh (sensitivities plus rollout, linbox03 under load): about 80 to 95 s at 5 and
  3.5 mm, 190 s at 2.5 mm, 870 to 1030 s at 1.8 mm.

Still to come from linbox03: the remaining 3.5 mm cells and three designs at 2.5 mm.

Note (05:27): the user asked for the job on this machine (linbox01, the 1.8 mm repair of the
continued design) to be paused; it is suspended (SIGSTOP), not killed. Nothing that needs
this machine's GPU is started until the user says so.

### Step 3, spatial convergence: the 3.5 mm cells completed (2026-12-28, 07:54)

Stage c on linbox03 is complete (140 meshes: seven designs at 5 and 3.5 mm, ten each). The
cells that were missing from the table above:

| Design | Size | log det (sd) | range | compression (lowest mesh) | stretch | averaged stretch |
|---|---|---|---|---|---|---|
| ffd, joint, rigid bond | 3.5 | 31.672 (0.032) | 31.617 to 31.715 | 0.639 (0.630) | 1.492 | 1.462 |
| ffd, joint_fine, rigid bond | 3.5 | 31.526 (0.015) | 31.504 to 31.554 | 0.644 (0.639) | 1.489 | 1.450 |
| ffd, joint_continued, wide range | 3.5 | 31.862 (0.014) | 31.845 to 31.883 | 0.652 (0.646) | 1.421 | 1.400 |

- The rigid-bond designs are still well behaved at 3.5 mm (sd 0.015 to 0.032, no inflated
  log det) although their compression is already below the limit there (0.639, 0.644): the
  collapse needs the 2.5 mm mesh to appear. The compression limit flags them one mesh size
  before their response breaks up, which is the margin a design check needs.
- By this measure the Thrust 5 designs sit as follows at 3.5 mm: steered 0.660, wide range
  0.656, wide-range continuation 0.652; with the drift of about 0.02 to 1.8 mm, all three
  would be outside the limit at 1.8 mm, as the primary candidate is.

Stage d (three designs at 2.5 mm, ten meshes each) has started on linbox03.
