# Thrust 2 progress: geometry and trajectory co-design

The working record for the `/loop` that builds Thrust 2. Read this first every iteration.
Maths: `thrust2.md` (repo root, untracked; a proposal, verify as you implement). Thrust 1's
record, whose "must know" notes still apply: `docs/thrust1-progress.md`. This repo: branch
`thrust2-geometry`. Solver: `external/diff-vbd`, branch `experiment-design`.

## Status

| # | Step | State |
|---|------|-------|
| 1 | Neural geometry (residual SDF) | **done** (`5d4da8e`) |
| 2 | Geometry to simulation (dual contouring, fTetWild, Specimen) | **done** (`d8ca9c6`) |
| 3 | Mesh motion (boundary on the level set, harmonic extension) | **done** (`f885bd2`) |
| 4 | Reference-geometry derivative of the wrench, in diff-vbd | **done** (`bd6b334`, diff-vbd `8d70ea9`) |
| 5 | Gradient of the information objective (mixed adjoint) | next |
| 6 | Constraints | |
| 7 | Geometry optimization under a fixed trajectory | |
| 8 | Joint co-design | |
| 9 | Demo | |

## Assumptions (the user has not confirmed these numbers)

- Envelope: the specimen stays inside a 30 x 30 x 80 mm box (`SDFConfig.envelope = 30`).
- Mounting interfaces: nothing changes within 10 mm of z = 0 and z = 80
  (`SDFConfig.mount_zone = 10`), then the residual fades in over a further 10 mm
  (`transition = 10`). So only 20 mm < z < 60 mm is fully free.
- Volume between 70% and 110% of the bar's 32000 mm^3. Minimum feature size 4 mm.
- Largest principal stretch along the trajectory at most 1.5.
- Everything assumed in Thrust 1 (sensor noise placeholder, contact-mode motion limits,
  gravity along -z, fixture plate not modelled).

## Open questions for the user

1. **Log det is strongly mesh-dependent, and most of the dependence is in lam (found in step
   2; numbers below).** On linear tets at nu = 0.45, coarser meshes lock, and locking makes
   the response artificially sensitive to lam. So a coarse mesh reports more information
   about lam than a fine one, and the figure has not converged at the finest mesh tried.
   Thrust 1's headline numbers were computed at 5 mm and overstate how well lam can be
   identified (optimized trajectory: 0.105% predicted at 5 mm, 0.31% to 0.49% at 1.6 mm).
   The ranking of the three trajectories is the same on every mesh.
   For Thrust 2 this is a threat to validity: a geometry optimizer working on a coarse mesh
   is rewarded for shapes that lock. Not blocking steps 3 to 6 (infrastructure). Before step
   7 a choice is needed: optimize on a fine mesh and pay for it, verify every gain on a finer
   mesh (already required), or move to an element that does not lock. Until told otherwise
   the loop will optimize at 2.5 mm and verify at 1.6 mm and finer.

## What the next iteration must know

- Frame: bar axis z, fixed face z = 0, driven face z = 80, cross-section centred on the axis
  (x, y in [-10, 10]). Same as `experiment_design.specimen`.
- `geometry_design.sdf`: `SDFConfig`, `init_params(config, key)` (list of `(W, b)`; 2273
  weights at the default 3 x 32), `phi(config, params, x)`, `phi_gradient`, `box_sdf`,
  `mount_mask`, `residual`, `volume(config, params, spacing=0.5)`, `sample_envelope`,
  `eikonal_loss`, `save` / `load`. Negative inside. The design variable `theta` is `params`.
- **Take normals from `phi_gradient`, on the surface, freely.** `box_sdf` is written in two
  branches precisely so its gradient is the unit normal at phi = 0. The one-line textbook
  form returns half the normal on the faces and NaN inside under JAX. On the bar's edges and
  corners the gradient is still a subgradient (an average of the adjoining normals).
- Tests for this work: `tests/test_geometry_design_*.py`. Step 1's run on CPU in 23 s; step
  2's take 3 minutes and need the GPU and the fTetWild binary (skipped without them).
- `geometry_design.tetmesh.build_specimen(config, params, edge_length=5.0, grid_spacing=2.5,
  dt=..., gravity=...)` returns `GeometrySpecimen(specimen, boundary_vertices,
  boundary_triangles, projection_distance)`; `.points`, `.tets`. `specimen` is an
  `experiment_design.specimen.Specimen`, so everything in Thrust 1 takes it.
  `specimen_from_mesh(config, params, points, tets, tolerance=...)` is the half that does not
  care where the tets came from. Building one takes 4 to 15 s, almost all of it fTetWild.
- `geometry_design.mesh_motion.MeshMotion(config, params, points, tets, boundary_vertices)`:
  `.positions(params)` (raises `MeshMotionError` if a ray misses the level set or a tet
  inverts: remesh), `.jvp(params, tangent) -> (V, 3)`, `.vjp(params, cotangent (V, 3)) ->`
  weights-shaped gradient, `.largest_step(params, direction, max_travel)`, `.travel(points)`,
  `.boundary_velocity`, `.crease`. Step 5's chain is `d objective / d nodes -> motion.vjp`.
  Build 1.6 s; jvp 0.02 to 0.06 s; vjp 2.3 s (JAX compile dominates the first call).
- diff-vbd's `StepLinearization.tangent(...)` now takes `d_rest_positions` (V, 3). It
  includes the mass change. It does NOT imply anything about the previous state or the
  prescribed targets: a rollout that starts from rest must pass `d_previous_position =
  d_rest_positions` on its first step (`shape_sensitivity.wrench_shape_tangent` does).
- `shape_sensitivity.wrench_shape_tangent(specimen, spline, d_rest) -> (W, dW)`: forward
  mode, one direction, 6.4 s for 60 steps on the 5 mm beam. It is the reference for step 5.
  `Specimen.with_rest_positions(points)` reassembles a specimen on moved nodes.
- **Plan for step 5 (not started; a sketch to check, not a decision).** Per step k the
  forward pass computes `x_k` from `g_free(x_k; x_{k-1}, v_{k-1}, X) = 0` and, for each
  material parameter j, `Z_kj` from the tangent equation `[Dg . (Z_kj, e_j, Z_{k-1,j},
  V_{k-1,j})]_free = 0`, and the reaction tangent `rho_kj = Dg . (...)` at all vertices. The
  objective's cotangent on the sensitivities is `2 Sigma^-1 S_k I^-1`, which the linear map
  `to_sensor_frame` pulls back to cotangents on `rho_kj`. A reverse sweep over the steps then
  needs, per step: the VJP of `rho` (a JAX reverse-over-forward of the potential's gradient),
  one adjoint solve with `H_k` per parameter for the `Z` equation, the VJP of that equation
  with respect to `x_k` (a third derivative of the energy, again by JAX), one more adjoint
  solve with `H_k` for the `x` equation, and the VJPs of `g` with respect to `X`, `x_{k-1}`,
  `v_{k-1}`. So three linear solves per step for two parameters, on top of the forward
  pass, and every `x_k`, `Z_kj` kept in memory. `H_k` should be re-linearized in the reverse
  sweep, not stored: a linearization is about 20 MB at 2.5 mm and there are 100 steps. The
  pieces that need the solver's operator belong in diff-vbd.
- **Never size a step from the derivative.** The field is far from linear in its weights: a
  step predicted to move the boundary half a mesh size moved it tens of millimetres along
  some directions. Use `largest_step`, which measures the travel. Policy the tests assume:
  at most a quarter of a mesh size per update, remesh before the total reaches half.
- **Derivatives at exactly the bar are one-sided on its four long edges** (inward and
  outward speeds differ by root two; `jvp` gives the inward one). Do gradient checks at a
  field that is off the bar, or exclude `motion.crease` nodes. Random directions for
  checks should include the last layer: with the last layer at zero, changes to the hidden
  layers have no first-order effect.
- **fTetWild is not reproducible.** Two runs on identical input give different meshes (515
  and 632 vertices for the bar at 5 mm, on one thread; `--max-threads` does not help). Log
  det re-evaluated on a fresh mesh of the same shape moves by 0.2 to 0.5 at 5 mm. Any
  comparison of two shapes on freshly made meshes has that noise in it; comparisons along
  one fixed-connectivity mesh do not.
- **fTetWild envelope.** Keep `tetmesh.EPSILON = 1e-3` (its default). At 2e-4 curved shapes
  got sliver tets (1e-5 mm^3) that inverted when boundary nodes were moved, and meshing took
  55 s instead of 2.
- **Mesh-to-mesh scatter of log det is 1 to 2.4** between Thrust 1's own meshes; see open
  question 1. Do not read anything into log det differences smaller than that across
  different meshes.
- A symmetric bar pulled straight should read only Fz. On an unstructured mesh it also reads
  spurious lateral forces and torques (up to 1.3 N*mm of torque at 5 mm, five times the
  sensor noise), and those carry spurious information: the axial pull's log det is inflated
  by 2 to 4 on coarse meshes.
- Commit rule that was learned the hard way: run tests, read the result, commit separately.

## Step 1: neural geometry (done)

- Field: `phi = box_sdf + mount_mask * residual`. The MLP is softplus on coordinates
  normalized by the envelope half-sizes; its last layer is initialized to zero.
- Check, initialization: `phi` equals `box_sdf` bit for bit at 4000 points, and the last
  layer's gradient is non-zero (the design can move off the bar).
- Check, volume (sampled, smoothed indicator, no mesh):

  | Grid spacing (mm) | Volume (mm^3) | Error |
  |---|---|---|
  | 2.0 | 32192.3 | +0.60% |
  | 1.0 | 31969.7 | -0.09% |
  | 0.5 (default) | 31953.5 | -0.15% |
  | 0.25 | 31968.9 | -0.10% |

  Inside the 0.5% check at 1 mm and finer. It settles about 0.1% low rather than
  converging to zero error: the indicator is blurred over 1.5 grid spacings, which rounds
  the bar's convex edges. On a shape with a random residual it agrees with a 2-million-point
  Monte Carlo count to under 1%.
- Check, unit gradient: norm 1 to 1e-12 at more than 5000 points away from the medial axis
  (inside) and from the planes through the faces (outside); outward unit normals on the
  faces.
- Check, mounting regions: with a random non-zero residual, `phi` and its gradient equal
  the bar's bit for bit for z <= 10 and z >= 70, and differ by more than 0.1 mm mid-span.
- Two bugs found by these checks, both in the first version of `box_sdf`: NaN gradient
  everywhere inside the bar (square root of zero), and half-length normals on the surface
  (kinks of max and min at zero). Fixed by branching on inside/outside.
- Tests: `tests/test_geometry_design_sdf.py` (9 pass, CPU).

## Step 2: geometry to simulation (done)

- `extraction.dual_contour(config, params, spacing=2.5)`: classical dual contouring on a
  half-cell-offset grid. Crossings by bisection on the field, normals from its gradient, one
  vertex per cell from the tangent planes of its crossings (unconstrained directions dropped),
  then put on the level set. `enclosed_volume`, `open_edges` for checks.
- `tetmesh`: `tetrahedralize` (fTetWild, `-a edge_length -e 1e-3`), `boundary_triangles`,
  `specimen_from_mesh`, `build_specimen`. Boundary nodes are projected onto phi = 0 and the
  mounting-face nodes onto z = 0 and z = 80.
- Check, extracted surface of the bar, at grid spacings 5, 2.5 and 1.25 mm: closed (no open
  edges), every vertex on the box to 1e-14 mm (the check asked for 0.1), a vertex at each
  of the eight corners to 1e-14, volume 32000.0000. Sharp edges are kept exactly.
- Check, meshed bar: boundary nodes on phi = 0 to round-off; the base and moving sets are
  exactly the nodes on z = 0 and z = 80 and span the full 20 x 20 face; volume within 2e-5
  of 32000; smallest tet 3.1 mm^3 at 5 mm and 0.28 mm^3 at 2.5 mm.
- Check, pipeline against Thrust 1 on Thrust 1's own gmsh mesh (5 mm): identical node sets
  and positions, log det equal to 1e-5 and wrenches to 1e-6 for all three trajectories. This
  is the test that the pipeline is right; it has no mesh scatter in it.
- Check as written (log det of the bar through the whole pipeline against Thrust 1, within
  the mesh-to-mesh difference). Log det, and predicted standard errors as % of (mu, lam):

  | Mesh | Vertices | Axial pull | Pull with twist | Optimized |
  |---|---|---|---|---|
  | gmsh 5 mm (Thrust 1) | 450 | 21.52 (0.66, 9.0) | 25.98 (0.079, 1.05) | 32.49 (0.015, 0.105) |
  | gmsh 2.5 mm | 2,257 | 20.16 (0.93, 17.6) | 24.22 (0.129, 2.45) | 31.19 (0.017, 0.187) |
  | gmsh 1.6 mm | 7,081 | 19.42 (1.19, 25.4) | 23.73 (0.135, 3.09) | 30.14 (0.020, 0.308) |
  | fTetWild 5 mm | 557 | 23.82 (0.16, 2.8) | 24.62 (0.111, 2.03) | 31.37 (0.018, 0.178) |
  | fTetWild 5 mm, again | 536 | 23.57 | 24.40 | 31.85 |
  | fTetWild 2.5 mm | 3,708 | 21.14 (0.48, 10.8) | 25.13 (0.062, 1.54) | 29.72 (0.022, 0.382) |
  | fTetWild 1.6 mm | 16,681 | 19.83 (0.87, 20.6) | 25.54 (0.048, 1.25) | 29.19 (0.024, 0.493) |

  Thrust 1 recorded no mesh-to-mesh difference for log det, so it is measured here: between
  Thrust 1's own three meshes log det differs by 2.10, 2.25 and 2.35 for the three
  trajectories. fTetWild's bar against gmsh's at the same nominal size differs by at most
  2.30 (axial pull at 5 mm, which is the spurious-torque case), otherwise by 0.4 to 1.8. So
  it is inside the largest mesh-to-mesh difference, 2.35, in all nine cases, and inside the
  same trajectory's own difference in eight of nine. Taken as passing; the honest reading
  is that this check is weak because the band is so wide.
- Loaded wrench components, fTetWild against gmsh at the same nominal size, largest
  relative difference: 16% at 5 mm, 10% at 2.5 mm, 6% at 1.6 mm (optimized trajectory;
  similar for pull with twist). Torsional stiffness is the mesh-sensitive part: peak twist
  torque 118, 92, 83 N*mm on gmsh 5, 2.5, 1.6 mm and 100, 82, 79 on fTetWild.
- Check, perturbed field (a random residual removing 19% of the volume): contours closed
  and on the level set, meshes with smallest tet 0.31 mm^3, mesh volume within 1% of the
  sampled volume, mounting faces intact, and all three trajectories simulate with a positive
  definite information matrix (log det 18.9, 23.3, 28.7).
- Failure met and fixed: with fTetWild's envelope at 2e-4 the perturbed field produced
  sliver tets and projecting the boundary inverted 86 of them. Fixed by using the default
  envelope and putting the contoured vertices on the level set before meshing.
- Tests: `tests/test_geometry_design_pipeline.py` (12 pass, run twice because fTetWild is
  not reproducible).

## Step 3: mesh motion (done)

- `mesh_motion.py`. Boundary node: `x = x0 + s * ray`, `ray` the field's unit normal at the
  node when the mesh was made, `s` the root of `phi(x0 + s ray) = 0` (Newton, then one step
  with the iterate held constant so the derivative is the implicit-function one). Interior:
  harmonic extension with the linear finite-element Laplacian of the mesh as made, one
  sparse factorization.
- Check, boundary on the level set: after changes that move the boundary by 0.05, 0.25 and
  0.5 mesh sizes, phi at the boundary nodes is below 1e-9; nodes in the two mounting
  regions do not move at all (bitwise).
- Check, JVP against finite differences, at a field 0.25 mm off the bar: 2e-5 at step 1e-3,
  2e-7 at 1e-4, 2e-9 at 1e-5, every node included. `vjp` is the transpose of `jvp` to 1e-9
  relative. The Laplacian is symmetric, annihilates constants, and reproduces affine fields.
- Check, no inverted tets: five directions each way, boundary travel driven to half a mesh
  size (measured): the most squeezed tet keeps 23% (5 mm), 27% (2.5 mm) and 36% (1.6 mm) of
  its volume. Weights far from where the mesh was made are refused with `MeshMotionError`.
- Check, thrust2.md's boundary velocity `dX_b = -(grad phi / |grad phi|^2) d phi`: equal to
  the boundary rows of `jvp` to 1e-12 at the weights the mesh was made with; off the bar,
  on smooth nodes, the actual motion differs from it by a remainder that falls 4x when the
  step halves (second order). The formula is confirmed.
- What thrust2.md did not anticipate, found by the finite-difference check: the first
  version disagreed with finite differences by 15% at the bar and by 0.2% off it. Cause:
  the bar's distance field is kinked on the planes bisecting its edges, the residual cannot
  remove that, and a ray that is not in the bisecting plane crosses the kink. Fixed by
  keeping sharp-edge nodes on their edge (`motion.crease`; 92, 188 and 300 nodes on the 5,
  2.5 and 1.6 mm meshes). The remaining one-sidedness at exactly the bar is real geometry
  and is tested as such: the two one-sided speeds differ by root two.
- Tests: `tests/test_geometry_design_mesh_motion.py` (20 pass, CPU, 30 s).

## Step 4: reference-geometry derivative of the wrench (done)

- diff-vbd `8d70ea9`: `tangent.py`'s gradient function takes the rest positions; masses are
  the problem's own plus the change of `build_lumped_masses(rest, tets) * density`.
  `StepLinearization.tangent(d_rest_positions=...)`.
- This repo: `geometry_design/shape_sensitivity.py`, `Specimen.with_rest_positions`.
- Check, in diff-vbd (`BoundaryDrivenTests`): a clamped beam under gravity, second step of a
  motion, random rest direction on every node. Against finite differences: position 2.2e-9,
  velocity 2.2e-9, clamp reaction 2.1e-9. With the mass change left out of the finite
  difference the reaction derivative is off by 1.1%, so the mass term is real and included.
- Check, chained over a rollout: 5 mm beam at a field 0.25 mm off the bar, dt = 2 ms, 60
  steps, gravity on; direction = a change of the field's weights scaled to 1 mm of boundary
  motion per unit, pushed through `MeshMotion.jvp`. Against central differences of whole
  rollouts on the moved meshes, largest error relative to each wrench axis's own largest
  derivative:

  | Step in the weights (mm of boundary motion) | Error |
  |---|---|
  | 3e-2 | 2.4e-2 |
  | 1e-2 | 2.7e-3 |
  | 3e-3 | 2.4e-4 |
  | 1e-3 | 1.3e-4 |

  Falling with the step squared, then the reference's noise floor. A millimetre of boundary
  motion changes the wrench by up to 9% (torques) of its size.
- Check, diff-vbd's own tests: `tools/newton_mk_gpu_check.sh` 63 passed. Full suite on the
  GPU: 408 passed, 1 xfailed, 1 failed; the failure is the known `test_static` bit-identity
  test (see Thrust 1's record). This repo's fast tests: 78 passed.
- Tests here: `tests/test_geometry_design_shape_sensitivity.py` (3 pass; one needs the GPU).
