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
| 5 | Gradient of the information objective (mixed adjoint) | **done** (`0a73f70`, diff-vbd `d7710a9`) |
| 6 | Constraints | **done** (`9885eb3`) |
| 7a | Geometry optimization: the limits in the gradient, meshes that can follow | **done** (`63eff59`, diff-vbd `18b1693`) |
| 7b | Geometry optimization: an optimizer that works, the run, the check | **done** (`6efbcc0`) |
| 8 | Joint co-design | **done** (`1724685`) |
| 9 | Demo | **done** (`e7231c6`) |

## Assumptions (the user has not confirmed these numbers)

- Envelope: the specimen stays inside a 30 x 30 x 80 mm box (`SDFConfig.envelope = 30`).
- Mounting interfaces: nothing changes within 10 mm of z = 0 and z = 80
  (`SDFConfig.mount_zone = 10`), then the residual fades in over a further 10 mm
  (`transition = 10`). So only 20 mm < z < 60 mm is fully free.
- Volume between 70% and 110% of the bar's 32000 mm^3. Minimum feature size 4 mm.
- Largest principal stretch along the trajectory at most 1.5, **measured over the designable
  part of the specimen only** (tets whose centroid is more than the 10 mm mounting zone from
  both faces). My redefinition, made in step 7: see open question 2.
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

2. **The stretch limit cannot be applied to every element (decided in step 7; say if you
   want it otherwise).** At the rim of a bonded face the strain of this model is singular.
   The bar itself, under the optimized trajectory, reads a largest stretch of 1.377 / 1.466 /
   1.533 at 5 / 2.5 / 1.6 mm: over the 1.5 limit at 1.6 mm with no design change, and with no
   limit under refinement. Over the designable part (more than 10 mm from both faces) it
   converges: 1.377 / 1.354 / 1.360. The limit is applied there. The mounting zones are the
   same in every design. If the real concern is debonding at the rim, that needs a different
   criterion (a traction or energy-release measure), not a pointwise stretch.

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
- **The gradient.** `information_gradient.log_det_field_gradient(motion, params, specimen,
  spline) -> (ShapeGradient, weights_gradient)`; `log_det_shape_gradient(specimen, spline)`
  for the nodal gradient alone. `ShapeGradient` has `log_det`, `information`, `wrenches`,
  `jacobian`, `rest_gradient (V, 3)`, timings. Cost for 100 steps once compiled: about 5 s
  on the 5 mm mesh (3.1 forward, 1.7 reverse), about 16 s at 2.5 mm, about 17 s at 1.6 mm.
  The first call of a session adds several seconds of compilation.
- **Unconstrained ascent just fattens the specimen.** Three ascent steps raised log det from
  26.31 to 26.63 while the volume grew from 31,381 to 33,444 mm^3: a stiffer bar gives larger
  wrenches against the same noise. So in step 7 the volume cap and the wrench limits will be
  the active constraints, and they must be in the objective from the first iteration, not
  bolted on. Whatever is interesting about the shape will only show with them active.
- **Do not run a GPU job while `tools/newton_mk_gpu_check.sh` is running.** It rebuilds the
  CUDA libraries, and for the seconds that takes every other process fails with
  `NewtonMkLibraryError: no CUDA libraries`.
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

- **Constraints (step 6)** live in `geometry_design/constraints.py`. `check_geometry(field,
  config).violations()` is the hard, mesh-free check (empty list = valid); run it on every
  candidate and on the final design. `geometry_penalty(config, params, probes=...)` is what
  the optimizer adds to its objective; `probes` must come from `feature_probes(field, config)`
  computed **outside** `jax.grad` (it finds the surface numerically) and refreshed every few
  updates. The stretch and wrench/motion limits need a rollout: `trajectory_stretch(specimen,
  spline)` and `optimize.DesignProblem(...).evaluate(control).feasible`.
- **The optimized trajectory already uses the rig fully**: on the bar its largest limit use is
  1.000 and its largest stretch is 1.377 (5 mm mesh; limit 1.5). A changed geometry can push
  either over. Step 7 must check both on every accepted update, not only at the end, and
  finer meshes resolve higher local stretch.
- The connectivity check is a hard check only (voxels at 1 mm, face-connected). Nothing
  differentiable stops the optimizer from pinching the body off; the feature penalty is what
  keeps walls from thinning towards that.

- **Step 7 was split (7a done, 7b next).** What 7b starts from:
  - `src/diff_mat_char/geometry_design/optimize_geometry.py` exists in the working tree,
    **uncommitted and untested**. It runs end to end (`python -m
    diff_mat_char.geometry_design.optimize_geometry --updates N --edge-length 5`): `Options`,
    `assess` (fresh mesh, every hard limit), `optimize_geometry`, `save_result`. Its plumbing
    is sound; **its step rule (Adam on the weights) is not and must be replaced.** Measured on
    the 5 mm mesh: the wrench cost's large early gradients drove the bar from 99.9% to 87%
    volume in 25 updates, momentum carrying it on long after the cost had reached zero, and log
    det fell from 31.90 to 31.12 before turning. Forty updates bought nothing.
  - Plan for the step rule (not yet tried): (1) precondition in shape space, not weight space:
    `d theta = (J^T J + lambda I)^-1 (J^T c - g_penalty)` with `J = d boundary positions / d
    theta` (dense, about 9000 x 2273 at 2.5 mm) and `c` the gradient on the boundary nodes
    (`cotangent[boundary] + extend_transpose(cotangent[interior])`); (2) scale the step to a
    measured boundary travel; (3) accept a step only if the merit rose on the same mesh,
    else halve the travel; re-evaluate the reference after each remesh. Return the last
    accepted feasible shape.
  - `log_det_shape_gradient(..., wrench_cost=, state_cost=)` gives the gradient of `objective
    = log det - costs`. `constraints.wrench_limit_cost(limits, target, weight)` and
    `constraints.stretch_cost(tets, target, weight)` build the two costs; the stretch cost is
    tied to a mesh's `tets`, so rebuild it after a remesh.
  - **The bar's wrench use under the optimized trajectory depends on the mesh**: 0.95 to 0.98
    on five fresh 5 mm fTetWild meshes (log det 31.37 to 31.90), against 1.000 on Thrust 1's
    gmsh mesh. A wrench target below about 0.98 is active from the first update at 5 mm.
  - **Travel rules changed.** `tetmesh.build_specimen` now puts free boundary nodes within
    `EDGE_REACH = 0.25` of a mesh size of a long sharp edge onto it. A mesh must be remade
    before its boundary has travelled that far: per update at most an eighth of a mesh size,
    remesh at a quarter. (Earlier notes say a quarter and a half: superseded.)
  - Print unbuffered (`PYTHONUNBUFFERED=1`) when running in the background, or nothing shows.
  - diff-vbd's whole suite takes 20 minutes and this repo's 20: run them in the background,
    one after the other, never beside `newton_mk_gpu_check.sh`. To exclude the known failure:
    `--deselect external/diff-vbd/tests/test_static.py::SolveStaticTests::test_material_object_and_lame_floats_are_the_same_default_material`
    (path as pytest prints it when run from this repo's root).

- **Every step is done; the loop has stopped.** To run the demonstration: README, section
  "Geometry and trajectory co-design". The open questions above are still open and are the
  user's to answer.
- **Step 8 is done. What step 9 (the demo) builds on:**
  - Saved designs in `assets/designs/`: `beam_d_optimal.json` (Thrust 1: manual and
    optimized trajectories), `bar_trajectory_d_optimal.json` (the bar's best trajectory at
    2.5 mm), `geometry_d_optimal.npz/.json` (step 7 shape; pair it with Thrust 1's optimized
    trajectory), `joint_d_optimal.npz/.json` (`codesign.load_design`: shape and trajectory).
    The comparison tables are inside `joint_d_optimal.json` (`comparison`) and
    `geometry_d_optimal.json`.
  - The step list names four rows for the demo (bar + manual, bar + optimized, optimized
    geometry + that trajectory, joint). **Add a fifth: the bar under its own best trajectory**
    (`bar_trajectory_d_optimal.json`). Without it the joint design's 1.9 over "bar +
    Thrust 1's optimized trajectory" looks like a geometry effect; 1.65 of it is the
    trajectory having been tuned on the 5 mm mesh.
  - `codesign.compare_designs(designs, options, edge_length=, repeats=)` does the fresh-mesh
    evaluation of any `{name: Design}`. `optimize_geometry.assess` gives one mesh's figures
    (log det, information, usage, stretch, violations). For Monte Carlo recovery use Thrust
    1's `estimate` on `tetmesh.build_specimen(...).specimen`: one mesh per design, the same
    mesh for prediction and recovery.
  - Cost at 2.5 mm: an assessment 30 to 60 s; at 1.6 mm about 3 minutes. Thrust 1's demo
    did 200 Monte Carlo samples on the 5 mm mesh; at 2.5 mm check the cost per sample first.
  - Blender renders: `experiment_design/animate.py` exports via diff-vbd and renders with
    the renderer under `~/nedo-runs/viz` (read-only). It takes a `Specimen`, so the shapes
    go through `tetmesh.build_specimen`.
- **Step 7 is done. What step 8 builds on:**
  - The geometry-only design: `assets/designs/geometry_d_optimal.npz` (`sdf.load`), its run
    history and its comparison with the bar in `geometry_d_optimal.json`.
  - `geometry_design.optimize_geometry`: `Options` (targets, weights, travel rules),
    `optimize_geometry(config, params, control, options, checkpoint=)` -> `Result(params,
    best, history)`, `assess(config, params, control, options, edge_length=)` -> `Assessment`
    (fresh mesh, log det, usage, stretch, violations), `compare_with_bar(..., edge_length=,
    repeats=)`. CLI: `python -m diff_mat_char.geometry_design.optimize_geometry [--start
    saved.npz] [--trajectory NAME] [--updates N --evaluations M] [--out PATH]`, and
    `--compare`. `--trajectory` only names entries of Thrust 1's design file: step 8 needs to
    pass arbitrary control points (call `optimize_geometry` directly).
  - Cost: about 20 s per evaluation at 2.5 mm (rollout, gradient, checks), 25 s when it
    includes a remesh; an accepted step needs 1.5 evaluations on average. The run that made
    the design took 180 evaluations, one hour. It had stopped improving by evaluation 70 to
    130: for step 8's alternation, 40 to 60 evaluations per geometry phase is enough.
  - **Mesh noise, measured:** standard deviation of log det over fresh fTetWild meshes of one
    shape is 0.05 to 0.08 at 2.5 mm and 0.01 to 0.12 at 1.6 mm. Compare designs by their means
    over several fresh meshes (5 at 2.5 mm, 3 at 1.6 mm), never by single meshes.
  - **Trajectory optimization on a new shape (step 8):** `optimize.DesignProblem(specimen,
    duration=2.0)` takes any `Specimen`; use `tetmesh.build_specimen(...).specimen` at 2.5 mm.
    Thrust 1 optimized on the 5 mm gmsh mesh, where the bar is stiffer (locking): that
    trajectory uses 100% of the wrench limit there but only 89% on a 2.5 mm mesh and 88% at
    1.6 mm. So "the trajectory-only design" for step 8's comparison should be re-optimized on
    the 2.5 mm bar, or the joint design will win partly by just using the slack. COBYQA does
    not see the stretch limit; check it after, and add it as a constraint if it binds.
  - The geometry optimizer ended against the volume cap (108% of 110%), the stretch target
    (1.44 of 1.5; 1.45 to 1.47 on 1.6 mm meshes) and the envelope (0.14 mm clear), with wrench
    use at 0.93. The stretch margin at 1.6 mm is thin: a joint design that stretches more
    will need `stretch_target` lowered.
- **Step 7 was split (7a done, 7b next).** What 7b starts from:
  - `src/diff_mat_char/geometry_design/optimize_geometry.py` exists in the working tree,
    **uncommitted and untested**. It runs end to end (`python -m
    diff_mat_char.geometry_design.optimize_geometry --updates N --edge-length 5`): `Options`,
    `assess` (fresh mesh, every hard limit), `optimize_geometry`, `save_result`. Its plumbing
    is sound; **its step rule (Adam on the weights) is not and must be replaced.** Measured on
    the 5 mm mesh: the wrench cost's large early gradients drove the bar from 99.9% to 87%
    volume in 25 updates, momentum carrying it on long after the cost had reached zero, and log
    det fell from 31.90 to 31.12 before turning. Forty updates bought nothing.
  - Plan for the step rule (not yet tried): (1) precondition in shape space, not weight space:
    `d theta = (J^T J + lambda I)^-1 (J^T c - g_penalty)` with `J = d boundary positions / d
    theta` (dense, about 9000 x 2273 at 2.5 mm) and `c` the gradient on the boundary nodes
    (`cotangent[boundary] + extend_transpose(cotangent[interior])`); (2) scale the step to a
    measured boundary travel; (3) accept a step only if the merit rose on the same mesh,
    else halve the travel; re-evaluate the reference after each remesh. Return the last
    accepted feasible shape.
  - `log_det_shape_gradient(..., wrench_cost=, state_cost=)` gives the gradient of `objective
    = log det - costs`. `constraints.wrench_limit_cost(limits, target, weight)` and
    `constraints.stretch_cost(tets, target, weight)` build the two costs; the stretch cost is
    tied to a mesh's `tets`, so rebuild it after a remesh.
  - **The bar's wrench use under the optimized trajectory depends on the mesh**: 0.95 to 0.98
    on five fresh 5 mm fTetWild meshes (log det 31.37 to 31.90), against 1.000 on Thrust 1's
    gmsh mesh. A wrench target below about 0.98 is active from the first update at 5 mm.
  - **Travel rules changed.** `tetmesh.build_specimen` now puts free boundary nodes within
    `EDGE_REACH = 0.25` of a mesh size of a long sharp edge onto it. A mesh must be remade
    before its boundary has travelled that far: per update at most an eighth of a mesh size,
    remesh at a quarter. (Earlier notes say a quarter and a half: superseded.)
  - Print unbuffered (`PYTHONUNBUFFERED=1`) when running in the background, or nothing shows.
  - diff-vbd's whole suite takes 20 minutes and this repo's 20: run them in the background,
    one after the other, never beside `newton_mk_gpu_check.sh`. To exclude the known failure:
    `--deselect external/diff-vbd/tests/test_static.py::SolveStaticTests::test_material_object_and_lame_floats_are_the_same_default_material`
    (path as pytest prints it when run from this repo's root).

- **Step 7b in progress (working tree, uncommitted).** State when this note was written:
  - `optimize_geometry.py` rewritten: steepest ascent of the merit in the metric of boundary
    motion, step sized by measured travel, kept only if the merit rose on the same mesh;
    checkpoints at every accepted feasible shape; `--start` resumes; `compare_with_bar` puts
    the shape and the bar on several fresh meshes. `MeshMotion.boundary_jacobian` and
    `.boundary_cotangent` added. It works: on 5 mm, steps are accepted and the shape slides
    along the wrench target instead of overshooting.
  - **Stretch limit redefined (assumption, tell the user):** largest principal stretch over
    the *designable* part only (tet centroid more than the 10 mm mounting zone from both
    faces; `constraints.designable_tets`). Over all tets the bar itself reads 1.377 / 1.466 /
    1.533 at 5 / 2.5 / 1.6 mm (gmsh meshes, optimized trajectory): a singularity at the rim
    of the bonded faces, over the limit at 1.6 mm with no design change at all. Over the
    designable part: 1.377 / 1.354 / 1.360.
  - A long run is going in the background: `--updates 200 --evaluations 400 --edge-length
    2.5`, log `/tmp/claude-1010/s/547435053164/scratchpad/work/geo25.log`, checkpoints
    `.../work/geo25.npz` and `.json`. About 20 s per evaluation. First numbers: bar 29.71 at
    use 0.89; a step of 0.3 mm of travel gains about 0.02; a remesh of the same shape moved
    log det by +0.06 and +0.26. So single steps are far below mesh noise and the check will
    need the shape and the bar each averaged over several fresh meshes.
  - Still to do for 7b: let the run finish; `compare_with_bar` at 2.5 mm and 1.6 mm (several
    meshes each); tests for the optimizer (a short run raises the merit; refused steps leave
    the point unchanged; checkpoint/resume); full suites; commit; record.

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

## Step 5: gradient of the information objective (done)

- diff-vbd `d7710a9`: `StepLinearization.pull(directions, position_bar=, velocity_bar=,
  direction_bars=)` with `TangentDirection`, `TangentCotangent`, `StepPullback`. Per step: for
  each tangent, a Hessian-vector product, one adjoint solve, and one reverse pass through the
  forward tangent of the potential's gradient (third derivatives of the energy, by JAX); then
  one adjoint solve for the state and one reverse pass through the gradient. Prescribed
  components are constants.
- This repo: `geometry_design/information_gradient.py`; `observations.to_sensor_frame_transpose`.
  Forward: one rollout with both material tangents, every step's state, result and tangents
  kept. Seed: `2 Sigma^-1 S_k I^-1` pulled back to the reactions on the driven face. Reverse:
  re-linearize each step and `pull`. The rollout starts at rest, so the cotangent left on the
  first step's starting position is added to the rest-position gradient.
- Check, per step, in diff-vbd: a moving clamped beam under gravity, two tangents with random
  previous-state inputs, a random linear functional of the step's state and the tangents'
  position, velocity and clamp reaction. Against central differences of the whole computation:
  previous position 9e-11, previous velocity 5.5e-9, rest positions 7.5e-10, tangents' inputs
  7e-12 to 8e-9. With no tangents: equal to `gradient.py`'s adjoint to 3e-16.
- Check (a), gradient against finite differences of log det along five random field
  directions, at a field 0.25 mm off the bar, 5 mm mesh, gravity on. Each direction scaled to
  1 mm of nodal motion per unit; finite-difference steps 1e-2, 3e-3, 1e-3:

  | Direction | Adjoint | Finite differences | Error at 1e-3 |
  |---|---|---|---|
  | 10 steps, seed 7 | -0.132651 | -0.132406, -0.132629, -0.132649 | 1.9e-5 |
  | 10 steps, seed 8 | +0.595051 | +0.595050, +0.595051, +0.595051 | 9e-9 |
  | 10 steps, seed 9 | -0.351425 | -0.351488, -0.351431, -0.351426 | 1.8e-6 |
  | 10 steps, seed 10 | -0.454664 | -0.454665, -0.454664, -0.454664 | 1e-7 |
  | 10 steps, seed 11 | -0.325775 | -0.325732, -0.325771, -0.325775 | 1.2e-6 |
  | 100 steps, seed 7 | -0.100879 | -0.100641, -0.100857, -0.100876 | 2.3e-5 |
  | 100 steps, seed 8 | +0.567272 | +0.567270, +0.567272, +0.567272 | 2e-8 |
  | 100 steps, seed 9 | -0.342685 | -0.342743, -0.342690, -0.342686 | 1.7e-6 |
  | 100 steps, seed 10 | -0.426196 | -0.426197, -0.426196, -0.426196 | 4e-8 |
  | 100 steps, seed 11 | -0.305749 | -0.305715, -0.305746, -0.305749 | 1.1e-6 |

  The finite differences converge onto the adjoint value as their step shrinks.
- Check (b), two mesh resolutions, 100 steps, the same five directions: 2.5 mm gives -0.0883,
  +0.5231, -0.3231, -0.3896, -0.2857 against the 5 mm values above. Same sign every time;
  ratios 0.88 to 0.94. (On the 2.5 mm mesh the gradient also matches its own finite
  differences to 2.4e-5.)
- Check, plain gradient ascent, three updates of at most 0.4 mm of boundary motion: log det
  26.310, 26.420, 26.529, 26.634. Monotone.
- Check, suites: `tools/newton_mk_gpu_check.sh` 64 passed; diff-vbd full suite 408 passed, 1
  xfailed, 1 failed (the known `test_static` test); this repo's fast tests 83 passed.
- Tests here: `tests/test_geometry_design_information_gradient.py` (5 pass, 3 min; four need
  the GPU).

## Step 6: constraints (done)

- `src/diff_mat_char/geometry_design/constraints.py`, commit `9885eb3`. Every geometric check
  takes a *field* (points to values, negative inside), so the tests can use analytic shapes.

  | Rule | Hard check | Differentiable penalty |
  |---|---|---|
  | Mounting interfaces unchanged | `mounts_unchanged` (0 by construction for the neural field) | not needed (the mask) |
  | Inside the 30 x 30 mm envelope | `envelope_margin` (field on and just past the lateral faces) | `envelope_penalty` (0.5 mm clearance) |
  | Volume 70% to 110% of the bar's | `volume_fraction` | `volume_penalty` |
  | Minimum feature 4 mm | `minimum_feature` (walk inwards from the surface along the normal) | `feature_penalty` at `feature_probes` |
  | One body joining the faces | `connected_bodies` (1 mm voxels) | none |
  | Largest principal stretch 1.5 | `max_principal_stretch`, `trajectory_stretch` | none (needs a rollout) |
  | Wrench and motion limits | `optimize.Evaluation.feasible` (Thrust 1) | none (needs a rollout) |
  | Close to a distance field | `eikonal_error` (limit 0.1, my choice) | `sdf.eikonal_loss` |

- Check, the bar satisfies everything: no violations; mount change 0; envelope margin 5.00 mm;
  volume 99.9%; thinnest feature at least 8 mm (the probe's reach); 1 body joining both
  faces; Eikonal error 0.005. On the three committed trajectories (5 mm mesh) the bar is
  inside the rig limits and under the stretch limit: axial pull 1.043 (limit use 0.834), pull
  with twist 1.083 (0.823), optimized 1.377 (1.000).
- Check, every violation is detected, each on a shape built for it:

  | Shape | Measured | Flagged as |
  |---|---|---|
  | Bar 32 mm wide | envelope margin -1.00 mm | envelope (also volume, mounts) |
  | Bar 24 x 20 mm | volume 119.8% | volume |
  | Bar 13 x 20 mm | volume 64.9% | volume |
  | 3 mm slab across the middle 12 mm | thinnest feature 3.00 mm | feature (only) |
  | Bar with a 4 mm gap at mid-length | 2 bodies, faces not joined | pieces (only) |
  | Bar plus a loose 5 mm ball | 2 bodies | pieces |
  | 3 x the bar's field | Eikonal error 3.73 | distance field |
  | 1 mm shaved off one side, full length | mount change 1.0 mm | mounting |
  | Synthetic 1.6 x stretch of two tets | 1.6 (1.0 under pure rotation) | stretch |
  | 60 mm pull on the 5 mm beam | axial force over its limit, stretch over 1.5 | wrench and stretch |

  Thresholds resolve what matters: a box 0.2 mm over the envelope is caught and one 0.2 mm
  inside is not; walls of 3 and 5 mm measure 3 and 5 mm to within 0.25 mm.
- Penalties: all zero on the bar; positive on the violating shapes; for neural fields made
  too fat, too thin, too wide and thin-necked, one step down the gradient lowers the penalty
  and moves the volume the right way.
- One bug found by the tests and fixed before commit: the feature penalty located its surface
  samples inside the differentiated function, which cannot be traced. Sampling is now a
  separate, explicit step (`feature_probes`).
- Tests: `tests/test_geometry_design_constraints.py` (17 pass, 2 min; two need the GPU).
  Whole suite for both thrusts: 102 passed (17.5 min).

## Step 7a: the limits in the gradient, and meshes that can follow the field (done)

Step 7 as written needs the wrench and stretch limits to steer the optimizer: the bar under
the optimized trajectory already sits on the wrench limit, and log det rises fastest by
making the specimen stiffer. Three things had to exist first. Commits `63eff59`, diff-vbd
`18b1693`.

- **diff-vbd: `pull(..., reaction_bar=)`**, a cotangent of the step's own constraint
  reaction. The pull test now includes a random functional of the reaction: against finite
  differences 5e-10 to 2e-9 (previous state, rest positions), tangent inputs 7e-12 to 8e-9,
  plain adjoint against `gradient.py` 3e-16. `newton_mk_gpu_check.sh` 64 passed; full suite
  436 passed, 1 xfailed, 1 failed (the known `test_static` bit-identity test).
- **`log_det_shape_gradient(..., wrench_cost=, state_cost=)`** differentiates `log det -
  costs` in one reverse pass. Check against finite differences along field directions, 100
  steps, 5 mm, each cost made active by setting its target at half the use the trajectory
  makes of it:

  | Cost | Value | Adjoint | Finite difference |
  |---|---|---|---|
  | wrench, seed 7 | 278.3 | +28.527315 | +28.526623 |
  | wrench, seed 8 | 278.3 | -142.091109 | -142.091134 |
  | stretch, seed 7 | 285.5 | -4.662305 | -4.662395 |
  | stretch, seed 8 | 285.5 | -4.272069 | -4.272092 |

- **Nodes next to a sharp edge (a bug in step 3's map that only an optimizer run showed).**
  fTetWild leaves free boundary nodes 0.001 to 0.02 mm from a long edge. Such a node slides
  along its own face's normal; once the neighbouring face has moved in past it, that line
  no longer meets the surface and the root-finder returns a point on the far side of the
  bar. Without a fix 10 of 24 inward moves were refused over 6 meshes, and the optimizer
  could not take a step. Fix: `tetmesh.snap_to_edges` puts such nodes on the edge at build
  time (where the existing crease rule keeps them in the bisecting plane); a snap that would
  shrink a tet under a fifth of its volume is not made. After it: no stranded node on 3 + 3
  meshes (bar and a bar shrunk by 1 mm), and 4 meshes follow every face inwards by 1 mm.
- **Minimum-feature measure (a bug in step 6's check, same cause).** A ray started next to an
  edge runs along the neighbouring face and can leave through it sideways when that face is
  not exactly flat; that was read as a 0.25 mm wall on a bar rippled by 0.3 mm. Now only
  exits through an opposing wall count (field gradient within 60 degrees of the ray). The
  3 mm waist and the 3 and 5 mm walls still measure as before.
- Tests: this repo 106 passed in the full run, plus 3 new mesh-motion tests run on their own
  (109 in all); `test_geometry_design_constraints.py` now 20, `_information_gradient.py` 6,
  `_mesh_motion.py` 23.

## Step 7b: the optimizer, the run, the check (done)

Commit `6efbcc0`. `src/diff_mat_char/geometry_design/optimize_geometry.py`, tests in
`tests/test_geometry_design_optimize.py`.

- **Step rule.** Merit = log det - wrench cost - stretch cost - field penalties (volume band,
  envelope, feature size, Eikonal), each cost aimed inside its limit (wrench 0.97, stretch
  1.45, volume 72% to 108%, feature 5 mm). A step is the merit's steepest ascent measured in
  boundary motion, `d theta = (J^T J + lambda I)^-1 d merit / d theta` with `J = d boundary
  nodes / d theta`; its length is set by measured boundary travel (at most an eighth of a mesh
  size); it is kept only if the merit rose on the same mesh, else the travel is halved. The
  mesh is remade before its boundary has travelled a quarter of a mesh size. Only shapes that
  pass every hard check are returned.
- **What did not work first** (kept for the record): Adam on the weights. In 40 updates at
  5 mm it took the bar to 87% volume and log det from 31.90 down to 31.12.
- **The run.** 2.5 mm, Thrust 1's optimized trajectory, from the bar. 180 evaluations, 118
  accepted, 19 meshes, one hour; stopped by hand on a plateau (the last 100 evaluations added
  under 0.2). On the optimizer's own meshes: 29.71 -> 31.16.
- **The shape** (`geometry_d_optimal.npz`): the bar thickened towards the driven (sensor) end
  and unevenly around the section. Cross-section area against the bar's: +5% at z = 15 to 35
  mm, +10% at 40, +18% at 50, +34% at 60 to 65 mm; a ridge along one long edge from mid-length
  to the driven end that reaches the envelope. Volume 108.0%, thinnest feature over 8 mm, one
  body, Eikonal error 0.007. It is a few millimetres of change, not a new topology.
- **Check: fresh meshes, same trajectory, against the bar.**

  | Mesh | Bar, log det | Shape, log det | Gain (means) | Mesh noise (sd) | Worst shape - best bar |
  |---|---|---|---|---|---|
  | 2.5 mm, 5 each | 29.72 to 29.86 | 30.90 to 31.07 | **+1.17** | 0.07 | +1.05 |
  | 1.6 mm, 3 each | 29.09 to 29.32 | 30.43 to 30.46 | **+1.27** | 0.12 | +1.11 |

  The gain is 10 to 16 times the mesh noise and survives the refinement (it is slightly
  larger at 1.6 mm). Predicted standard errors, bar -> shape: mu 9.7e-5 -> 7.0e-5 MPa (-28%),
  lam 0.0149 -> 0.0090 MPa (-40%) at 2.5 mm; lam 0.0201 -> 0.0115 MPa (-43%) at 1.6 mm.
- **Check: all constraints hold** on all 8 fresh meshes of the shape: wrench use 0.93 (2.5 mm)
  and 0.91 (1.6 mm); stretch over the designable part 1.43 to 1.44 and 1.45 to 1.47 (limit
  1.5); volume 108.0% (70 to 110); envelope margin +0.14 mm; no thin feature; one body
  joining the faces; mounts unchanged.
- **Caveats.** (1) Part of the gain is the wrench slack the bar leaves on these meshes (use
  0.89 -> 0.93: worth about 0.17 of the 1.17 if wrenches simply scaled); the rest is shape.
  (2) The stretch limit is the redefined one (open question 2). (3) All of it rests on the
  placeholder noise model and on linear tets at nu = 0.45 (open question 1); the gain not
  shrinking from 2.5 to 1.6 mm is the evidence that it is not a locking artefact.
- **Also fixed here.** `snap_to_edges` now gives up refused moves one at a time and reports
  `(moved, refused)`; its test checks that exact contract. (The first version of that test
  asked for something the mesher does not guarantee, at least one such node in four meshes of
  the plain bar, and failed one run in three.)
- Tests: 117 passed (22 min). `test_geometry_design_optimize.py` 5, `_mesh_motion.py` 25,
  `_constraints.py` 21.

## Step 8: joint co-design (done)

Commit `1724685`. `src/diff_mat_char/geometry_design/codesign.py`, tests in
`tests/test_geometry_design_codesign.py`.

- **Trajectory phase on a shape.** `ShapeDesignProblem` is Thrust 1's trajectory problem on
  a specimen built from a field, with a ninth constraint, the stretch over the designable
  part, and with the wrench and stretch constraints measured against targets inside the
  limits (0.97 of each wrench limit; stretch 1.42 for the joint run), so that a trajectory
  found on one mesh stays inside the limits on the next. COBYQA as in Thrust 1.
- **Alternation.** `codesign` runs trajectory, geometry, trajectory, ... on fresh meshes,
  each phase starting from the last design inside every target. `--resume` continues a saved
  design.
- **The trajectory-only design had to be redone.** Thrust 1's optimized trajectory was found
  on the 5 mm gmsh mesh, where the bar is stiffer. On a 2.5 mm mesh it uses 89% of the
  wrench limit. Re-optimized on the 2.5 mm bar (228 simulations): 29.71 -> 31.37 on its mesh,
  stopped by the stretch target and the acceleration limit. That is the fair "trajectory
  only" design, and it is better than the step 7 shape under Thrust 1's trajectory.
- **The joint run** (2.5 mm, from the step 7 shape and Thrust 1's trajectory; log det on each
  phase's own mesh): trajectory 30.95 -> 31.33; geometry 31.32 -> 31.43; trajectory 31.42 ->
  31.70; geometry 31.81 -> 31.81 (no uphill step left); trajectory -> 31.83. About 2.5 hours.
  It crashed once, on a mesh with a sliver that inverted when its boundary was put on the
  level set; `build_specimen` now asks the mesher again (up to 3 times), and the run was
  resumed from its checkpoint.
- **Check: fresh meshes, every hard limit** (`codesign --compare`; mean +- sd of log det;
  5 meshes each at 2.5 mm, 3 each at 1.6 mm):

  | Design | 2.5 mm | 1.6 mm | se(mu), se(lam) at 1.6 mm, MPa | Inside every limit |
  |---|---|---|---|---|
  | Bar, Thrust 1's optimized trajectory | 29.75 +- 0.03 | 29.13 +- 0.03 | 1.08e-4, 0.0206 | yes |
  | Bar, its best trajectory (trajectory only) | 31.40 +- 0.05 | 30.96 +- 0.01 | 6.4e-5, 0.0105 | yes |
  | Step 7 shape, Thrust 1's trajectory (geometry only) | 30.92 +- 0.09 | 30.50 +- 0.05 | 7.1e-5, 0.0112 | yes |
  | **Joint design** | **31.69 +- 0.09** | **31.19 +- 0.05** | 5.7e-5, 0.0089 | yes |

  The joint design beats the trajectory-only design by **+0.29** at 2.5 mm (its worst mesh,
  31.61, is above the other's best, 31.47) and **+0.23** at 1.6 mm (31.15 against 30.97), and
  the geometry-only design by +0.78 and +0.69. Against the trajectory-only design that is 15%
  less predicted error on lam and 10% less on mu at 1.6 mm. Limits on the joint design's
  meshes: wrench use 0.97 and 0.95; stretch 1.41 to 1.43 and 1.44 to 1.46 (limit 1.5);
  volume 108.0%.
- **What this says, plainly.** Most of the improvement over Thrust 1's design comes from the
  trajectory (+1.65 at 2.5 mm), not the shape. With the trajectory already re-optimized, the
  shape adds +0.29: real (three to five times the mesh noise, at both resolutions) but small.
  The shape the optimizer can reach is a few millimetres of thickening within a 110% volume
  cap, a 30 mm envelope and fixed mounting zones, and at the end both the stretch target and
  the volume cap were binding. Whether a more different shape would do better is not
  something this run can answer: the geometry optimizer is local and started from the bar.
- Tests: `test_geometry_design_codesign.py` 5 (8 min; one whole short round of co-design at
  5 mm), `_pipeline.py` 13 with the mesh-retry test. Whole suite: 123 passed (32 min).


## Step 9: the demonstration (done)

Commit `e7231c6`. `src/diff_mat_char/geometry_design/demo.py` and `animate.py`,
`tests/test_geometry_design_demo.py`, `docs/figures/geometry_design_demo.{png,json}`,
`docs/animations/{bar_best_trajectory,optimized_shape,joint_design}.mp4`, README section
"Geometry and trajectory co-design".

- **Five designs, not four.** The step list's four plus the bar under its own best
  trajectory, because that is the fair trajectory-only design (step 8).
- **The committed run** (`--samples 200 --out docs/figures`, 70 minutes, one fresh 2.5 mm
  mesh per design):

  | Design | log det | se(mu) %, predicted / MC | se(lam) %, predicted / MC | variance / bound, mu, lam | joint (2) | wrench use | stretch |
  |---|---|---|---|---|---|---|---|
  | Bar, manual trajectory | 25.17 | 0.0616 / 0.0669 | 1.507 / 1.634 | 1.18, 1.18 | 2.44 | 0.80 | 1.07 |
  | Bar, Thrust 1 trajectory | 29.74 | 0.0214 / 0.0212 | 0.379 / 0.374 | 0.98, 0.98 | 2.06 | 0.89 | 1.36 |
  | Bar, its best trajectory | 31.35 | 0.0139 / 0.0140 | 0.214 / 0.212 | 1.01, 0.98 | 2.02 | 0.95 | 1.45 |
  | Optimized shape, Thrust 1 trajectory | 31.16 | 0.0149 / 0.0147 | 0.200 / 0.209 | 0.98, 1.09 | 2.11 | 0.93 | 1.44 |
  | Joint design | 31.75 | 0.0122 / 0.0120 | 0.168 / 0.165 | 0.97, 0.96 | 1.87 | 0.97 | 1.37 |

  With 200 fits, a variance ratio within 0.30 of 1 and a joint statistic within 0.42 of 2
  are sampling error. The script's own verdicts: (a) PASS, 31.16 against 29.74; (b) PASS,
  31.75 against 31.35 and 31.16, every design inside every limit; (c) PASS, variance within
  0.09 of the bound and joint statistic within 0.13 of 2 for the three optimized designs.
  The optimized shape's mesh in this run was a favourable draw (31.16; its five-mesh average
  is 30.92 +- 0.09), which is why the script also prints the multi-mesh record.
- **The manual trajectory** is outside the bands a little (variance 1.18, joint 2.44, 3.2
  sampling errors): the same nonlinearity Thrust 1's demo flagged for weak trajectories. It
  is not one of the designs claim (c) is about.
- **Figure.** Log det, predicted against Monte Carlo errors for each parameter, the fits of
  the three optimized designs with their predicted 95% regions, and the cross-section area
  of the two shapes along the axis (up to +39% and +41% just before the sensor-end mounting
  zone). Palette checked with the dataviz validator (five categorical slots, no failures).
- **Renders.** `geometry_design.animate` meshes each of the three optimized designs at
  1.6 mm, simulates, exports and renders through `experiment_design.animate`'s pipeline
  (3 s a frame, 5 minutes a video).
- **Check: a clean checkout, following the README.** `git clone --branch thrust2-geometry`,
  `git submodule update --init` (pin `18b1693`, fetched), `uv sync --extra cuda`, the
  newton_mk build, then `uv run python -m diff_mat_char.geometry_design.demo --samples 10`:
  ran to the end in 6 minutes, wrote its figure and JSON, every verdict PASS (log det 25.12,
  29.70, 31.35, 30.96, 31.77). `tests/test_geometry_design_demo.py` and `_sdf.py` there: 17
  passed. fTetWild came from `~/.local/bin/fTetWild` as the README says.
- Tests: whole suite 131 passed (36 min); `test_geometry_design_demo.py` 8.

## Summary of Thrust 2

On fresh meshes, mean log det at 2.5 mm / 1.6 mm: bar under Thrust 1's trajectory 29.75 /
29.13; bar under its best trajectory 31.40 / 30.96; optimized shape under Thrust 1's
trajectory 30.92 / 30.50; joint design 31.69 / 31.19. All inside every limit. So:

- (a) a designed shape beats the bar under a fixed trajectory by 1.2 to 1.4;
- (b) the joint design beats trajectory-only by 0.2 to 0.3 and geometry-only by 0.7 to 0.8;
- (c) Monte Carlo recovery matches the predicted errors to within sampling error.

What should temper it: most of the gain over Thrust 1 is the trajectory re-optimized on a
finer mesh; the shape's own contribution is small; the shape is a local optimum near the bar
under tight assumed limits; the stretch limit was redefined (open question 2); log det still
falls with mesh refinement (open question 1); noise model and limits are placeholders.
