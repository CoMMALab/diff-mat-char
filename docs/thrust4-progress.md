# Thrust 4 progress: information-optimal specimen design with interchangeable representations

Motivation: `thrust3.md` (untracked, never committed). The geometry representation becomes an
interchangeable part behind one optimizer: neural SDF (existing), a parametric cross-section
backend, a free-form-deformation backend, and density-based topology optimization on a fixed
background mesh. Everything is compared at equal volume, with identical mounting faces, rig
limits and safety limits, as a conforming solid on fresh meshes the optimizer did not see.

The rule: a negative result is a result. A density design counts only as the solid
reconstructed from it; no number computed on a density field is reported as a design's
performance. No control is tuned until an earlier result survives it.

The neural SDF backend is, and is called, **piecewise-differentiable shape optimization with
periodic remeshing**.

## Status

| # | Step | State |
|---|------|-------|
| 0 | Close out Thrust 3's step 4 (validation meshes); cut `thrust4-representations` | **done** (`5039910`, `3711863` on `thrust3-objective`) |
| 1 | Representation-independent optimizer; neural SDF behind the interface | **done** (`5c93a8d`) |
| 2a | Equal-volume mode (volume held at the bar's, for every backend) | **done** (`7f55bab`) |
| 2b | A stretch measure that converges everywhere (averaged over a fixed radius) and a fixture-interface measure | **done** (`a0d6d3b`): shear and traction converge; stretch and peel still drift by 0.4% and 3.6% per refinement |
| 2c | Resolution of the connectivity and feature-size checks, stated and tested | **done** (`f7a602c`) |
| 3 | Parametric backend: spline cross-sections a(z), b(z), cx(z), cy(z), psi(z) | **done** (`8e4dcf0`) |
| 4 | Free-form-deformation backend | **done** (`a88a395`) |
| 5a | Co-design for any backend, steered by the safety limits (peel, shear, nonlocal stretch) in both phases; run script | **done** (`93ffdfb`) |
| 5b | The runs: three backends, shape under the bar's best trajectory and joint, equal volume | **done** (`dae4bae`) |
| 5c | The table at 2.5 and 1.8 mm; which of Thrust 2's claims survive | **done** |
| 5c2 | Repair the joint designs that fail at 1.8 mm on 1.8 mm meshes | **closed**: sections needed none; neural abandoned on the user's instruction |
| 5d | Animations of the final shape designs (user request): bar, spline sections, FFD; not the neural designs | **done** |
| 6 | Density in the solver: per-element factor on energy and mass, with derivatives | **done** (diff-vbd `37c693b`) |
| 7 | The density design problem; what low density does to the solver | **done** |
| 8 | Topology optimization (fixed trajectory, then joint) | **done** (`cf240da`, `c09c67d`): density model 31.34 and 32.26, 98% black-or-white, merit non-decreasing within stages |
| 9 | Reconstruct the solid and judge it | **done** (`cf240da`, `c09c67d`): negative; neither density design survives as a solid |
| 10 | The ablation table | **done** (`c09c67d`) |
| 10b | Animation of the topology solids (user request) | **done** (`runs/thrust4_animations/topology_{shape,joint}.mp4`) |
| 11 | Demo, README and the record | **done** (`c09c67d`, `278d69b`): clean-checkout run, exit 0 |

Outer repo: branch `thrust4-representations`, cut from `thrust3-objective` after step 0.
Submodule `external/diff-vbd`: branch `experiment-design`.

## Out of scope and deferred

- Out of scope (to be listed in the README as not attempted): classical level-set evolution
  with topological derivatives; unfitted or SDF-native mechanics; physical experiments.
- Deferred from Thrust 3's list unless the user says otherwise: sensitivity to noise and
  material assumptions (its step 8), the model-form check (9), the expressivity measurement (10).

## Assumptions for the user to confirm

(Carried from Thrusts 2 and 3; step 2 adds the values of the new limits.)

- Constraint values: minimum feature 4 mm, volume band, envelope, largest principal stretch
  1.5, the rig limits, the noise model. See "Assumptions carried over" in
  `docs/thrust3-progress.md`.
- **New in step 2b, all three to be confirmed:**
  * the averaging radius of the safety measures, **5 mm** (a quarter of the bar's width;
    chosen because the working mesh resolves it, not from material data);
  * nonlocal stretch limit **1.5**, everywhere including the mounting zones (the same number
    as the pointwise limit it supplements);
  * peel and shear traction limits on the bonded faces, **0.65 MPa each** (half the Young's
    modulus; there is no bond-strength data behind this). The bar under its best
    trajectory reaches peel 0.56 to 0.58 MPa and shear 0.53 to 0.54 MPa: 86% to 89% and 83%
    of these limits, so the limits are not far above what the bar already does.
- Thrust 3 continued past the non-convergence of log det at nu = 0.49 because the design
  Poisson ratio is 0.45, where it converged. The user may overrule this.

## What the next iteration must know

- **USER DECISION, 2026-12-22: "Abandon the neural design route."** No more compute or
  development goes into neural SDF designs: no re-run of its joint design, no repair, no
  animation of it, and it is not a candidate in later steps (the topology solid of step 9
  is compared with the bar, spline sections and FFD). What was measured stays in the
  record and in the tables, labelled as such, because a negative result is a result. The
  backend's code and tests stay in the repository unchanged. This overrides the loop
  prompt's "the neural SDF backend keeps its architecture" and step 10's "neural SDF ...
  with its jointly optimized trajectory": the ablation lists the neural rows as measured
  in 5c and marks the joint one as failed. My reading of the instruction; if the user meant
  only "stop the repair", the shape-only design (31.30, valid) is still there to use.


- Read first, once: "What the next iteration must know" and every finished step in
  `docs/thrust3-progress.md`; "Open questions" in `docs/thrust2-progress.md`.
- "The suite" is `uv run pytest tests -q` minus 9 known errors in `tests/test_fem_engine.py`
  and `tests/test_materials.py` (git-ignored baseline files absent). Do not pass `-x`. It
  takes about 35 minutes; run it in the background.
- Scratch files: `/tmp/claude-1010/s/547435053164/scratchpad/work/` (can be wiped).
- From step 0: the shape optimizer (`optimize_geometry.py`) has `Options.quadratic`,
  validation meshes (`validate`, `retains`, the `validator` argument), default damping 1e-2
  and a step travel that follows the realized-over-predicted gain. Run it as
  `--quadratic --edge-length 5 --validation-meshes 3 --validation-edge-length 2.5`. An
  optimization evaluation at quadratic 5 mm takes 27 to 42 s with other users on the GPU;
  a validation of three 2.5 mm meshes about 265 s. In 16 evaluations it took the bar from
  28.42 to 29.30 on validation meshes under Thrust 1's trajectory, at 108% volume (not a
  claim: equal volume is step 2, the designs step 5).
- The 5 mm optimization mesh reads 0.2 to 0.3 higher in log det than 2.5 mm validation
  meshes for the same shape, with the same ordering.
- With the 110% band the optimizer runs straight to the band's edge (108%) within about
  ten evaluations: added volume is the easiest gain. Expect equal volume to remove much
  of it.

- From step 1: **how to add a backend.** `geometry_design/backend.py` documents the
  interface. A backend has `frame` (the `sdf.SDFConfig` of the bar: dimensions, mounting
  zones, envelope; shared by all), `realize(design, edge_length=, quadratic=, dt=)`,
  `penalties(options) -> penalty(design) -> (value, gradient)`, `report(design) ->
  constraints.GeometryReport`, `design_of` / `native`. A realization has `specimen`,
  `points`, `tets` (corners), `boundary`, `nodes(design, check=)` (raise
  `backend.MotionError` when the mesh cannot follow), `pull(design, rest_gradient)`,
  `motion_jacobian(design)` (d boundary nodes / d design: the optimizer's metric) and
  `travel(nodes)`. Generic entry points: `optimize_geometry.optimize_shape(backend, design,
  control, options)`, `assess_design`, `validate`. `optimize_geometry(config, params, ...)`
  and `assess(config, params, ...)` are thin neural-SDF wrappers kept for `codesign`, `demo`
  and the tests. Not yet behind the interface: `codesign.py` (alternation and its
  trajectory phase build meshes with `tetmesh` directly), `compare_with_bar`, `save_result`
  (uses `sdf.save`), `demo.py`: generalize them when step 5 needs them.
- The optimizer's remesh trigger (`remesh_travel`, a fraction of the mesh size, from the
  neural SDF's edge snapping) is still applied to every backend. A map-based backend (steps
  3, 4) does not need remeshing for that reason; let the realization say when it does.
- To compare two code versions on identical meshes (fTetWild is not reproducible), patch
  `tetmesh.tetrahedralize` to record or replay its output: the script used was
  `/tmp/claude-1010/s/547435053164/scratchpad/work/replay.py` (scratch; rewrite if gone).

- From step 2a: **equal volume is `Options(equal_volume=True)`** (CLI `--equal-volume`). A
  backend must offer `volume(design) -> (fraction of the bar's volume, gradient)`, in the
  SAME measure as its hard check's `volume_fraction` (a different grid disagreed by over 1%
  on irregular fields and let trials through at 98.7%). `Options.hard_limits` is what
  `_violations` and the penalties use; `Options.limits` is the user's band. The neural
  field's hard-check volume reads 0.15% under the exact volume for the bar (99.85%); mesh
  volumes are the independent measure (`tetmesh.tet_volumes`).
- **A first sign, not a claim:** at equal volume the neural shape still climbs. Two runs of
  14 evaluations on quadratic 5 mm meshes under Thrust 1's trajectory: 28.83 to 29.17 and
  28.66 to 29.30 (optimization meshes, single meshes, 5 mm noise about 0.13). With the 110%
  band the same budget gave 28.70 to 29.50. So roughly two thirds of the early gain is not
  volume. Step 5 measures it properly.

- From step 2b: `geometry_design/safety.py` has the mesh-convergent measures
  (`SafetyMeasures(specimen).over(positions)`, `trajectory_safety`); every
  `assess_design` (so every validation mesh) computes them and judges them as hard limits
  (`Limits.max_nonlocal_stretch`, `max_peel`, `max_shear`; `Assessment.safety`).
  **The optimizer is not steered by them**: its costs are still the wrench cost and the
  pointwise stretch of the designable part; a design that breaks a new limit is only
  refused at validation. If step 5's runs lose designs that way, add costs then.
  **Residual mesh dependence to carry as uncertainty**: from 2.5 to 1.8 mm the bar's nonlocal
  stretch rises 0.006 and its peel 0.020 MPa (3.6%), and the peel increments are not
  shrinking; a design at 97% of the peel limit on the working mesh may be over it on a
  finer one. The comparison between designs on one mesh size is unaffected.
- Equal-volume restoration (corrected after 2a): each Newton step uses the metric's shortest
  volume-changing direction at the current point, and a trial that cannot be put on the
  bar's volume is refused and the step shortened. With a direction fixed at the start, about
  one run in three simulated a trial at 99.0% to 99.3% volume (always rejected by the hard
  check, never kept).

- From step 2c: resolutions of the mesh-free checks (neural SDF backend's `report`):
  connectivity 0.5 mm (a narrower crack reads as one piece), feature thickness about 0.01 mm,
  thin regions from 1 mm across. `minimum_feature` now reads walls exactly instead of up to
  0.25 mm thick, so a design that sat at "4.0" under the old reading may now read 3.8 and be
  refused: the penalty aims 1 mm inside the limit, so this should be rare. Every assessment
  also checks the simulated mesh is one piece. Other backends need their own equivalent
  checks in `report` (a map-based backend keeps the bar's topology, so connectivity is
  automatic; feature size is not).
- **Two flaky tests** (first seen in step 2c's suite run, both pass in isolation, on old and
  new code): `test_experiment_design_sensitivities.py::test_tangent_sensitivities_match_the_
  finite_difference_reference` (5.4e-5 against 5e-5) and `test_geometry_design_shape_
  sensitivity.py::test_wrench_derivative_along_a_field_direction_matches_finite_differences_
  of_rollouts` (5.3e-4 against 5e-4). They compare a tangent with finite differences of
  rollouts, which are good to about 1e-4; their tolerances sit at that noise. Not loosened.
  If one fails in a suite run, rerun it alone before concluding anything.

- From step 3: **map backends.** `backend.MapBackend` / `MapRealization` carry a fresh
  fTetWild mesh of the *bar* along a smooth map `transform(points, design)` (JAX). A
  subclass supplies `size`, `transform`, `local_volume(points, design)` (the map's Jacobian
  determinant), `volume`, `report`, `penalties`, `out_of_range`. The realization never asks
  for remeshing (`remesh_travel = inf`, which `optimize_shape` now honours), refuses a
  design outside the backend's range or where an element keeps under a fifth of the volume
  the map gives it (`volume_ratio`), and gives `motion_jacobian` and `pull` by JAX. Step 4's
  FFD backend should be a second subclass. `parametric.SectionSpline()` is the first: 40
  variables, zero is the bar; use `optimize_geometry.optimize_shape(backend, backend.bar(),
  control, options)`.
- A map backend's validation mesh is also a bar mesh carried by the map, so its elements
  are distorted by the design (worst element at 0.39 of its mapped volume at the edge of the
  range). If step 5's designs sit near that edge, remesh the mapped surface instead for the
  final table (not built yet).
- Heights of mesh nodes are constants while JAX traces a map: anything evaluated on them
  inside `transform` must be NumPy (the mounting mask was a traced `jnp` call and broke
  `jit`).

- From step 4: `ffd.FreeFormDeformation()` is the third shape backend: 288 variables, linear
  map, range = control displacement within 6 mm and displacement gradient within 0.5. Three
  shape backends now run through `optimize_shape` unchanged: `backend.NeuralSDF(config)`,
  `parametric.SectionSpline()`, `ffd.FreeFormDeformation()`; each has `bar()` for the
  starting design. **Before step 5's runs:** `codesign.py` (alternation with the trajectory
  phase), `compare_designs` and saving still take a neural field; they must be generalized
  to a backend and a design vector first (split step 5: 5a that generalization and the run
  script, 5b the runs, 5c the table).
- Within their ranges neither map backend can reach the 4 mm feature limit by squeezing
  alone (FFD: 8 mm at the 6 mm displacement bound); the ranges, not the feature limit, are
  what bound them. Say so when comparing with the neural field.

- **Animations (user request, 2026-12-21).** Once designs are final, animate each with the
  existing Blender machinery: extend `geometry_design/animate.py` (it knows only the Thrust 2
  neural designs) to take any backend's saved `t4_*` design, simulate on quadratic tets, and
  render the bar under its best trajectory beside each backend's shape and joint design.
  Step 5d does the shape backends after 5c; step 10b adds the reconstructed topology solid.
  "Final" is read as: the designs the tables report, not intermediate ones.
- **A second machine, linbox03 (user offered it 2026-12-22; linbox02 refused the password).**
  Same OS, driver and GPU as linbox01, no shared home, no nvcc. The repo with its `.venv`
  and built megakernel, `uv`, fTetWild (`~/.local/bin`) and its `libtbb` (`~/.local/lib`)
  were copied there by rsync; runs there need
  `LD_LIBRARY_PATH=$HOME/.local/lib PATH=$HOME/.local/bin:$PATH` and `.venv/bin/python`.
  The megakernel's libraries are NOT in the repo: they are in
  `~/.cache/diff_vbd/newton_mk/<hash>` and were copied too. Without them the trajectory
  phase does not say so: it reads every rollout as infeasible (log det -inf) and stops with
  "no simulated trajectory was inside the limits" (seen once; a missing library should
  raise instead, not fixed yet).
  Access is by password over `SSH_ASKPASS` (helpers `r3.sh`, `rsh3.sh` in the scratch folder).
  Logs are in `~/t4logs` there. A megakernel change must be rebuilt here and the libraries
  copied again. Results (`assets/designs/t4_*`) must be copied back before committing.
  Running there now: `--backend neural --mode joint` (log `~/t4logs/run_neural_joint.log`).
  Locally: sections joint, then ffd joint (`runs5b_local.sh`).
- **5b results so far (validation log det, 3 fresh 2.5 mm meshes; not the table).** Bar, best
  trajectory 30.603 +- 0.005. Shape only: sections 30.983 +- 0.007, FFD 31.002 +- 0.004,
  neural 31.308 +- 0.019 (102 min). Joint: sections 31.244 +- 0.008 (215 min; its first
  trajectory phase had to pull back, 30.87, and the last one gained it back), neural
  32.020 +- 0.123 (194 min, on linbox03; note the large sd). FFD joint is running locally
  (started 04:09 on 2026-12-22). The comparison of step 5c was started early on linbox03
  for the seven designs that exist (`~/t4logs/compare.log`, it writes
  `assets/designs/t4_comparison.json` there and resumes); FFD joint must be added to it
  after its files are copied over.
- **Seen in the comparison, to be explained in 5c before any claim is made.** FFD joint
  finished: validation 31.456 +- 0.007 (226 min). At 1.8 mm the NEURAL JOINT design breaks
  the stretch limit badly on all three meshes (largest principal stretch 2.376, 2.218,
  2.030 against 1.5; Fy at 104.4% and 100.1% on two) and its log det is not mesh-stable
  (32.192, 32.126, 32.872), although at 2.5 mm it read 31.90 to 31.99 with stretch 1.42 to
  1.45 on five meshes. The neural SHAPE design is fine at 1.8 mm (31.28 to 31.31, stretch
  1.458). The sections joint design is over the limit on one of three 1.8 mm meshes
  (1.511). First thing in 5c: find where the neural joint design's stretch peaks (a notch
  or thin feature the 2.5 mm mesh does not resolve is the guess, NOT verified) and whether
  the 5 mm / 2.5 mm meshes the optimizer and validation used simply cannot see it. Do not
  report the neural joint design's 2.5 mm number as a result until this is understood.
- **5c in progress: where the neural joint design's stretch peaks (measured 2026-12-22,
  one mesh per size, scratch script `diag_neural.py`).** At 2.5 mm: no designable tet over
  1.5, peak 1.433 at the moving mount's edge (z about 69 of 80; the mount zone starts at
  70), min det F 0.55. At 1.8 mm: peak 1.744, only 4 of 44,456 designable tets over 1.5,
  all at ONE corner of the section at the moving mount's edge, (x, y, z) about (-9.7, 9, 69),
  at steps 49 to 77 of 100, with det F down to 0.17 to 0.24 there (crushed, not stretched:
  the "largest principal stretch" is of a nearly collapsed tet). Those tets are well shaped
  (quality 0.2 to 0.45), so it is not a sliver. The nonlocal stretch is 1.404 / 1.411 at
  2.5 / 1.8 mm and peel, shear are unchanged: the averaged measures do not see it. So it
  is a local crushing at the re-entrant corner where the bonded mount meets the free
  surface, which the 2.5 mm mesh does not resolve, i.e. the pointwise limit near the mount
  edge is not mesh-converged for this design and trajectory (step 2b measured the same
  kind of drift for the bar, far milder). Not yet explained: why the log det also moves
  (31.93 at 2.5 mm; 32.13 to 32.87 at 1.8 mm). Running: a scan of the trajectory scale on
  one 1.8 mm mesh for neural joint (local, `scan_neural.log`) and for sections joint then
  neural joint (linbox03, `~/t4logs/scan.log`), to see how much shrinking a repair at
  1.8 mm would need. Plan: 5c states the table as measured (both joint designs marked as
  failing at 1.8 mm); if the scan shows a modest shrink is enough, a repair of those two
  on 1.8 mm meshes is a further sub-step (the repair already exists, only at 2.5 mm).
- **The scale scan (one 1.8 mm mesh each).** Neural joint, trajectory scaled by 1.00 / 0.95
  / 0.90 / 0.80: log det 32.378 / 32.061 / 31.721 / 30.537; pointwise stretch 2.434 /
  2.442 / 2.465 / 1.379; nonlocal 1.407 / 1.390 / 1.372 / 1.336. The pointwise stretch does
  NOT fall with the scale until it disappears between 0.90 and 0.80: the corner collapse is
  a snap (a local instability, present or absent), not a smooth strain, which is also why
  the log det is not mesh-stable there. At 0.80 the design reads 30.54, BELOW the bar's
  best (30.63), so the neural joint design's standing depends entirely on where between
  0.80 and 0.90 it becomes feasible. Sections joint at 1.00 / 0.98 / 0.96: log det 31.271 /
  31.132 / 30.992, pointwise stretch 1.496 / 1.487 / 1.477 (each 2% costs 0.14).
- **5c2 running (started 10:20 on 2026-12-22).** `designs.fine_repair` (new, uncommitted in
  `designs.py`): the saved joint design, its trajectory shrunk 2% at a time until it is
  inside every limit on three fresh 1.8 mm meshes; saved as `t4_<backend>_joint_fine.npz`
  and picked up by `saved_designs` as "<backend>, joint_fine". Sections locally
  (`run_sections_joint_fine.log`), neural on linbox03 (`~/t4logs/run_neural_joint_fine.log`,
  up to 12 shrinks, about 20 min each). Then `--compare` again (it only adds the new rows).
  This is the existing repair on the finer mesh, not a new control; the shapes are untouched.
- **5c2 so far (11:01).** Sections joint: the repair found it inside every limit at scale
  1.000 on three fresh 1.8 mm meshes (31.260 +- 0.017, stretch below 1.5), so nothing was
  changed and the redundant `t4_sections_joint_fine.*` was deleted. With the comparison's
  three and the scan's one, that design is over the stretch limit on 1 of 7 meshes at
  1.8 mm (1.511): it sits ON the limit, and is to be reported as marginal, not repaired.
  Neural joint, second scan mesh (linbox03), scale 1.00 / 0.95 / 0.90 / 0.80: log det
  32.264 / 32.018 / 31.501 / 30.564, pointwise stretch 2.131 / 1.828 / 1.533 / 1.403. On
  this mesh the stretch falls smoothly with the scale, so "a snap" (previous note) is true
  of one mesh and not of the other: what is established is only that the peak is local,
  mesh-dependent and gone by 0.80. The neural repair's first reading at scale 1.000:
  32.324 +- 0.211 with stretch 2.117 to 3.046 and Fy to 105.4%; it is shrinking.
- **Step 5b is done; 5c is next and its measurement already exists.** The comparison ran on
  linbox03 and its record is `assets/designs/t4_comparison.json` (copied here, not yet
  committed; commit it with 5c). 5c is the explanation and the statement, not more runs,
  except what the neural joint question needs. The `t4_*_partial.*` files are checkpoints
  of the runs and are deliberately not committed.
- **Changed during 5b (committed in `dae4bae`):** the shape phase's safety charge is now relative to
  the level each optimization mesh starts at (`state["safety_start"]`) and its weight is
  2e2, and with validation meshes the optimization mesh's safety reading no longer counts
  as a violation. Reason, measured: the first sections run stood still at the bar, every
  trial gaining log det (30.67 to 30.76) and refused, because its 5 mm mesh read the bar's
  own trajectory at 0.94 of a limit against a fixed charge level of 0.90; the ffd run's
  mesh read 0.81. The hard limits on validation meshes are unchanged. Log of the stalled
  run: `run_sections_shape_first.log` in the scratch folder.

- From step 5a: **how to make a design.** `python -m diff_mat_char.geometry_design.designs
  --bar-trajectory | --backend {sections,ffd,neural} --mode {shape,joint} | --compare |
  --table`. Files: `assets/designs/t4_bar_trajectory.json`, `t4_<backend>_<mode>.npz/.json`,
  `t4_comparison.json`. `designs.OPTIONS` is the one set of controls (quadratic 5 mm, equal
  volume, 3 validation meshes at 2.5 mm every 3 accepted steps). Joint runs start from the
  bar under its best trajectory with a geometry phase and end with a repaired trajectory.
  A joint run checkpoints to `t4_<backend>_joint_partial.npz` after every phase.
- **Run GPU jobs one at a time.** The suite beside a design run took 108 minutes instead of
  55 and a Thrust 1 Monte Carlo test timed out (it passes alone in 7 minutes).
- **Linear tets cannot carry the traction limits**: on 5 mm linear tets the bar under Thrust
  1's trajectory reads peel 0.96 and shear 0.86 MPa, against 0.49 and 0.36 on quadratic
  tets; nonlocal stretch agrees (1.318 against 1.326). Any optimizer or assessment run with
  `quadratic=False` now finds the bar itself outside the limits. Tests that run them use
  quadratic tets; `demo.py` and the Thrust 2 designs (linear) will show violations until
  step 11 redoes them.
- The trajectory phase aims at 90% of the three safety limits (`Options.safety_target`), the
  shape phase charges them beyond 90% in its merit without a gradient. If a shape run
  stalls against one of them, that is why; a differentiable cost would be the next step.

## Step 0: Thrust 3's step 4 closed out (done)

Details, numbers and tests are in `docs/thrust3-progress.md` ("Step 4" and "Hand-over to
Thrust 4"). Check: a step that helps only the optimization mesh is not retained (test);
retained validation log det 28.423, 29.025, 29.223, 29.298 on a short run; about 88 s
added per accepted step. Suite: 230 passed, 5 skipped, the 9 known errors. Pushed on
`thrust3-objective`; `thrust4-representations` cut from `3711863`.

## Step 1: a representation-independent optimizer (done)

Code: new `geometry_design/backend.py` (the interface, `MotionError`, `NeuralSDF`,
`NeuralSDFRealization`); `optimize_geometry.py` now has `optimize_shape`, `assess_design`,
`validate(backend, design, ...)` and `ShapeResult`, working on a flat vector of design
variables; the field penalties, the mesher call and the mesh motion moved into the backend.
The mixed information adjoint, the merit, the step control and the validation logic are
unchanged and shared. Tests: `tests/test_geometry_design_backend.py` (5), one of which
asserts that the three shared functions contain no call to the field, the mesher or the mesh
motion.

**Check 1: the same history as before the refactor.** fTetWild is not reproducible, so the
mesher's output was recorded during a run of the pre-refactor code (`3711863`) and replayed.
Run: bar, Thrust 1's trajectory, quadratic 5 mm, 7 evaluations, one validation mesh every
two accepted steps; 6 meshes in all. Largest difference over the 7 evaluations:

| quantity | pre-refactor code replayed (the floor) | refactored code |
|---|---|---|
| notes, accept/reject, mesh index, node count | identical | identical |
| log det | 6.3e-11 | 6.8e-11 |
| merit | 5.0e-9 | 2.7e-9 |
| wrench use | 5.1e-11 | 6.4e-11 |
| stretch | 5.0e-11 | 4.7e-11 |
| travel (mm) | 1.5e-10 | 1.2e-10 |
| final weights | 4.0e-11 | 5.4e-11 |

The refactored code differs from the original run by no more than the original code differs
from itself: within solver repeatability.

**Check 2: the suite.** 235 passed, 5 skipped, the 9 known errors (31 min): the 230 of
before, unchanged, plus the 5 new tests.

## Step 2a: equal-volume mode (done)

Code: `optimize_geometry.Options.equal_volume`, `volume_tolerance` (0.5%), `hard_limits`;
in `optimize_shape`, `direction` returns the ascent within the tangent of the
constant-volume surface (in the boundary-motion metric) and the metric's shortest
volume-changing direction, and `at_bar_volume` puts every trial back on the bar's volume by
Newton steps along it before it is simulated; `backend.NeuralSDF.volume`. "Enforced like the
other limits": the narrowed band is a hard limit in `assess_design` and on validation
meshes, and the field's volume penalty acts inside it; the tangent step and the restoration
are what keep the optimizer from spending its trials on rejected volumes.

**Check: equal-volume designs measure within 0.5% of the bar's volume.**

- Mesh volume over the bar's exact volume, fresh quadratic meshes: the bar 1.00000 (three
  2.5 mm meshes and one 5 mm); the design of a 14-evaluation equal-volume run 0.99930,
  0.99933, 0.99925 at 2.5 mm and 0.99887 at 5 mm: **0.07% under, against 0.5% allowed.**
- Inside a run (second run, after the fix below): every one of 15 evaluations within 9e-5
  of the starting volume in the hard check's measure; all 9 trials accepted; realized over
  predicted gain 0.84 to 1.18 for the first six, then 0.49, 0.23, 0.68.

**Correction (found while finishing step 2b).** The explanation below was incomplete: after
the measure was made consistent the test still failed once in the next full suite run (a
trial at 99.0%). The second cause was the restoration's fixed direction; see step 2b's
record and the note above. With both fixed the test passed three times out of three.

**What the first attempt got wrong.** The restoration measured volume on a 1 mm grid, the
hard check on a 0.5 mm grid. On the irregular fields that long steps produce the two differ
by more than 1%: trials were simulated at 99.3%, 99.3% and (in the test) 98.7% of the bar's
volume, each flagged by the hard check and rejected. Found by
`test_in_equal_volume_mode_every_trial_keeps_the_bars_volume`, whose bound (a quarter of the
tolerance) was set after seeing that properly restored trials stay within 5e-4. Fixed by
using the hard check's own measure.

Tests: `tests/test_geometry_design_backend.py` (+3: the bar measures 1 and the volume
gradient matches finite differences; the narrowed band; tangent step plus restoration),
`tests/test_geometry_design_optimize.py` (+1, GPU, the run above in small). Suite before the
measure fix: 238 passed, 1 failed (that test), 5 skipped, the 9 known errors; after the fix
the four volume tests were rerun and pass (the full suite was not rerun for that one
function).

## Step 2b: safety measures that hold everywhere (done; two of four converge)

Code: new `geometry_design/safety.py` (`SafetyMeasures`, `Safety`, `trajectory_safety`,
`refinement_study`, CLI `python -m diff_mat_char.geometry_design.safety [--summarize]`);
`constraints.Limits.max_nonlocal_stretch`, `max_peel`, `max_shear`;
`optimize_geometry.assess_design` computes the measures from one extra rollout and
`_violations` judges them; `Assessment.safety`. Record: `docs/figures/thrust4_safety.json`
(all three attempts, tagged by `radius` and `traction_from`). Tests:
`tests/test_geometry_design_safety.py` (9): the element-mean deformation gradient is exact
on four- and ten-node tets (affine and quadratic fields), the averaging operator, a
homogeneous deformation gives its own stretch and its own traction `P N` away from the rim,
nothing at rest, and the limits as hard violations.

**The measures.**

- *Nonlocal stretch*: element-mean deformation gradients averaged by rest volume over the
  ball of radius R around each element centroid; largest principal stretch of the average,
  over every element (mounting zones included) and every step.
- *Interface traction*: at each node of a bonded face, `sum_a w_a f_a / sum_a w_a A_a` with
  `f_a = dE/dx_a` the reaction force of held node a, `A_a` the face integral of its shape
  function and `w` a cone of radius R. By virtual work the numerator is exactly the integral
  of the traction against the mesh's interpolant of `w`. Peel = largest normal part pulling
  the specimen off a fixture, shear = largest tangential part, both faces, all steps.

**The check: the bar under its best trajectory, three fresh quadratic meshes per size.**

Final definition (R = 5 mm, reactions):

| size | nonlocal stretch | peel MPa | shear MPa | traction MPa | pointwise stretch, all tets | pointwise, designable |
|---|---|---|---|---|---|---|
| 5 mm | 1.3632 +- 0.0035 | 0.5409 +- 0.0133 | 0.4816 +- 0.0261 | 0.7010 +- 0.0267 | 1.5108 +- 0.0084 | 1.4052 +- 0.0189 |
| 3.5 mm | 1.3760 +- 0.0064 | 0.5437 +- 0.0024 | 0.5275 +- 0.0079 | 0.7674 +- 0.0083 | 1.5691 +- 0.0143 | 1.4139 +- 0.0121 |
| 2.5 mm | 1.3817 +- 0.0020 | 0.5605 +- 0.0001 | 0.5416 +- 0.0080 | 0.7853 +- 0.0102 | 1.5975 +- 0.0004 | 1.4118 +- 0.0025 |
| 1.8 mm | 1.3875 +- 0.0009 | 0.5805 +- 0.0006 | 0.5274 +- 0.0164 | 0.7668 +- 0.0151 | 1.6483 +- 0.0062 | 1.4090 +- 0.0011 |
| change 2.5 to 1.8 | +0.0058 (2.9 sd) | +0.0200 (32 sd) | -0.0142 (0.9 sd) | -0.0185 (1.2 sd) | +0.0508 (8.2 sd) | -0.0029 (1.1 sd) |

("sd" = the larger of the two sizes' standard deviations over three meshes.)

- **Shear and traction magnitude pass**: they change by about one sd.
- **Nonlocal stretch does not pass as stated**: +0.0058 (0.4%) is 2.9 sd, with an sd of only
  0.002. It is nine times steadier than the pointwise stretch over all tets (+0.051), and
  its increments shrink (0.013, 0.006, 0.006).
- **Peel does not pass**: +0.020 MPa (3.6%), increments 0.003, 0.017, 0.020: not shrinking.
  The traction is singular at the rim of a bonded face and the largest cone average sits at
  the rim, where the cone's support is cut by the face's edge. Not established to converge.

No further tuning: the result stands as measured, and the two drifts are carried as an
uncertainty on those limits (see "What the next iteration must know").

**The two earlier attempts** (kept in the record):

1. R = 2 mm, traction from the stress of the elements behind the face at their mean
   deformation gradient. Change 2.5 to 1.8 mm: stretch +0.011 (6 sd), peel +0.016 (4.7 sd),
   shear +0.188 (19 sd), traction +0.316 (9 sd). R was smaller than every mesh but the
   finest, so the averages covered one element and followed the element size.
2. R = 5 mm, same traction: stretch +0.006, peel +0.004 (0.8 sd), shear +0.042 (2.1 sd),
   traction +0.090 (2.6 sd), not monotonic (shear 0.460, 0.442, 0.484). Replaced the
   traction by the reaction-force form, which cured shear and magnitude; peel, which looked
   converged here, turned out to be the measure that drifts once computed exactly.

**The limits, as assumptions**: see "Assumptions for the user to confirm". Under them the
bar is feasible under both trajectories (quadratic 5 mm: Thrust 1's trajectory, stretch
1.331, peel 0.491, shear 0.370; its best trajectory, 1.373, 0.523, 0.505).

**Equal-volume restoration corrected** (a regression from 2a found by the suite): see the
note under "What the next iteration must know".

Suite before the restoration fix: 247 passed, 1 failed (the equal-volume test, 99.0%), 5
skipped, the 9 known errors. After the fix: the equal-volume test passed three times
running, and the full suite gave 248 passed, 5 skipped, the 9 known errors (43 min).

## Step 2c: what the sampled checks resolve (done)

Code: `constraints.connected_bodies` (grid 1 mm to 0.5 mm), `minimum_feature` (zero crossing
interpolated; surface sampled every 1 mm instead of 2), `surface_samples` (nodes chosen by
estimated distance, value over gradient size, so a scaled field is sampled as densely as a
distance field), `optimize_geometry.mesh_pieces` and its use in `assess_design`. Tests:
`tests/test_geometry_design_constraints.py` (+13).

**Measured, on analytic fields with random placements** (the bar with a planar oblique cut;
the bar with a blind round hole leaving a 2 mm membrane; a slab waist of given thickness):

| check | before | after | stated resolution |
|---|---|---|---|
| connectivity: cut caught, of 20 | 1 mm grid: 1.0 mm 20, 0.8 mm 6, 0.6 mm 0, 0.4 mm 0 | 0.5 mm grid: 1.0 / 0.8 / 0.6 / 0.5 mm 20, 0.4 mm 9, 0.3 mm 0 | a gap 0.5 mm wide (and a bound: face-adjacent cell centres are at most the spacing apart along any direction, so a path cannot step over a planar gap that wide) |
| feature thickness of a waist | 3.6 read 3.75; 3.8, 3.9, 4.0 read 4.00; 4.1 read 4.25 | 3.6, 3.8, 3.9, 3.95, 4.0, 4.05, 4.1 read to 0.001 | 0.01 mm on a distance field |
| thin patch caught, of 60 | 2 mm sampling: 0.5 mm 57, 0.75 mm 59, 1.0 mm 60, 1.5 mm 59, 2.0 mm 60 | 1 mm sampling: 0.5, 1.0, 1.5, 2.0, 3.0 mm all 60 | a thin region 1 mm across |

**The check.** *A defect just above the stated resolution is caught*: tests with a 0.6 mm cut
at four orientations (two pieces, not joined), walls of 3.6, 3.9 and 3.95 mm (read within
0.02 and refused), and 2 mm membranes over patches of 1.0, 1.5 and 4 mm. *What a smaller one
does* is documented in the docstrings and shown by two tests: a 0.3 mm crack is reported as
one piece, and a 0.5 mm thin patch that the old 2 mm sampling missed at one placement is not
reported there (and is found at 1 mm). An earlier claim of mine that the old sampling caught
every patch down to 0.5 mm came from 20 placements; 60 placements showed the misses.

Cost: `minimum_feature` on the bar takes 1.1 s on CPU with 1 mm sampling (14,400 samples)
against 0.24 s (2,000 samples).

Suite: 260 passed, 2 failed, 5 skipped, the 9 known errors. The 2 failures are the flaky
finite-difference tests described under "What the next iteration must know": both passed
three times running in isolation with this code and once on the previous commit.

**Step 2 as a whole.** Equal volume: met (0.07% under on fresh meshes). Safety measures:
shear and traction converge, stretch and peel drift by 0.4% and 3.6% per refinement, carried
as an uncertainty. Check resolutions: stated and tested. Limit values and the averaging
radius: recorded as assumptions for the user.

## Step 3: the parametric backend (done)

Code: `backend.MapBackend`, `backend.MapRealization` (shared by every backend that is a
smooth map of the bar); new `geometry_design/parametric.py` (`SectionSpline`, `Range`);
`optimize_shape` honours a realization's `remesh_travel`. Tests:
`tests/test_geometry_design_parametric.py` (17, two on the GPU).

**The backend.** Each cross-section of the bar is scaled to half-widths a(z), b(z), turned by
psi(z) and moved to (cx(z), cy(z)); z is not moved. Each of the five functions is a clamped
cubic B-spline with 8 control values over the span between the mounting zones, times the
field's own mounting mask: 40 design variables, stored as departures from the bar (mm, mm,
mm, mm, rad). Zero is the bar; a = b = w(z) alone is a taper. The cross-section stays a
rectangle (the mounting faces are square), not an ellipse as `thrust3.md` sketched. Exact by
construction: the mounting zones, the topology, the volume (the map's determinant is
a b / a0^2, so the volume is an integral along the axis), the thinnest wall (2 min(a, b)).

**The four checks.**

1. *The map's Jacobian against finite differences*: largest difference 2.1e-10 over all 40
   columns at two random designs (entries up to 6.9; central difference with step 1e-5,
   whose own rounding is about 1e-10). The pull-back equals the transpose of the Jacobian of
   all nodes to 1e-8 relative.
2. *Mounting faces move by nothing*: every node within a mounting zone is bit-for-bit
   unmoved at three random designs (`assert_array_equal`), and so is every node's height.
   This needed the scaling written as x + x (a - a0) / a0 rather than x a / a0.
3. *Information gradient in the design variables against same-mesh finite differences*
   (quadratic 5 mm bar, 10 steps, three directions of 1 mm boundary motion): relative
   differences 1.9e-5, 7.8e-5, 5.3e-7, held to the neural backend's 2e-4.
4. *No inverted element over the allowed range*: **the range had to be cut.** Over the first
   range (half-widths 2.5 to 14 mm, offsets within 4 mm, twist within 0.6 rad) rough designs
   inverted elements on 5 and 2.5 mm meshes, although the continuous map never inverts:
   straight-edged elements cannot follow a section that changes sharply along the axis. The
   quantity that governs it is the rate at which a corner of the section moves sideways
   along the axis. Worst element volume over the volume the map gives it, 60 random and
   alternating designs per rate, on 5 / 2.5 / 1.6 mm meshes:

   | rate (mm per mm) | 5 mm | 2.5 mm | 1.6 mm |
   |---|---|---|---|
   | 0.3 | 0.72 | 0.75 | 0.77 |
   | 0.5 | 0.48 | 0.39 | 0.56 |
   | 0.75 | 0.21 | 0.37 | 0.39 |
   | 1.0 | 0.05 | -0.10 | 0.19 |

   The accepted range now also requires a rate of at most **0.5** (`Range.shear`); a design
   beyond it is refused (`out_of_range`), a penalty acts over the last tenth of every edge
   of the range, and independently a realization refuses any design whose worst element is
   under 0.2. A test takes 20 designs at the edge of the rate on 5 and 2.5 mm meshes (all
   above 0.2) and one at rate 1.0 (refused).

Also checked: the volume's gradient against finite differences (1e-8), a mesh carried by the
map has the analytic volume to 2e-3 at 2.5 mm, the penalties and report see a 3 mm wall and
a section outside the envelope, and the shared optimizer drives the backend at equal volume
on one mesh without remeshing (GPU, 5 evaluations).

Two bugs of mine found by these tests and fixed: the rate's gradient was undefined where a
corner does not move (the mounting zones), which made the whole penalty gradient NaN; and the
mounting mask was evaluated with JAX on mesh heights inside the traced map.

Suite: 278 passed, 5 skipped, the 9 known errors (56 min, with another user's jobs on the GPU).

## Step 4: the free-form-deformation backend (done)

Code: new `geometry_design/ffd.py` (`FreeFormDeformation`, `Lattice`, `Range`), a second
subclass of `backend.MapBackend`. Tests: `tests/test_geometry_design_ffd.py` (15, two on the
GPU).

**The backend.** X' = X + sum B_i(u) B_j(v) B_k(w) d_ijk with clamped cubic B-splines; the
design is the displacements of the free control points (mm), zero is the bar, and the map is
linear in the design.

**Lattice resolution and why.** 4 x 4 control points across the 20 mm section, 10 layers
along the 60 mm between the mounting zones, the 2 layers nearest each zone fixed at zero:
4 x 4 x 6 x 3 = **288 variables**.
- Across, four points is one cubic patch, the fewest a cubic spline allows: it can taper,
  shear, bend, bulge and twist a section, and cannot put two separate features across 20 mm
  (which a 4 mm feature limit would barely admit).
- Along, ten layers give seven knot intervals of 8.6 mm: finer than the spline-section
  backend's 12 mm and about the 10 mm over which the neural field's mounting mask rises.
- Two fixed layers per end make both the displacement and its axial derivative vanish where
  the lattice meets a mounting zone, so the zones do not move and the join is smooth. These
  are the "control points that would move the mounting faces".

**The four checks.**

1. *Jacobian against finite differences*: the Jacobian is constant (identical at two
   designs); against difference quotients along five random directions at two designs the
   largest difference is 6.7e-12. The pull-back is its transpose to 1e-10.
2. *Mounting faces move by nothing*: nodes within a mounting zone are bit-for-bit unmoved at
   three random designs, and the displacement gradient at the join is below 1e-12.
3. *Information gradient against same-mesh finite differences* (quadratic 5 mm bar, 10 steps,
   three directions of 1 mm boundary motion): relative differences 4.1e-7, 4.1e-6, 5.4e-5,
   held to the neural backend's 2e-4.
4. *No inverted element over the allowed range*: the range is control displacements within
   6 mm and a displacement gradient (largest spectral norm at the volume's Gauss points) of
   at most **0.5**, set from this measurement of the worst element's volume over the volume
   the map gives it (40 random and layer-alternating designs per size, 5 / 2.5 / 1.6 mm):

   | gradient size | 5 mm | 2.5 mm | 1.6 mm |
   |---|---|---|---|
   | 0.3 | 0.79 | 0.77 | 0.80 |
   | 0.5 | 0.56 | 0.55 | 0.57 |
   | 0.75 | 0.36 | -0.05 | 0.26 |
   | 1.0 | -0.77 | folded | folded |

   Tested on 20 designs at the edge of the range on 5 and 2.5 mm meshes (all above 0.2) and
   one at 1.0 (refused).

Also: the volume is the integral of the map's determinant by Gauss quadrature (5 points per
knot interval and direction, exact for this piecewise polynomial); a 1.6 mm mesh carried by
the map has that volume to 2e-4 (5 mm: 3e-4 over); its gradient matches finite differences;
the thinnest wall is the nearest-sample distance between opposite faces sampled 1 mm apart;
penalties and report see a squeezed wall and a section outside the envelope; the shared
optimizer drives it at equal volume on one mesh (GPU, 5 evaluations).

One bug of mine found on the way: derivatives of single B-spline basis elements fail at the
clamped ends; the basis is now built from one `BSpline` with identity coefficients.

Suite: 291 passed, 2 failed, 5 skipped, the 9 known errors (56 min). Neither failure is in
this step's code:

- `test_geometry_design_optimize.py::test_a_step_that_helps_only_the_optimization_mesh_is_
  not_retained`: a flaw of the test. When the optimization mesh is remade the new row
  carries the validation record of the shape it re-evaluates, and the test counted it
  twice; whether a remesh falls inside the test's two steps depends on the mesh. The test
  now counts each judged shape once; passed twice running.
- `test_geometry_design_codesign.py::test_one_short_round_of_codesign_improves_on_its_start_
  inside_every_limit`: **a real gap, not fixed here.** The round's final design was assessed
  at peel 0.683 MPa, over the 0.65 limit of step 2b. Neither phase of the co-design is
  steered by the new safety measures (see step 2b's note), so a design it produces can
  break them; whether it does depends on the mesh, which is why the two earlier suite runs
  passed. Step 5a fixes this (the trajectory phase gets the three measures as constraints,
  the shape phase as costs or as a refusal at validation) before any design is produced.
  Until then that test can fail.

## Step 5a: co-design for any backend, steered by the safety limits (done)

Code: `codesign.py` (`ShapeDesign`, `trajectory_for`, `codesign_shape`, `compare_shapes`,
`save_shape`, `load_shape`; `ShapeDesignProblem` with twelve constraints; the neural-field
functions are wrappers), `optimize_geometry.py` (`Options.safety_target`, `safety_weight`;
every trial's row has `safety`, `safety_use`, `safety_cost`; violations judged with them),
`safety.py` (`limit_usage`, one compiled reaction-force function), new `designs.py` (the
run script: `repair`, `bar_trajectory`, `shape_design`, `joint_design`, `compare`, `table`).
Tests: `tests/test_geometry_design_designs.py` (6), `test_geometry_design_codesign.py` (+2,
and its fixtures moved to quadratic tets), two optimizer tests moved to quadratic tets.

**What changed in behaviour.**
- Trajectory phase: usage has twelve entries; nonlocal stretch, peel and shear are measured
  against 90% of their limits, from the same rollout as the pointwise stretch.
- Shape phase: each trial is assessed on the three measures on the optimization mesh, a
  trial outside a hard limit is not kept, and the merit is charged beyond 90% of a limit.
  No gradient carries them.
- A trajectory found on the 5 mm mesh is then shrunk 2% at a time until the design is inside
  every hard limit on three fresh 2.5 mm meshes (`designs.repair`).

**Why tests moved to quadratic tets.** With the safety limits active, three tests on linear
5 mm meshes failed: the optimizer returned no shape, because the bar itself was outside the
traction limits there. Measured, bar under Thrust 1's trajectory, 5 mm:

| amplitude | element | nonlocal stretch | peel MPa | shear MPa |
|---|---|---|---|---|
| half | linear | 1.149 | 0.448 | 0.327 |
| half | quadratic | 1.151 | 0.252 | 0.111 |
| full | linear | 1.318 | 0.963 | 0.864 |
| full | quadratic | 1.326 | 0.494 | 0.356 |

Linear tets read the interface tractions about twice too high (the same stiffness defect
that ruled them out for log det). The tests' assertions are unchanged; only their element.
The co-design round test also moved to a 7 mm mesh with a 30-minute allowance (a round on
quadratic 5 mm tets takes about 20 minutes; the test took 22 on 7 mm on a busy GPU).

**Check.** The gap found in step 4 is closed: the co-design round test, whose final design
had broken the peel limit, passes, as do tests that a trajectory which only peels too hard
is infeasible and that a trajectory is repaired on validation meshes. Suite: 300 passed, 1
failed, 5 skipped, the 9 known errors (108 min, run beside a design job). The failure was
`test_experiment_design_information.py::test_monte_carlo_recovery_matches_the_cramer_rao_
bound` hitting its 10-minute timeout under that load; alone it passes in 7 minutes.

## Step 5b: the design runs (done)

Commit `dae4bae`. Seven designs, all at equal volume, optimized on a quadratic 5 mm mesh,
validated on three fresh 2.5 mm meshes, the last step of each a repair on those meshes.

| Design | variables | validation log det (3 meshes) | wall time |
|---|---|---|---|
| bar, its best trajectory (251 trajectories) | 0 | 30.603 +- 0.005 | |
| sections, shape | 40 | 30.983 +- 0.007 | 34 min |
| ffd, shape | 288 | 31.002 +- 0.004 | 72 min |
| neural, shape | 2273 | 31.308 +- 0.019 | 102 min |
| sections, joint | 40 | 31.244 +- 0.008 | 215 min |
| ffd, joint | 288 | 31.456 +- 0.007 | 226 min |
| neural, joint | 2273 | 32.020 +- 0.123 | 194 min (linbox03) |

The neural backend has 2273 weights (an earlier status said "7,500-odd" from memory; wrong).

What happened along the way:
- The first sections shape run stood still at the bar: the fixed 0.9 safety charge was
  already exceeded on its 5 mm mesh (0.94), so every step was charged. Changed, not tuned
  to a result: the charge is relative to each optimization mesh's starting level, weight
  2e2, and with validation meshes the 5 mm mesh's safety reading is not a violation (the
  hard limits are still decided on validation meshes). That run was discarded and redone.
- The sections shape run stopped because its two last candidates (30.990, 31.013) read a
  largest stretch of 1.503 to 1.506 on validation meshes.
- Joint runs go trajectory, geometry, trajectory, then repair. Sections: the first
  trajectory phase had to pull back (the shape-only design was 5% over the stretch target
  on the 5 mm mesh), 30.87, and the last phase made the gain. FFD: 31.31 after the first
  trajectory phase, 31.33 after the geometry phase, 31.46 at the end, so nearly all of
  its joint gain is the trajectory. Neural: 31.55, 31.83, 32.02.
- No repair had to shrink a trajectory (scale 1.000 in all three).

Check (the tests): the whole directory, alone on the GPU: 300 passed, 5 skipped, the 9
known errors, and 1 failure in `tests/test_gpu.py::TestJITCompilation::
test_jit_force_consistency` (the legacy FEM engine from the initial commit: two calls of
the same jitted function differ by 1.39e-15 against a tolerance of 1e-15). Run alone that
file fails 3 of 6 the same way. It tests nothing this thrust touches and was not changed;
it is a third known-bad legacy file beside test_fem_engine.py and test_materials.py.

Already measured for 5c (fresh meshes, `assets/designs/t4_comparison.json`), mean +- sd,
"NO" = outside a limit on at least one mesh:

| Design | 2.5 mm (5 meshes) | 1.8 mm (3 meshes) |
|---|---|---|
| bar, Thrust 1 trajectory | 28.433 +- 0.007 | 28.426 +- 0.051 |
| bar, its best trajectory | 30.599 +- 0.003 | 30.632 +- 0.001 |
| sections, shape | 30.989 +- 0.012 | 31.004 +- 0.007 |
| ffd, shape | 30.992 +- 0.007 | 31.006 +- 0.016 |
| neural, shape | 31.299 +- 0.016 | 31.296 +- 0.014 |
| sections, joint | 31.252 +- 0.007 | 31.273 +- 0.013 NO (stretch 1.511 on one mesh) |
| ffd, joint | 31.463 +- 0.005 | 31.531 +- 0.077 |
| neural, joint | 31.933 +- 0.033 | 32.397 +- 0.413 NO (stretch 2.03 to 2.38, Fy to 104%) |

The neural joint design is not a result yet: see the note under "What the next iteration
must know".

## Step 5c: the comparison, and what survives (done)

The table is in the step 5b section (fresh meshes, 5 at 2.5 mm and 3 at 1.8 mm, record
`assets/designs/t4_comparison.json`). What it shows, with the follow-up measurements:

**Thrust 2's three claims, on the trustworthy objective, at equal volume.**
1. *A shape beats the bar.* SURVIVES, for all three backends, at both sizes, inside every
   limit: under the bar's best trajectory the bar reads 30.60 / 30.63 (2.5 / 1.8 mm), spline
   sections 30.99 / 31.00, FFD 30.99 / 31.01, neural 31.30 / 31.30. Gains +0.39, +0.39,
   +0.70 at 2.5 mm, against sds of 0.003 to 0.016.
2. *The joint design beats the shape alone.* SURVIVES for FFD (31.46 / 31.53 against 30.99 /
   31.01), nearly all of it from the trajectory. HOLDS AT 2.5 mm for spline sections
   (31.25 against 30.99) but at 1.8 mm that design sits on the stretch limit: over it on 1
   of 7 meshes (1.511). FAILS for the neural backend (below).
3. *The joint design beats the trajectory alone.* SURVIVES for FFD (+0.86 / +0.90 over the
   bar's best trajectory) and, with the same caveat, for spline sections (+0.65 / +0.64).

**Between the backends.** Spline sections (40 variables) and FFD (288) are the same as
shapes within noise (30.989 +- 0.012 against 30.992 +- 0.007): the lattice earns nothing
over the splines for the shape alone. As joint designs FFD is +0.21 / +0.26 ahead and has
margin on the stretch limit (1.46 to 1.47) where the sections design has none. The neural
shape is +0.31 ahead of both as a shape, outside the noise, so the neural representation
did earn its place for the shape alone; that is the only thing it is shown to do.

**The neural joint design failed, and why.** At 2.5 mm it read 31.93 +- 0.03 inside every
limit; at 1.8 mm 32.40 +- 0.41 with a largest stretch of 2.0 to 2.4 and Fy to 104%. The
peak is a handful of tets (4 of 44,456) at one corner where the bonded moving mount meets
the free surface, crushed to 17 to 24% of their volume mid-trajectory; the 2.5 mm mesh
does not resolve it and the averaged measures (nonlocal stretch 1.40 / 1.41, peel, shear)
do not see it. Shrinking the trajectory on three fresh 1.8 mm meshes each time (scale: log
det, worst stretch): 1.000: 32.32, 3.05; 0.980: 32.43, 2.75; 0.960: 32.05, 1.90; 0.941:
31.96, 1.74; 0.922: 31.63, 1.97; 0.904: 31.59, 1.74; 0.886: 31.29, 1.63; 0.868: 31.26,
1.76; 0.851: 30.97, 1.51; 0.834: 30.84, 1.60; 0.817: 30.68, 1.55; 0.801: 30.52, inside.
So by the time it is inside every limit it reads 30.52, BELOW the bar's best (30.63) and
far below the neural shape under the bar's trajectory (31.30). The joint run's trajectory
exploited a corner that neither its 5 mm optimization mesh nor its 2.5 mm validation
meshes resolve. A uniform shrink is the crudest repair, so 30.52 is not what that shape
could do with a trajectory re-optimized under 1.8 mm validation; that was not attempted
(about a day of compute) and the user then abandoned the neural route.

**What this says about the method (carry to the README).** Validation at 2.5 mm is not
enough to certify a joint design against the pointwise stretch limit near the mount edge:
one of three joint designs passed it and failed at 1.8 mm, and a second sits on the limit.
The pointwise stretch of the designable part is not mesh-converged at that corner (step 2b
saw the mild form on the bar). Any design reported from here on is checked at 1.8 mm, and
`designs.fine_repair` (`--mode joint_fine`) repairs a joint design's trajectory there.

**Best validated design so far:** FFD joint, 31.46 +- 0.005 (2.5 mm) / 31.53 +- 0.08
(1.8 mm), +0.86 / +0.90 over the bar under its best trajectory and +3.03 / +3.10 over the
bar under Thrust 1's trajectory.

Check: the table exists at both sizes with means and sds; the three claims are stated.
Tests: `tests/test_geometry_design_designs.py` 6 passed after adding `fine_repair` (the
full suite was read at 5b; nothing else changed).

## Step 5d: animations of the shape designs (done)

`geometry_design/animate.py --thrust4` (new mode): every design of `designs.saved_designs`
but the neural ones (`--with-neural` adds them), realized by its backend on quadratic tets at
2.5 mm, simulated under its own trajectory, rendered with the existing Blender renderer.
diff-vbd's exporter reads four-node tets only, so `export_corner_motion` writes the same
archive from the corner nodes (flat facets; mid-edge nodes are not drawn).

Rendered 2026-12-22, 101 frames each, about 18 min a video, in `runs/thrust4_animations/`
(git-ignored, like the earlier animations): `bar_Thrust_1_trajectory.mp4`,
`bar_its_best_trajectory.mp4`, `sections_shape.mp4`, `sections_joint.mp4`, `ffd_shape.mp4`,
`ffd_joint.mp4`. Peak wrench in the simulated motions (N, N mm): 17.0 / 424, 14.4 / 608,
13.8 / 650, 14.3 / 662, 14.0 / 629, 14.3 / 694. Check: all six files written; one frame of
two of them looked at (the specimen, bending, in frame).

## Step 6: density in the solver (done)

**What diff-vbd already offers (read from `newton_mk/kernel.py`, `tangent.py`,
`setup/topology.py` and the README, 2026-12-22).**
- Stiffness per element: the megakernel is handed `mu` and `lam` broadcast to one value per
  tet (`kernel.py`, the `jnp.broadcast_to(material.mu, (nt,))` arguments), so per-tet Lame
  parameters already run in the forward solve, linear and ten-node tets alike. Scaling both
  by a factor `a` keeps Poisson's ratio and scales the stable Neo-Hookean energy by `a`
  (its rest-length shift depends on `mu / lam` only).
- Mass per node: the kernel takes `topology.mass`, one lumped mass per node, whatever built
  it. A consistent density factor is a different lumped mass vector: each tet's mass times
  its factor, shared out by the element's lumping weights (`TET10_CORNER_MASS`,
  `TET10_EDGE_MASS` for ten-node tets).
- Forward derivatives: `StepLinearization.tangent` takes `d_mu`, `d_lam` shaped like the
  material's (per tet when it is per tet). No direction for the mass.
- Reverse derivatives: `StepLinearization.pull` returns cotangents of the previous state,
  the rest positions and each tangent's previous-state inputs. It returns NO cotangent of
  `mu`, `lam`, the mass, or of a tangent's own `d_mu`, `d_lam`. The gradient of log det
  with respect to element factors needs all four: the factors enter the stiffness, the
  mass, and the direction of the tangent with respect to the global modulus
  (`d_mu = a` per tet).

**What each option costs.**
- (A, chosen) Extend the JAX-level derivative rules in `tangent.py`: a mass direction in
  `tangent`, and from `pull`, behind `material=True`, the cotangents of `mu`, `lam`, the
  nodal mass and each tangent's `d_mu`, `d_lam`. No CUDA change, no rebuild, the default
  path untouched. The factor-to-(mu, lam, mass) chain rule lives in diff-mat-char. Cost:
  a few extra reverse-mode outputs per pull.
- (B) A dedicated per-element factor inside the megakernel's element. Not needed: (A)
  already covers "a per-element scalar on energy and mass", so the stop-and-ask condition
  of this step does not apply.

**Done so far (uncommitted in `external/diff-vbd`, branch `experiment-design`; verified on
linbox03 because linbox01's GPU was rendering).**
- `tangent.py`: `tangent(d_mass=...)`; `pull(..., material=True)` returns `mu`, `lam`,
  `mass` and `direction_materials` (per tangent: cotangents of its `d_mu`, `d_lam`) in
  `StepPullback`; the plain `pull` is a separate rule and unchanged.
- `setup/topology.py`: `build_lumped_masses(rest, tets, weights=None)`: per-tet weights.
- **A bug found and fixed in `solver/potential.py::elastic_potential`:** with Lame
  parameters given per tet, the JAX energy closed over the whole array inside the per-tet
  `vmap`, so every tet got every tet's value (the energy came out as a sum over a
  tets-by-tets product). The megakernel was right; the JAX reference, which the tangent,
  the adjoint and `reaction_forces` differentiate, was wrong. Measured before the fix: at
  the kernel's converged state the JAX free residual was 0.19 to 0.39 of a largest
  gradient entry of 0.43 to 0.50 with per-tet arrays (even arrays of equal values), against
  6e-8 to 1e-7 with scalars; after it, 5e-8 to 1e-7 in both. Scalar materials take the old
  code path, untouched.
- Three new tests in `BoundaryDrivenTests` (run again on ten-node tets by
  `QuadraticBoundaryDrivenTests`). Measured, linear / quadratic:
  unit factors against the plain step 0.0 / 0.0 (the plain step repeats to 0.0);
  tangent along the factors: position 1.0e-8 / 6.2e-8, reaction 5.8e-9 / 2.5e-8; along the
  mass: position 1.9e-8 / 4.4e-8, reaction 1.3e-7 / 3.2e-7 (limit 5e-6, the existing
  tangent tests' own);
  pull: mu 9.7e-10 / 1.1e-7, lam 1.1e-9 / 2.2e-8, mass 1.8e-8 / 2.1e-7 (limit 5e-6);
  tangents' d_mu, d_lam 5e-12 to 2.5e-10 (limit 1e-7).
- The check, run 2026-12-22: diff-vbd's whole suite (on linbox03, GPU tests included) 469
  passed, 1 xfailed, and the one known failure (`test_static`'s bit-identity test);
  `tools/newton_mk_gpu_check.sh` on linbox01: 80 passed, 17 subtests (74 before, plus the
  six new ones). "Option off": the plain `pull` and scalar materials take their old code.
  Committed and pushed: diff-vbd `37c693b` on `experiment-design`; the pin is in the outer
  repo. What step 6 does NOT contain: the chain over a rollout (the gradient of log det
  with respect to a density field). The per-step pieces it needs are here; the chain is
  written with step 8.
- linbox03's copy of the solver sources was synced by rsync (same files as the commit); it
  has no nvcc, so a change under `newton_mk/cuda` would need the libraries copied again.

## Step 7: the density design problem (done)

Uncommitted, written while step 6's suite ran (the user asked for it).
- `experiment_design/specimen.py`: `Specimen.factors`, `nominal`, `material_parameters`,
  `with_factors(factors)` (per-tet mu, lam and the lumped masses with per-tet weights);
  `with_material` keeps the factors. `sensitivities.py`: the tangent with respect to a
  nominal modulus has direction `factors` per tet (it was `ones`, right only when uniform).
- `geometry_design/density.py` (new): `background(config, spacing, envelope=True)`: the
  30 x 30 x 80 envelope on a regular grid, six Kuhn tets a cube, made quadratic by the
  specimen; the grid's planes include the bar's faces and the mount zones' ends, so the
  spacing must divide 5 mm (10, 5, 2.5; 10/3 does NOT: it puts no plane at +-10, caught by
  the bar's volume coming out 28,444 instead of 32,000 mm^3, now refused). Mount zones
  fixed: density 1 inside the bar's section, 0 outside; the held node sets are the bar's
  end faces. `filter_matrix` (cone, by volume), `project` (tanh, `beta`, `eta`),
  `physical_density`, `interpolate` (`a_min + (1 - a_min) rho^p`), `volume_fraction`,
  `specimen`, `evaluate`, `study`.
- CHOICES MADE HERE (state them in the README): the same factor `a(rho)` on stiffness and
  mass, so an empty element keeps the solid's wave speed and has no slow local modes;
  filter radius 1.5 grid spacings by default; p = 3; eta = 0.5.
- Grid sizes: 10 mm 3 x 3 x 8 cells; 5 mm 833 corner nodes, 3,456 tets (2,592 designable);
  2.5 mm 5,577 corner nodes, 27,648 tets (20,736 designable).

**The measurement** (`docs/figures/thrust4_density.json`; the bar's best trajectory; log det
of the DENSITY MODEL, never a design's performance; one deterministic mesh per size, so no
mesh noise to quote). Columns: log det; Newton passes mean (max); CG iterations per step
mean (max); smallest det F in the solid / in the empty elements.

| pattern | h | a_min | log det | Newton | CG | det F solid / empty |
|---|---|---|---|---|---|---|
| bar, its own elements only (no void) | 5 | - | 30.784 | 4.1 (6) | 867 (1390) | 0.616 |
| bar in void | 5 | 1e-1 | 31.626 | 3.9 (8) | 807 (1969) | 0.535 / 0.466 |
| | 5 | 1e-2 | 30.878 | 4.0 (8) | 837 (2144) | 0.607 / 0.462 |
| | 5 | 1e-3 | 30.793 | 4.0 (5) | 836 (1108) | 0.615 / 0.461 |
| | 5 | 1e-4 | 30.785 | 4.0 (5) | 851 (1255) | 0.616 / 0.461 |
| | 5 | 1e-6 | 30.784 | 4.1 (12) | 870 (3230) | 0.616 / 0.461 |
| perforated bar in void | 5 | 1e-1 | 30.903 | 3.8 (5) | 809 (1140) | 0.570 / 0.478 |
| | 5 | 1e-2 | 29.750 | 4.0 (7) | 905 (1668) | 0.661 / 0.501 |
| | 5 | 1e-3 | 29.658 | 4.1 (8) | 950 (2166) | 0.674 / 0.502 |
| | 5 | 1e-4 | 29.642 | 4.1 (7) | 947 (1895) | 0.675 / 0.466 |
| | 5 | 1e-6 | 29.640 | 4.1 (8) | 944 (2197) | 0.675 / 0.462 |
| bar, its own elements only | 2.5 | - | 30.683 | 5.7 (6) | 1629 (1800) | 0.495 |
| bar in void | 2.5 | 1e-1 | 31.497 | 5.5 (6) | 1571 (1792) | 0.315 / 0.409 |
| | 2.5 | 1e-2 | 30.773 | 5.5 (6) | 1586 (1800) | 0.476 / 0.363 |
| | 2.5 | 1e-3 | 30.692 | 5.5 (6) | 1594 (1800) | 0.493 / 0.356 |
| | 2.5 | 1e-4 | 30.684 | 5.6 (6) | 1602 (1800) | 0.495 / 0.355 |
| | 2.5 | 1e-6 | FAILED | | | step at t = 0.46 s not converged in 100 Newton passes |
| perforated bar in void | 2.5 | 1e-1 | 30.900 | 5.6 (6) | 1589 (1793) | 0.370 / 0.414 |
| | 2.5 | 1e-2 | 29.878 | 5.8 (7) | 1684 (2100) | 0.549 / 0.343 |
| | 2.5 | 1e-3 | 29.679 | 6.0 (7) | 1733 (2100) | 0.569 / 0.126 |
| | 2.5 | 1e-4 | 29.646 | 6.0 (7) | 1746 (2100) | 0.572 / 0.094 |
| | 2.5 | 1e-6 | 29.642 | 6.0 (7) | 1738 (2100) | 0.572 / 0.090 |

What it says:
- **Distance of the bar as a density field from the same elements meshed alone**, by a_min
  1e-1 / 1e-2 / 1e-3 / 1e-4: +0.842 / +0.094 / +0.009 / +0.001 at 5 mm, +0.814 / +0.090 /
  +0.009 / +0.001 at 2.5 mm. It goes as a_min and does not depend on the grid.
- **Distance from the conforming bar of step 5** (fTetWild, 2.5 mm, 30.599 +- 0.003): the
  regular grid itself reads 30.683, +0.084, before any void. So at a_min 1e-3 the density
  bar is +0.093 from the conforming bar, of which 0.084 is the mesh family and 0.009 the
  void. A density-model log det is comparable with another density-model log det on the
  same grid, not with step 5's table: one more reason step 9 judges the solid.
- **Reliability**: no inverted element anywhere, no stalled step, residual 1e-10 in every
  run that finished. a_min 1e-6 FAILED once (bar in void, 2.5 mm; it ran at 5 mm and on the
  perforated bar). **The smallest a_min at which every rollout and tangent ran is 1e-4.**
  Empty elements in the holes of the perforated bar are squeezed to det F 0.09 to 0.13 at
  2.5 mm for a_min <= 1e-3 (0.34 at 1e-2): nearly empty material next to loaded material
  deforms a lot, without inverting on these patterns.
- **Cost**: Newton passes and CG iterations barely move with a_min (CG +0 to +10%). At
  2.5 mm the CG count sits at the cap times the pass count (300 a pass; "max 1800" = 6
  passes at the cap), with and without void: that is the grid, not the density.
- **Choice for step 8: a_min = 1e-3** (0.009 from the limit on the bar, 0.037 on the
  perforated bar at 2.5 mm, a decade above the smallest reliable value). Grid sizes are 5
  and 2.5 mm only: 10 mm and 10/3 mm cannot put planes on both the bar's faces and the
  envelope's (the code refuses them).

**Also done for this step and step 8 (uncommitted until the suite is read):**
`information_gradient.log_det_shape_gradient` returns `factor_gradient` for a specimen
with factors (pull with `material=True`; mu, lam, the tangents' directions and, through
one vjp of the lumped masses, the mass); `density.design_gradient` and `volume_gradient`
take it to the design variables. Against central differences of log det along four
directions of the design, half-grey field: 10 steps 2.0e-7 to 4.1e-7; 100 steps 7.8e-10
to 4.1e-7. Cost at 5 mm, 100 steps: 35 s forward, 25 s reverse. The tangent with factors
against finite differences in the nominal moduli: 2.1e-6 (mu), 1.6e-5 (lam).
`tests/test_geometry_design_density.py` (8 tests) and the information-gradient,
sensitivities and specimen tests: 27 passed.

## Step 8: topology optimization (in progress)

- `geometry_design/topology.py` (new, uncommitted): merit = density-model log det minus the
  wrench-limit cost and the stretch cost of the elements more than half full; a step moves
  each design variable by at most `move` (0.1) along the gradient, a uniform shift found by
  bisection restores the bar's volume, a step that lowers the merit is refused and `move`
  halved; continuation beta = 1, 2, 4, 8, 16, 32 with 12 iterations a stage; a_min 1e-3,
  p = 3, filter radius 7.5 mm (1.5 spacings) on the 5 mm grid (2,592 design variables).
  Starts from the bar. At beta = 1 the bar's own field is 82% grey; at beta = 32, 0.9%.
- 8a (running since about 18:25 on 2026-12-22, linbox03, `~/t4logs/topology.log`): under the
  bar's best trajectory. Writes `assets/designs/t4_topology.npz` + `.json` there (and a
  `_partial` after each stage); copy them back. About a minute an evaluation.
- 8b (not written): alternation with the trajectory. Needs a trajectory problem on the
  density specimen with the stretch read on the full elements only (the safety measures of
  `safety.py` average over all elements, void included, and would read the void).
- Safety limits (nonlocal stretch, peel, shear) are NOT in the density merit: they are
  judged on the reconstructed solid in step 9, where a trajectory repair exists.

## Steps 9 and 10: the code, written ahead (uncommitted; the runs wait for step 8)

- `geometry_design/solid.py` (new): `reconstruct(mesh, rho)`: element densities to node
  values, trilinear onto a 1 mm grid whose nodes sit half a cell off every cutting plane,
  smoothed (1 mm), `(threshold - density) / |gradient|` as a first-order distance, the
  bar's own lateral distance in the mount zones blended in over 5 mm, intersected with the
  envelope and the two end planes; `marching_tetrahedra` (own code: scikit-image is not
  installed) gives a watertight surface; the threshold is bisected until the solid has the
  bar's volume to 0.1%. `SolidBackend` offers `realize` (fTetWild, end faces snapped and
  held) and `report` (connectivity by labelling the grid, thickness by the existing ray
  check, envelope, mounts), so `assess_design`, `repair` and `compare_shapes` take a solid
  like any design.
- Two things tried first and dropped: a binary mask with a distance transform (the volume
  then moves a voxel at a time and cannot be matched: the bar came out at 100.6%), and grid
  nodes on the cutting planes (zero-length edges, 8,876 open edges).
- Measured on test fields at the 5 mm grid: the bar's own field reconstructs at threshold
  0.442, volume 99.995%, 0 open edges, but NOT as the bar: its design zone bulges to
  +-10.58 mm with rounded edges (the nodal averaging and smoothing). The perforated bar:
  threshold 0.384, 99.94%. Mount surfaces differ from the bar's by 0.03 to 0.04 mm (the
  1 mm grid chamfers the sharp edges); the report counts a mount as unchanged within the
  mesher's own envelope (0.09 mm) and says so in the code. fTetWild's mesh of the solid
  holds 99.8% of the bar's volume.
- `designs.py`: `topology_solid(mode)` (`--topology-solid shape|joint`): reconstruct the
  saved field, then the existing `repair` on three fresh 1.8 mm meshes; saves
  `t4_topology[_joint]_solid.npz`. `saved_designs` then lists "topology, shape/joint" and
  **a control, "bar, reconstructed (control)"**: the bar's own field through the same
  reconstruction under the bar's best trajectory. Its distance from the bar is what
  reconstructing costs, to be read before any topology gain is believed.
- `designs.ablation()` / `--ablation`: the table from the saved comparison, with variable
  counts and cost; writes `docs/figures/thrust4_ablation.json`. Already runs on the five
  rows that exist.
- `tests/test_geometry_design_solid.py`: 6 passed (sphere closed and wound outward, volume
  within 1%; reconstructed bar and perforated bar closed, at the bar's volume, mounts and
  connectivity; a field cut in two reported as two pieces; the mesh held on the bar's
  faces; the table).
- To run when step 8's field exists: copy `t4_topology.*` back from linbox03, then
  `designs --topology-solid shape`, `designs --compare` (adds the new rows at 2.5 and
  1.8 mm), `designs --ablation`.
- First look at step 8a (linbox03, still running): at beta = 4 the density-model log det is
  about 32.8 against 30.77 at that stage's start, with 55% of the field grey. A grey field
  is exactly what cannot be made; nothing is claimed from it.

**Step 8a, first run (2026-12-22, 27 min, 76 evaluations; kept in the scratch folder as
`topology_first/`, superseded).** Density-model log det at the start of each stage, beta 1 /
2 / 4 / 8 / 16 / 32: 28.86 / 29.06 / 30.77 / 31.37 / 31.56 / 30.88; grey fraction 0.82 / 0.80 /
0.54 / 0.21 / 0.11 / 0.02. End: density-model log det 30.829, grey 2.8%, volume 1.0000,
merit non-decreasing within every stage. Against the bar as a density field on the same
grid and a_min (30.793): +0.04. Mid-run it read up to 32.8 with half the field grey: the
gain lived in the grey and went as the projection sharpened. The merit was still -58.9 at
the end (stretch cost): the stretch was being read over ALL full elements, mount zones
included, where the bar itself reads 1.55 on this grid against the 1.45 target. That is
not where any other backend reads it (`constraints.designable_tets`), so it was changed to
the designable part and the run repeated (`~/t4logs/topology2.log`). At beta = 1 the start
is unchanged (merit -1288, stretch 1.540): there the over-stretched elements are grey
ones inside the design zone, so the early stages are still spent on the stretch cost.

**Step 8a, the run that counts (stretch read on the designable part; 26.6 min, 73
evaluations, 32 steps taken; `assets/designs/t4_topology.npz` + `.json`, copied back).**
Density-model log det at the start of each stage, beta 1 / 2 / 4 / 8 / 16 / 32: 28.86 / 29.06
/ 30.77 / 31.09 / 30.88 / 30.85; grey 0.82 / 0.80 / 0.54 / 0.21 / 0.11 / 0.02. End:
**density-model log det 31.341** (the bar as a density field on this grid: 30.793, so
+0.55 IN THE DENSITY MODEL), grey fraction 2.0% (98% black-or-white), volume 1.0000,
wrench use 0.956, stretch of the full designable elements 1.380, merit non-decreasing
within every stage (the check of step 8, for the fixed-trajectory half).
What the field looks like: almost the bar. Per 5 mm slab the material area is 0.99 to 1.02
of the bar's section everywhere; the only elements that moved are between z = 50 and 65,
where a few leave one side and appear on another (extent 12.5 mm against 10, centroid
shifted by up to 0.4 mm). A change that small giving +0.55 in the density model is
suspicious: the 2% of grey elements may be doing it. Step 9 (running on linbox03:
`~/t4logs/solid_shape.log`, then `compare3.log`) is what decides, with the reconstructed
bar as the control.
- The move limit (0.1), 12 iterations a stage and the 7.5 mm filter on a 5 mm grid keep
  the design near its start. Nothing was tuned after seeing this; a longer or finer run is
  a different experiment, not attempted.

**Step 9, first attempt (superseded; log kept in the scratch folder as
`solid_shape_first.log`).** The solid of the 8a field, reconstructed with the first scheme
(elements averaged onto nodes, then trilinear, smoothed 1 mm), on three fresh 1.8 mm
meshes: scale 1.000: 30.521 +- 0.020, stretch 1.501 to 1.538; 0.980: 30.385 +- 0.021, 1.504
to 1.511; 0.960: 30.247 +- 0.017, 1.521 to 1.528. Below the conforming bar (30.63) at every
scale, and the stretch did not fall as the trajectory shrank. The solid was cut at the
SAME threshold as the bar's own field (0.442): it was the reconstructed bar with a small
protrusion, and the reconstructed bar is not the bar. The nodal averaging cut the bar's
edges back by half an element, the volume-matching threshold then pushed its faces out to
+-10.58 mm, and where that met the exact bar of the mount zones there was a shoulder: a
stress raiser made by the reconstruction, not by the design.
**The reconstruction was changed for that reason** (before any solid's number was used):
element densities sampled on the fine grid as they are (point in element), Gaussian
smoothing of 0.3 grid spacings (1.5 mm). The bar's own field now comes back with its faces
0.11 mm out (threshold 0.470; 2.5 mm smoothing: 0.29 mm; 1 mm: 0.06 mm). The topology
field is still cut at the bar's threshold, with a protrusion to 11.6 mm near z = 50 to 65.
Step 9 restarted on linbox03 with it (a stale copy of the first run survived a `pkill`
whose pattern matched nothing and shared the GPU for a few seconds; killed by PID).
- The local suite (alone-ish: another user's jobs held the GPU at 100% throughout, 1 h
  49 min): 307 passed, 5 skipped, the 9 known errors, the known legacy `test_gpu.py`
  failure, and `test_one_short_round_of_codesign...` TIMED OUT at its 30 min limit. Being
  rerun alone with the density and solid tests (`suite_7b.log`).

- The co-design test that timed out in the loaded suite passes alone: `test_geometry_design_
  codesign.py`, `..._solid.py`, `..._density.py` together 21 passed in 35 min (the GPU still
  shared with another user's jobs). So the suite stands at 307 passed + these, the 9 known
  errors and the known legacy `test_gpu.py` failure. Step 7 committed on that.

**Step 9, the solid of the 8a field with the reworked reconstruction (linbox03,
`~/t4logs/solid_shape.log`).** Threshold 0.470, volume 99.96% of the bar's, one piece,
thinnest feature at least 8 mm. On three fresh 1.8 mm meshes under the trajectory the
field was optimized under: 30.710 +- 0.042, one mesh with stretch 1.543 (over the limit);
with the trajectory shrunk to 0.980: **30.581 +- 0.029, inside every limit**
(`t4_topology_solid.npz`, on linbox03 until copied back). The density model read 31.341.
The fresh-mesh comparison with the reconstructed bar as control is running
(`~/t4logs/compare3.log`); its first control rows at 2.5 mm read 30.52, against 30.60 for
the conforming bar: the reconstruction itself costs about 0.08.

**Step 8b written and started (2026-12-22 22:10, locally, `runs/t4logs/topology_joint.log`,
PID 1027344).** `topology.joint` / `--joint`: from the 8a field and its trajectory, two
rounds of (trajectory by COBYQA on the density model of the field, 60 trajectories;
then the field under the new trajectory through beta = 16, 32). The trajectory problem
(`DensityTrajectoryProblem`) reads the wrench, speed, acceleration and the stretch of the
full designable elements against the same targets as the field's merit; the bonded-face
measures are left to the solid. Smoke test: it reproduces 8a's density-model log det
(31.340735724211 against 31.340735724231) and three more trajectories found 31.3417.
Writes `assets/designs/t4_topology_joint.npz`; then `designs --topology-solid joint`.
- `tests/test_geometry_design_topology.py`: two CPU tests pass; the CUDA test compares the
  two halves' scores and has NO tolerance yet (`TOLERANCE` undefined on purpose): run it
  once the GPU is free, read the printed differences, then set it.

**Step 11, README drafted ahead (uncommitted, at the user's request while the runs finish).**
`README.md`'s co-design section is replaced by "Information-optimal specimen design":
backends table, the rules every number obeys, the results table, what was shown with the
controls survived, what failed, what is not established, how to run. Five places are marked
`PENDING` (grep for it): the three topology/control rows, the topology paragraph, and the
demo command. The demo itself (`geometry_design/demo.py`) is NOT yet rewritten.

**Step 9, the fixed-trajectory design: the result (2026-12-22 23:37; record
`assets/designs/t4_comparison.json`, solid `assets/designs/t4_topology_solid.npz`, both
copied back from linbox03).** Fresh meshes, 5 at 2.5 mm and 3 at 1.8 mm, trajectory at
scale 0.980:

| | 2.5 mm | 1.8 mm |
|---|---|---|
| bar, conforming, its best trajectory | 30.598 +- 0.003 | 30.631 +- 0.001 |
| bar, reconstructed from its density field (control), same trajectory | 30.533 +- 0.015 | 30.509 +- 0.032 |
| topology solid (8a field), trajectory at 0.980 | 30.589 +- 0.040 | 30.620 +- 0.063, stretch 1.574 on 1 of 3 |
| the 8a field in the density model (NOT a performance) | 31.341 | |

- **The gain disappears.** Density model 31.341; the solid 30.59 / 30.62: a gap of 0.72 to
  0.75. Against the conforming bar the solid is -0.01 at both sizes (inside the noise);
  against its own control (the bar put through the same reconstruction) +0.06 / +0.11,
  one to two standard deviations.
- **The solid is marginal on the stretch limit.** The repair found scale 0.980 inside every
  limit on three 1.8 mm meshes; on three more fresh ones, one reads 1.574. So of six
  1.8 mm meshes at that scale one is outside. Not repaired further: a smaller trajectory
  only lowers a number that is already no better than the bar.
- **The reconstruction costs 0.07 / 0.12 by itself** (control against conforming bar): the
  reconstructed bar's faces sit 0.11 mm out and its edges are rounded by the 1.5 mm
  smoothing. Any density design has to beat that before it shows.
- The abandoned neural repair's saved design (`neural, joint_fine`): 30.520 / 30.514,
  stretch 1.523 on one 1.8 mm mesh. Recorded only.
- `designs --ablation` now has the "topology solid, fixed trajectory" row
  (`docs/figures/thrust4_ablation.json`).
- `tests/test_geometry_design_topology.py`'s CUDA test: differences measured first
  (log det 1.6e-11 and 6.0e-11 on two runs; wrench use 9e-13; stretch use 3e-12), then
  the tolerance set to 1e-8.
- Step 8b round 1 (local): density-model log det 31.341 -> 31.861 after the first
  trajectory phase and field stages. At beta = 32 design moves of 0.003 to 0.01 changed
  the density-model log det by 0.2 to 0.4 (elements flipping through the projection), so
  the density model is close to discontinuous there; its solid decides.
- Tests before the commit (linbox03, GPU alone): `test_geometry_design_topology.py`,
  `..._solid.py`, `..._density.py`, `..._designs.py`: 23 passed in 2 min 18 s. The full
  suite was read at step 7 and nothing outside these modules changed since.

**Step 8b, the joint run: done (2026-12-23 00:05, local GPU shared with another user,
110 min; `assets/designs/t4_topology_joint.npz` + `.json`, `runs/t4logs/topology_joint.log`).**
Two rounds from the 8a field. Density-model log det, labelled as such:
- round 1: trajectory 31.341 -> 31.612 (62 trajectories), field stages -> 31.861;
- round 2: trajectory 31.861 -> 32.344 (74 trajectories), field stages -> **32.260**.
End: grey fraction 2.0% (98% black-or-white), volume 1.0000, wrench use 0.970, stretch of
the full designable elements 1.376, merit non-decreasing within every stage (49 field
evaluations, 29 steps refused). Step 8's check is met for both halves.
What to make of it:
- The field barely moved: against the 8a field ONE element of 3,456 crosses 0.5 and the
  largest change of any density is 0.05. Whatever is real in the joint gain is the
  trajectory.
- The density model is not a smooth function of the field at beta = 32. In round 2, with
  the trajectory fixed, the same field read 30.98 at the start of the beta = 32 stage and
  32.26 after steps of 0.004 to 0.016 in the design variables, with refused trials at
  31.35 and 31.65 in between. Changes of over 1 in log det from density changes of a few
  hundredths in a handful of elements are not a property of any solid. The 2% of
  near-threshold elements carry the density model's gain.
- Step 9 for this design is running on linbox03 (`~/t4logs/step9j.sh`: `solid_joint.log`,
  then `compare4.log`). The solid: threshold 0.470, volume 99.96%, one piece, thinnest
  feature 8 mm.

**Step 9, the joint design's solid (2026-12-23 01:10; `t4_topology_joint_solid.npz`, record
in `t4_comparison.json`, both copied back).** Threshold 0.470, volume 99.96%, one piece,
feature at least 8 mm. The repair passed at full trajectory scale on its three 1.8 mm
meshes (30.790 +- 0.086). Fresh meshes then:

| | 2.5 mm (5) | 1.8 mm (3) |
|---|---|---|
| joint topology solid, trajectory at 1.000 | 30.747 +- 0.036, stretch over 1.5 on 2 of 5 (1.530, 1.505) | 30.851 +- 0.147, stretch over 1.5 on 3 of 3 (1.593, 1.598, 1.519) |
| the same field in the density model (NOT a performance) | 32.260 | |

- Gap to the density model: 1.41 to 1.51. Against the conforming bar: +0.15 / +0.22, but
  **outside the stretch limit** on 5 of 8 fresh meshes, so it is not a result. The repair's
  three meshes passed by chance (three meshes cannot certify a design that sits on a
  limit; the same thing happened to the fixed-trajectory solid, 1 of 6).
- Follow-up running on linbox03 (`~/t4logs/step9r.sh`: `solid_joint_repaired.log`, then
  `compare5.log`): the same solid with the trajectory shrunk further, from 0.96 in steps of
  0.96, until three fresh 1.8 mm meshes are inside every limit; saved as
  `t4_topology_joint_repaired_solid.npz`, compared as "topology, joint_repaired". NOTE: the
  repair's log prints the scale relative to its start, so its "1.000" is 0.96.
- `designs._field_seconds` now counts a joint field's cost with the field it started from
  (8a 26.6 min + 8b 110 min = 136.7 min).

**Step 11, the demo (uncommitted).** `geometry_design/demo.py` is new: every committed
design on fresh 2.5 mm quadratic meshes (two each by default), PASS/FAIL per control
(volume, mounts, geometry, rig, stretch, safety), then PASS/FAIL per claim. The Thrust 2
demo is kept as `demo_thrust2.py` (test renamed to `test_geometry_design_demo_thrust2.py`).
Smoke run (local, shared GPU, 11 min, 3 designs x 1 mesh): bar 30.598, FFD joint 31.464,
density shape solid 30.638, all controls PASS; matches the record (30.598 +- 0.003, 31.463
+- 0.005, 30.589 +- 0.040). It showed the first claim rule (lowest mesh above the other's
highest) calling 30.638 against 30.598 a win, which is inside the density solid's recorded
scatter. Rule changed: the margin must exceed twice the larger recorded sd of the two
designs at that mesh size; a test covers that case. Simulation-free tests: 3 passed (and
the Thrust 2 demo's 8).

**Step 9, the joint solid with its trajectory shrunk (2026-12-23 02:14;
`t4_topology_joint_repaired_solid.npz`, copied back).** The repair at scale 0.96 passed on
its three 1.8 mm meshes (30.491 +- 0.109). Fresh meshes:

| | 2.5 mm (5) | 1.8 mm (3) |
|---|---|---|
| joint topology solid, trajectory at 0.96 | 30.387 +- 0.017, stretch over 1.5 on 2 of 5 (1.587, 1.585; the others 1.42) | 30.456 +- 0.060, inside every limit (1.42, 1.48, 1.42) |

Below the conforming bar by 0.21 / 0.18 and still over the stretch limit on some meshes:
the stretch is bimodal (about 1.42 or about 1.59), a local feature of the reconstructed
surface that only some meshes resolve. No further shrinking: it only lowers a number
already under the bar. **Step 9 is finished, and its answer is negative for both density
designs**: the fixed-trajectory solid is level with the bar and marginal on the stretch
limit; the joint solid is over the limit at full scale and under the bar once shrunk.

## Step 10: the ablation (done)

`uv run python -m diff_mat_char.geometry_design.designs --ablation` ->
`docs/figures/thrust4_ablation.json`. Fresh meshes, 5 at 2.5 mm, 3 at 1.8 mm; gain against
the bar under its best trajectory; cost in minutes of optimization (for density designs
the field, its starting field and the solid's repair).

| design | variables | cost, min | 2.5 mm | inside | 1.8 mm | inside |
|---|---|---|---|---|---|---|
| bar, Thrust 1's trajectory | - | - | 28.433 +- 0.007 (-2.17) | yes | 28.426 +- 0.051 (-2.21) | yes |
| bar, its best trajectory | - | 127 | 30.598 +- 0.003 | yes | 30.631 +- 0.001 | yes |
| bar, reconstructed (control) | - | - | 30.533 +- 0.015 (-0.07) | yes | 30.509 +- 0.032 (-0.12) | yes |
| spline sections, joint | 40 | 215 | 31.252 +- 0.007 (+0.65) | yes | 31.273 +- 0.013 (+0.64) | NO (stretch 1.511, 1 of 7) |
| free-form deformation, joint | 288 | 226 | 31.463 +- 0.005 (+0.86) | yes | 31.531 +- 0.077 (+0.90) | yes |
| neural SDF, joint (abandoned) | 2273 | 194 | 31.933 +- 0.033 (+1.33) | yes | 32.397 +- 0.413 | NO (stretch 2.0 to 2.4, Fy) |
| topology solid, fixed trajectory | 2592 | 77 | 30.589 +- 0.040 (-0.01) | yes | 30.620 +- 0.063 (-0.01) | NO (stretch 1.574, 1 of 6) |
| topology solid, joint | 2592 | 161 | 30.747 +- 0.036 (+0.15) | NO (2 of 5) | 30.851 +- 0.147 (+0.22) | NO (3 of 3) |
| topology solid, joint, trajectory at 0.96 | 2592 | 161 | 30.387 +- 0.017 (-0.21) | NO (2 of 5) | 30.456 +- 0.060 (-0.18) | yes |

**Which representation gives the most information per unit of complexity.** Spline
sections: 40 variables for +0.64 joint (+0.37 as a shape). FFD: 288 for +0.90 (+0.37 as a
shape); its extra 248 variables buy nothing for the shape alone and 0.21 to 0.26 jointly,
plus margin on the stretch limit (1.46 to 1.47) that the sections design lacks, so FFD
joint is the best validated design. Neural SDF: 2,273 weights buy +0.3 over both as a
shape and nothing usable jointly. Density: 2,592 variables buy nothing as a solid.
**Inside the noise:** sections against FFD as shapes (30.989 +- 0.012 / 30.992 +- 0.007);
the fixed-trajectory topology solid against the bar (-0.01 with sd 0.04 to 0.06).
Fixes made while producing the table: a topology solid's cost now includes its field and
that field's start (`designs._field_seconds`); violation labels are deduplicated.

**Step 11 so far.** README: no `PENDING` left; topology rows and paragraph, "Which
representation earns its place", and three additions to "Still not established" (the
density negative is for this formulation only; a few meshes do not certify a design on a
pointwise limit). `animate.py` imports the Thrust 2 demo as `demo_thrust2`.
Still owed: the tests read, the commit, the clean-checkout run of the demo, and the
animation of the topology solid (the user's "Animate when finalized").
- Tests before the commit (linbox03, GPU alone): demo, demo_thrust2, designs, topology,
  solid, density: 33 passed, 1 failed (`test_the_ablation_table_reads_the_saved_comparison`:
  my relabelling had dropped the violation's value, which the test requires). Fixed by
  showing each kind of violation once with its largest value (`designs._worst`), the test
  untouched; rerun of demo, demo_thrust2, designs, solid: 23 passed. Topology and density
  (11) passed in the first run and were not changed after it.
- This commit holds steps 8b, 9, 10 and the demo and README of step 11, because step 11's
  check (a clean checkout) needs them pushed. Step 11 is NOT finished until that check runs.

## Step 11: demo, README and the record (check run; see the rerun below)

**The clean-checkout run (2026-12-23 02:25 to 03:35).** Fresh clone of
`thrust4-representations` at `c09c67d` in the scratch folder, then exactly the README:
`git submodule update --init`, `uv sync --extra cuda`, `uv run python -m
diff_vbd.solver.newton_mk.build` (built 7 libraries), `uv run python -m
diff_mat_char.geometry_design.demo`. Exit 0, 68 min (GPU shared with another user's job at
100%), 9 designs x 2 fresh 2.5 mm meshes, wrote `runs/geometry_design_demo/
geometry_design_demo.json`. Means (low to high), all six controls PASS unless said:
bar T1 28.433 (28.426 to 28.441); bar best 30.606 (30.597 to 30.614); sections joint
31.249, stretch FAIL on one mesh (1.502); FFD joint 31.457 (31.449 to 31.465); neural
joint 31.951; reconstructed bar 30.522; density shape solid 30.573; density joint solid
30.756 (30.714 to 30.797); density joint shrunk 30.364. Every mean is within its recorded
scatter of `t4_comparison.json`.
- **What the run showed wrong in the demo's claims, and the fix.** With the rule as
  committed in `c09c67d`, "the density design's solid beats the bar (joint)" and "the joint
  design beats the bar (neural)" printed PASS: both designs passed every control on these
  two 2.5 mm meshes, though the comparison has them outside the stretch limit (5 of 8
  meshes; all three 1.8 mm meshes). Rule changed: a design must also be inside every limit
  on every mesh of the committed comparison, at both sizes, to win a claim; the summary
  says "(outside a limit on record)". Tested without simulation; rerun in the clean
  checkout on the designs concerned (below).
- README: sections joint noted as over the stretch limit on one 2.5 mm mesh too (this
  run); demo time stated as half an hour to an hour.

**Step 11's check, rerun after the fix (clean checkout at `278d69b`, 03:39 to 04:12, exit
0, 33 min, five designs x 2 meshes).** bar best 30.596 (30.591 to 30.601); sections joint
31.247; FFD joint 31.461 (31.461 to 31.462); neural joint 32.038 (31.941 to 32.135);
density joint solid 30.719, stretch FAIL on one mesh. Claims: FFD joint beats the bar PASS;
sections joint FAIL (outside a limit on record); neural joint FAIL (outside a limit on
record); density joint solid FAIL (fails a control, outside a limit on record). These are
the README's statements. **Step 11 is finished**: the demo runs end to end from a clean
checkout following the README, and its verdicts agree with what the README claims.
- Found while starting the last animation: the README's `animate --thrust4` line named an
  output folder the command does not default to; it now passes `--out`.
- Step 10b (the user's "Animate when finalized"): `animate --thrust4 --designs
  topology_shape topology_joint` running locally (`runs/t4logs/animate_topology.log`).

**Step 10b, animations of the density designs' solids (done 2026-12-23 04:55).**
`runs/thrust4_animations/topology_shape.mp4` and `topology_joint.mp4` (git-ignored, like
the others), 101 frames each, about 20 min a video; peak wrench 13.8 N / 584 N mm and
14.4 N / 564 N mm. One frame of the joint one looked at: the solid in frame, bending, with
the shoulders where the reconstructed section meets the exact mounting zones visible.

## Thrust 4: every step finished (2026-12-23)

Steps 0 to 11 are done and pushed on `thrust4-representations`; diff-vbd is at `37c693b`
on `experiment-design`. The loop is stopped. What stands:
- Best validated design: FFD joint, 31.463 +- 0.005 (2.5 mm) / 31.531 +- 0.077 (1.8 mm),
  +0.86 / +0.90 over the bar under its best trajectory, inside every limit.
- Shapes alone beat the bar at equal volume for all three shape backends (+0.37, +0.37,
  +0.66 at 1.8 mm). Spline sections joint +0.64 but on the stretch limit. Neural joint
  fails at 1.8 mm (route abandoned by the user). Density designs gain nothing as solids.
- Open for the user: the assumptions listed under "Assumptions for the user to confirm"
  (averaging radius, stretch and traction limits, feature size, noise model, the density
  choices); the deferred checks (noise and material sensitivity, model form,
  expressivity); linbox02 rejected the password given; a missing megakernel library fails
  quietly as "no simulated trajectory was inside the limits" instead of raising (seen on
  linbox03's first launch, not fixed).
