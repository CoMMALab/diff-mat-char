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
| 2 | Equal volume and equal safety for every backend (nonlocal stretch, interface measure, check resolutions) | next |
| 3 | Parametric backend: spline cross-sections a(z), b(z), cx(z), cy(z), psi(z) | |
| 4 | Free-form-deformation backend | |
| 5 | Shape designs on the trustworthy objective, three backends, equal volume | |
| 6 | Density in the solver: per-element factor on energy and mass, with derivatives | |
| 7 | The density design problem; what low density does to the solver | |
| 8 | Topology optimization (fixed trajectory, then joint) | |
| 9 | Reconstruct the solid and judge it | |
| 10 | The ablation table | |
| 11 | Demo, README and the record | |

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
- Thrust 3 continued past the non-convergence of log det at nu = 0.49 because the design
  Poisson ratio is 0.45, where it converged. The user may overrule this.

## What the next iteration must know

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
