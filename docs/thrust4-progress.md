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
| 1 | Representation-independent optimizer; neural SDF behind the interface | next |
| 2 | Equal volume and equal safety for every backend (nonlocal stretch, interface measure, check resolutions) | |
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

## Step 0: Thrust 3's step 4 closed out (done)

Details, numbers and tests are in `docs/thrust3-progress.md` ("Step 4" and "Hand-over to
Thrust 4"). Check: a step that helps only the optimization mesh is not retained (test);
retained validation log det 28.423, 29.025, 29.223, 29.298 on a short run; about 88 s
added per accepted step. Suite: 230 passed, 5 skipped, the 9 known errors. Pushed on
`thrust3-objective`; `thrust4-representations` cut from `3711863`.
