# Thrust 1 progress: information-optimal experiment design

The working record for the `/loop` that builds the demonstration. Read this first every
iteration. Maths: `thrust1.md` (repo root, untracked). Solver: `external/diff-vbd`, branch
`experiment-design`. This repo: branch `revamp/diff-vbd`.

## Status

| # | Step | State |
|---|------|-------|
| 1 | Assets and mesh | **done** (`d0b98aa`, diff-vbd `4d76b32`) |
| 2 | Legacy comparison (Schumacher strip vs hex baselines) | **done** (`9d1ee83`) |
| 3 | Six-DoF boundary motion (`trajectory.py`) | **done** (`9fdc0e4`) |
| 4 | Six-axis wrench (`observations.py`) | **done** (`3b71637`) |
| 5 | Sensitivities by finite differences | **done** (`555566a`) |
| 6 | Fisher information and recovery | **done** (`839eb64`) |
| 7 | `tangent_step` in diff-vbd | **done** (`f891244`, diff-vbd `44c9045`) |
| 8 | Trajectory optimization | **done** (`d93f329`) |
| 9 | Demo script and figure | **done** (`d726beb`) |

**All nine steps are done.** The demonstration is
`uv run python -m diff_mat_char.experiment_design.demo`; its committed output is in
`docs/figures`.

## Open questions for the user

These do not block anything; each changes numbers, not the method.

1. **Sensor noise.** The covariance is a placeholder (one Mini40 resolution step per axis).
   `ati_mini40_driver/scripts/noise_floor.py` on the rig gives the real one; put it in
   `observations.MINI40_SI_40_2` (or pass a `SensorNoise`) and rerun `optimize` and `demo`.
2. **Motion limits.** `optimize.RIG_LIMITS` uses the rig config's `contact` limits (0.02 m/s,
   0.05 m/s^2). The config has no angular limits; rotations are boxed at 0.5 rad (bending)
   and 0.8 rad (twist), and the optimized design touches the bending bound.
3. **Rig orientation.** Gravity is taken along -z (bar upright, moving fixture on top).
4. **diff-vbd `test_static` bit-identity test** fails on this GPU (passes on CPU). Not
   changed here.
5. **Fixture plate.** Only the specimen's wrench is modelled; on hardware the plate between
   sensor and specimen has to be compensated.


## What the next iteration must know

- Run GPU code with `uv run`; tests for this work are `tests/test_experiment_design_*.py`
  (the other files under `tests/` are legacy and broken: they import a `fit_model` that no
  longer exists).
- `experiment_design.rollout.roll_out(specimen, moving_positions)` is the stepping loop. It
  sets the driven face each step through `carry.fixed_targets`, with the discrete boundary
  velocity `(b_k - b_{k-1}) / h`. Steps 3 and 4 build on it.
- `specimen.load_beam(size)` defaults to the 1.6 mm mesh. `moving_center` is `(0, 0, 80)`.
  Gravity defaults to `(0, 0, -9810)` mm/s^2 (bar upright, moving fixture on top); this
  orientation is an assumption, not something the user stated.
- diff-vbd pushes need SSH. The submodule's push URL is set locally to
  `git@github.com:vindou/diff-vbd.git`; fetch stays HTTPS. A fresh clone needs the same
  `git remote set-url --push`.
- **Stop tolerance.** `rollout.default_solver()` sets `stop_absolute = 1e-10`. `newton_mk`'s
  own stop test is `stop_ratio` times the residual at the step's start position; for a
  boundary-driven step starting at equilibrium that reference is round-off (1e-16), so the
  threshold is unreachable, every step runs to the rounding floor, and on the 0.35 mm strip
  the first step ran out of its 100 Newton passes. With the absolute tolerance the beam's
  reaction force is unchanged to 1e-13 relative and a step takes 3.4 passes instead of 5.2.
  **For step 7:** `gradient.step_is_trusted` uses the same start residual, so it will refuse
  these steps. `tangent_step` needs a trust test that works for prescribed-motion steps
  (for example against the residual at the first iterate, `report.guess_residual`).
- **For step 9:** the design to demonstrate is `assets/designs/beam_d_optimal.json` (keys
  `axial pull`, `pull with twist`, `optimized`; `optimize.load_controls` reads it). Setup:
  5 mm beam, dt = 0.02 s, duration 2 s (100 steps), `optimize.DesignProblem`. One evaluation
  is 2.4 s; a Monte Carlo recovery is one or two plain rollouts (about 1 s each here), so 300
  recoveries per trajectory is about 10 minutes and three trajectories about half an hour:
  run it in the background. matplotlib is already a dependency.
- **Motion limits are an assumption.** `optimize.RIG_LIMITS` uses the rig config's `contact`
  limits (0.02 m/s, 0.05 m/s^2), on the reading that the sensor is in the load path with a
  specimen attached; the free-space limits are 2 m/s and 2 m/s^2. The config has no angular
  limits, so rotations are bounded only in size (0.5 rad bending, 0.8 rad twist). The user
  has been told and has not confirmed.
- **Do not chain a commit after a piped test command.** `pytest ... | tail -1 && git commit`
  commits whatever the tests did, because the pipe's status is `tail`'s. Step 7 was committed
  and pushed that way on a run with one failure. Run the tests, read the result, then commit
  in a separate command.
- **Residual floor (`1a25180`).** `rollout.RESIDUAL_FLOOR = 1e-7` N RMS: `roll_out` raises if a
  step ends above it. The solver reports steps that leave through its stall exit as converged
  with residuals up to about 1e-8 (22 stalled steps in 480, worst 1.5e-9; 18 in 600, worst
  1.1e-8). With `stall_passes=0` the same steps run out of their 100 passes at 2e-10 to 1e-8,
  so the floor is the solver's, not the exit's. Any tolerance on a rollout quantity tighter
  than about 1e-6 N is at risk of failing intermittently.
- **Solver noise floor.** `rollout.default_solver()` now also sets `stop_ratio = 1e-9` (the
  solver default is 1e-6). The free residual does not go below about 1e-10 on these problems
  (the line search works on energy values), and two runs of the same rollout differ by about
  1e-9 relative in the wrench. Nothing downstream can be more reproducible than that.
- **Accuracy of the finite-difference reference: about 1e-4.** For step 7, do not expect
  `tangent_step` to match it better than that; `tangent_step` should be the more accurate of
  the two. A sharper test that needs no finite difference: in a static, gravity-free run
  `S . beta = w` (Euler's identity, since the energy is linear in the moduli).
- `lam` is weakly observed: in noise units the largest `lam` sensitivity is 15 against 1826
  for `mu` on the test trajectory (5 mm beam). Expect step 6's information matrix to be
  strongly anisotropic and the D-optimal design to be mostly about `lam`.
- **Use `sensitivities.tangent_sensitivities`** (now the default in `estimate.WrenchModel`).
  One linearized rollout on the 5 mm beam, 60 steps: 1.8 s (a plain rollout 0.9 s, finite
  differences 5.3 s). It is repeatable to 1e-9, where finite differences are good to 1e-4.
- **Trust ratio.** `sensitivities.TANGENT_TRUST_RATIO = 1e-4` is passed to diff-vbd's
  `linearize_step` (whose default is 1e-6). Measured over rollouts: 0 to 6 steps in 200 leave
  the Newton loop through the stall exit and end between 1e-6 and 8e-6 of their reference
  residual; none above 1e-5. At the default, whole rollouts were refused at random.
- **Costs to plan steps 7 to 9 around** (5 mm beam, 60 steps): one rollout about 0.5 s; one
  finite-difference linearization (five rollouts) about 2.5 s; one Monte Carlo recovery about
  1.5 s; 400 recoveries 10 minutes. On the 1.6 mm mesh a step costs roughly 2 to 3 times
  more. The slow Monte Carlo test (`-m slow`) takes 4 minutes.
- `estimate.WrenchModel(specimen, spline, sensitivity_function=...)` is the seam for step 7:
  pass the tangent-based sensitivity function there and the estimator, the information matrix
  and the Monte Carlo use it unchanged.
- **Shared GPU.** The user runs other jobs on the card (seen: `drop_gpu.py`). JAX's default
  preallocation then fails with an out-of-memory inside a kernel. `tests/conftest.py` sets
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`; for scripts, prefix the command with it.
- **Torque units.** Wrenches are `(Fx, Fy, Fz, Tx, Ty, Tz)` in N and N*mm (the unit system's
  own). The limits and sensor specs are quoted in N*m: 1 N*m = 1000 N*mm.
- **Fixture not modelled.** Only the specimen's wrench is computed. A real sensor also
  carries the fixture plate, whose weight and inertia vary with pose; measured data needs
  that compensated. This matters for hardware, not for the simulated demonstration.
- Tests marked `cuda` are skipped automatically without a GPU (`tests/conftest.py`).
- One diff-vbd test fails on this GPU and is not ours:
  `test_static.py::test_material_object_and_lame_floats_are_the_same_default_material`
  asserts bit-identical positions and gets a 1.3e-12 relative difference. Upstream CI runs
  on CPU. The user has been told; no decision yet on fixing it.

## Step 1: assets and mesh (done)

- CAD moved to `assets/beam/` and `assets/schumacher/`. Meshes and selector STLs are
  generated by `uv run python -m diff_mat_char.experiment_design.meshing` (gmsh, new `mesh`
  extra) and committed for sizes 5, 2.5 and 1.6 mm.
- diff-vbd fix (`4d76b32`): its Gmsh parser failed on files written by Gmsh, which puts a
  newline before `$EndElements`. It now stops at the declared element count.
- Check, selectors: on all three meshes the two selectors pick exactly the vertices on
  z = 0 and z = 80.
- Check, pull: 5 mm axial pull over 5 s (cosine ramp, dt = 0.01 s, 500 steps) plus a 0.5 s
  hold, gravity off. Every step converged. Axial force against the uniaxial-stress
  stable-NH prediction (31.053 N):

  | Mesh size (mm) | Vertices | Force (N) | Above uniaxial | ms/step |
  |---|---|---|---|---|
  | 5 | 450 | 33.775 | 8.77% | 11 |
  | 2.5 | 2257 | 32.872 | 5.86% | 16 |
  | 1.6 | 7081 | 32.594 | 4.96% | 28 |
  | 1.25 | 13668 | 32.490 | 4.63% | 45 |

  The check (within 5%) passes on 1.6 mm and finer, and fails on 2.5 and 5 mm. 1.6 mm
  passes by a hair, so it is the default mesh.
- Reading of the numbers: extrapolating the sequence gives a converged offset of roughly
  3.7%, which is the real stiffening from the bonded ends. So the uniaxial prediction is
  an idealization the bar never reaches, and the discretization error (mostly tet locking
  at nu = 0.45) is about 5% at 5 mm, 2% at 2.5 mm, 1.3% at 1.6 mm and 0.9% at 1.25 mm.
- Tests: `tests/test_experiment_design_specimen.py` (4 pass; the pull needs the GPU).

## Step 2: legacy comparison (done)

- `uv run python -m diff_mat_char.experiment_design.legacy_comparison` meshes the 80 x 20 x 2
  mm strip (element faces on the bond lines x = +-30, bonded ends held as in the legacy
  engine), pulls it quasi-statically through `newton_mk` (dt = 1 s, 3 substeps per sample) at
  the 20 legacy displacements, and writes `tests/baselines/tet_vs_legacy.json`. Meshes for 2
  and 1 mm are committed; 0.5 and 0.35 mm are regenerated on demand (git-ignored).
- Two differences are mixed in the raw comparison: the element, and the energy. The legacy
  Neo-Hookean is `mu/2 (I1 - 3 - 2 ln J) + lam/2 (ln J)^2`; diff-vbd's is the stable
  Neo-Hookean. In uniaxial stress at the gauge stretch the stable form is stiffer by 0.08%
  at 1.4 mm, 1.74% at 15.3 mm and 4.20% at 27.8 mm (46% strain).
- Force error against the legacy NH curves, at the first / middle / last displacement:

  | Tet size (mm) | Vertices | vs q1_64x16x2 | vs q2_16x4x1 |
  |---|---|---|---|
  | 2 | 1,198 | +1.25 / +3.12 / +5.76% | +0.83 / +2.73 / +5.35% |
  | 1 | 5,138 | +0.06 / +1.89 / +4.46% | -0.35 / +1.50 / +4.05% |
  | 0.5 | 28,154 | -0.42 / +1.41 / +3.96% | -0.83 / +1.03 / +3.55% |
  | 0.35 | 69,197 | -0.62 / +1.21 / +3.74% | -1.03 / +0.83 / +3.33% |

- With the energy ratio divided out, the largest error against q2_16x4x1 over all 20
  samples is 1.10% (2 mm), 0.43% (1 mm), 0.91% (0.5 mm), 1.11% (0.35 mm).
- Tet locking: the tet force falls under refinement by 1.2% (2 -> 1 mm), 0.49% (1 -> 0.5)
  and 0.20% (0.5 -> 0.35), the same at small and large strain. Extrapolating, the 2 mm mesh
  is about 2.3% too stiff, 1 mm about 1.1%, 0.5 mm about 0.6%, 0.35 mm about 0.4%.
- Conclusion: locking at nu = 0.45 is real but modest on this strip, of the same size as
  the legacy meshes' own error (its two reference curves differ from each other by 0.4%,
  and the converged tets land about 1% below them once the energy is accounted for). The
  dominant difference from the legacy results is the energy. Legacy fitted parameters
  therefore do not transfer exactly: refitting with the stable form would give a slightly
  lower modulus.
- Tests: `tests/test_experiment_design_legacy.py` (2 pass; the sweep needs the GPU).

## Step 3: six-DoF boundary motion (done)

- `experiment_design/trajectory.py`:
  - a pose is `(translation mm, rotation vector rad)`; a driven point `X` goes to
    `c0 + translation + exp([rotation]x)(X - c0)` with `c0 = specimen.moving_center`;
  - `rotation_matrix` (Rodrigues, smooth at zero), `rigid_targets(poses, rest_points, center)`;
  - `PoseSpline(control (n, 6), duration)`: uniform cubic B-spline, padded so it starts at
    the zero pose with zero velocity and acceleration and ends at the last control point at
    rest. It stays inside the convex hull of the control points, so bounds on control points
    are bounds on the pose (useful for step 8). `spline.targets(rest_points, center, dt)`
    gives the `(K, M, 3)` array `rollout.roll_out` takes.
  - All JAX: differentiable in the control points (needed later for the mixed adjoint).
- Check: on the 5 mm beam, a 0.6 s combined translation and rotation (up to 3 mm and 0.35
  rad), 60 steps. Driven vertices match an independent NumPy statement of the rigid transform
  to 1e-12 at every step, their velocity is `(b_k - b_{k-1}) / h` to 1e-10, the base does not
  move, and every step converged.
- Tests: `tests/test_experiment_design_trajectory.py` (4 pass; one needs the GPU).

## Step 4: six-axis wrench (done)

- `experiment_design/observations.py`:
  - `body_reactions(specimen, run)`: per-step constraint reactions on the body from
    `reaction_forces(..., inertial_target=x_{k-1} + h v_{k-1} + h^2 g)`;
  - `sensor_wrenches(specimen, run, poses)`: the wrench the specimen exerts on the moving
    fixture (negative of the reactions there), about `moving_center + translation_k`,
    rotated into the fixture's frame;
  - `measure(specimen, spline)`: rollout plus wrenches in one call, returning
    `Measurement(times, poses, wrenches, run)`. Steps 5 and 6 should use this;
  - `SensorNoise(sigma)` with `.covariance`, `.precision`, `.sample`; `MINI40_SI_40_2` is the
    placeholder (0.01, 0.01, 0.02 N; 0.25 N*mm per torque axis).
- Check, momentum balance: 5 mm beam, dt = 2 ms, a 0.12 s six-DoF motion under gravity
  (60 steps, all converged). The elastic forces are internal, so the reactions at the two
  ends must equal `sum m (a - g)` and their moments `sum x cross m (a - g)`, with `a` the
  discrete acceleration. Measured: force balance error 1.7e-8 N on 0.39 N, moment balance
  error 3.7e-7 on 4.8 N*mm; reactions at free vertices at most 9e-9 N. Inertia is visible
  in this run (momentum rate up to 0.091 N against a weight of 0.336 N).
- Check, sensor frame: rotating the sensor-frame wrench back gives the world wrench to
  1e-12.
- Check, statics: at rest under gravity the two ends carry exactly the weight (0.3359 N),
  about half each, pushing down on the fixture; a held 4 mm stretch pulls the fixture
  towards the base (Fz < -20 N).
- Tests: `tests/test_experiment_design_observations.py` (5 pass; three need the GPU).
- **Correction (`1a25180`).** The balance figures above came from one run. The test built on them
  (free-vertex leftover under 1e-7 of 0.39 N) failed about one run in five, with a leftover of
  6.7e-8 N on one vertex, and went unnoticed until step 7. The test now checks (a) the balance
  over all vertices as an exact identity, to round-off; (b) the free-vertex leftover against
  `rollout.RESIDUAL_FLOOR`; (c) that the two ends are off by no more than that leftover, and
  by less than 1e-5 of the force. Passed six runs in a row, and the whole suite three in a row.

## Step 5: sensitivities by finite differences (done)

- `experiment_design/sensitivities.py`: `finite_difference_sensitivities(specimen, spline)`
  returns `Sensitivities(wrenches (K, 6), jacobian (K, 6, 2), parameters (2,))`, columns
  `d/d mu` and `d/d lam`, from central differences of whole rollouts (five rollouts in all).
  Default relative step 3e-3.
- Check: 5 mm beam, dt = 2 ms, 0.12 s six-DoF motion under gravity (60 steps). Change of the
  sensitivities between successive relative steps, measured twice:

  | Steps | Noise-weighted, per parameter | Entrywise, own scale |
  |---|---|---|
  | 1e-1 -> 3e-2 | 4e-3 | 4e-3 |
  | 3e-2 -> 1e-2 | 4e-4 | 4e-4 |
  | 1e-2 -> 3e-3 | 4e-5 | 4e-5 to 6e-5 |
  | 3e-3 -> 1e-3 | 2e-5 to 3e-5 | 8e-5 to 1e-4 |
  | 1e-3 -> 3e-4 | 6e-4 | 1e-3 |
  | 3e-4 -> 1e-4 | 6e-4 to 7e-4 | 1e-3 to 2e-3 |

  Converged over the decade 1e-2 .. 1e-3. Above it the truncation error falls by about 9x
  per 3x in the step, as a central difference should. Below it solver noise dominates.
  The log-determinant of the resulting information matrix is stable to 1e-5 over the whole
  range 3e-2 .. 3e-5 (25.38667).
- What it took: with the solver's default `stop_ratio` of 1e-6, repeat runs differed by 1e-8
  and there was no clean decade. Tightening to 1e-9 gave it. Tighter still (1e-11, 1e-12,
  double-precision PCG) did not help: the residual stalls near 1e-10.
- Not understood: below 1e-3 the disagreement stays near 6e-4 instead of growing as 1/step,
  which is not what independent noise would do. It does not affect the chosen step.
- Check, Euler identity: static (dt = 1 s), gravity off, `S . beta = w` to 6.3e-6 of the
  largest wrench component.
- Tests: `tests/test_experiment_design_sensitivities.py` (2 pass, both need the GPU; run
  twice, passed twice).

## Step 6: Fisher information and recovery (done)

- `experiment_design/information.py`: `fisher_information(jacobian, noise)`, `log_det`,
  `cramer_rao_bound`, `standard_errors`.
- `experiment_design/estimate.py`: `WrenchModel` (forward model plus linearization),
  `estimate_parameters` (weighted Gauss-Newton; stops when an update is below 1e-3
  Cramer-Rao standard errors; `refresh_jacobian=False` keeps the first Jacobian so later
  iterations cost one rollout), `monte_carlo`.
- Test trajectory: 5 mm beam, dt = 2 ms, 0.12 s six-DoF motion under gravity, 60 steps,
  placeholder Mini40 noise.
- Check, positive semidefinite: symmetric to the last bit and non-negative eigenvalues on
  random sensitivities; on the real trajectory the eigenvalues are 1.18e3 and 9.00e7
  (log det 25.3867).
- Cramer-Rao bound there: standard error 2.99e-4 MPa on mu (0.066%) and 2.91e-2 MPa on lam
  (0.72%), correlation -0.936.
- Check, noise-free recovery: from mu 20% high and lam 30% low, four Gauss-Newton iterations
  reach the truth to 3e-8 standard errors.
- Check, Monte Carlo against the bound (start at the truth, frozen Jacobian):

  | Samples | Variance / bound (mu, lam) | Sampling error | Correlation | Mean chi-square (2 expected) |
  |---|---|---|---|---|
  | 100 | 0.963, 0.926 | 0.142 | -0.924 | 2.07 |
  | 200 | 0.965, 0.938 | 0.100 | -0.936 | 1.90 |
  | 400 | 1.053, 1.023 | 0.071 | -0.936 | 2.08 |

  The mean error is within 1.7 standard errors of the mean in every row. Keeping the first
  Jacobian changes an estimate by under 1% of a standard error against full Gauss-Newton.
  (A 40-sample pilot gave a ratio of 1.42, which was sampling luck at an uncertainty of 0.23.)
- Tests: `tests/test_experiment_design_information.py` (6 pass: 4 on CPU, 2 on the GPU, one
  of them the slow 150-sample Monte Carlo).

## Step 7: `tangent_step` in diff-vbd (done)

- diff-vbd `44c9045` on `experiment-design`:
  - `NewtonMkSolver.step(..., prescribed_position=, prescribed_velocity=)`: explicit Dirichlet
    targets for one step (velocity defaults to the discrete one).
  - `newton_mk/linearization.py`: `make_linearize(options)` and `solve(lin, rhs, ...)`, split
    out of `gradient.py`; the adjoint uses them. `solve` undoes `pcg_bsr`'s sign.
  - `newton_mk/tangent.py`: `linearize_step(solver, problem, state, result)` returns a
    `StepLinearization`; `.tangent(d_mu=, d_lam=, d_previous_position=, d_previous_velocity=,
    d_prescribed_position=, d_prescribed_velocity=)` returns `StepTangent(position, velocity,
    reaction, cg_iterations, bad_curvature)`. `tangent_step` is the one-call form.
    `step_is_resolved(report, ratio, absolute)` is the trust test: it compares with the larger
    of the start residual and the first iterate's, so it works for boundary-driven steps.
  - README section on driving a boundary and the forward derivative.
- This repo: `rollout.roll_out` sets the boundary through the new arguments and takes an
  `observer`; `observations.to_sensor_frame` is the linear map from reactions to readings;
  `sensitivities.tangent_sensitivities` propagates `(d position, d velocity)` per parameter
  along the rollout and maps `d reaction` to the wrench sensitivity.
- Check, in diff-vbd (`tests/test_newton_mk.py`, `TangentTests` and `BoundaryDrivenTests`):
  - tangent against the adjoint, `<w, dx> = <dL/dtheta, dtheta>`, no finite difference:
    8.7e-13 (mu), 4.7e-13 (lam), 8.0e-11 (previous position), 7.5e-13 (previous velocity);
  - tangent against finite differences of the whole state, contact scene: 1.4e-9 (mu), 2.9e-9
    (lam), 4.4e-8 (previous position), 2.8e-10 (previous velocity);
  - beam with a moved clamp, second step of a motion: position, velocity and clamp reaction
    against finite differences, 1.8e-10 to 3.1e-10 (boundary direction), 5.8e-9 (mu), 1.1e-8
    (lam);
  - explicit targets give the same step as the carry route, to 1e-11.
- Check, wrench sensitivities against step 5 (5 mm beam, dt = 2 ms, 60 steps, gravity on):
  1.1e-5 entrywise and 4.1e-6 noise-weighted; static and gravity-free, 9.9e-6 and 4.9e-6.
  Both inside the reference's 1e-4 accuracy. Same wrenches to 1e-9. Log det of the
  information matrix 25.386667 against 25.386668.
- Check, Euler identity with no finite difference: `S . beta = w` to 1.1e-7 (finite
  differences reach 5.8e-7).
- Check, diff-vbd's own tests: `tools/newton_mk_gpu_check.sh` 62 passed. Full suite on the
  GPU: 434 passed, 1 xfailed, 1 failed. The failure is
  `test_static.py::test_material_object_and_lame_floats_are_the_same_default_material`, the
  bit-identity test that already failed on this GPU before any change here; it passes on CPU
  (9 of 9 in that file), which is how upstream CI runs it.
- A mistake caught by the suite: the refactor moved `_projector` out of `gradient.py` and one
  existing test imported it from there. The test now imports it from `linearization`.
- Tests here: `tests/test_experiment_design_sensitivities.py` (4 pass, run three times).
- **Committed on a failing run.** The outer commit for this step was made by a command chain
  that did not see a "1 failed, 23 passed" result. The failure was the step 4 balance test,
  unrelated to the tangent and fixed in `1a25180`; the step 7 checks themselves passed in that run
  and in every run since (whole suite: 24 of 24, seven runs out of eight before the fix, three
  of three after).

## Step 8: trajectory optimization (done)

- `experiment_design/optimize.py`: `Limits` / `RIG_LIMITS`; `DesignProblem(specimen, duration,
  control_points=3)` with `.evaluate(control)` (one linearized rollout, returns `Evaluation`
  with `log_det`, `information`, `usage` of each of the 8 limits, `feasible`) and
  `.best_feasible()`; `manual_baselines()`; `optimize_trajectory(problem, start,
  max_evaluations)` (scipy COBYQA in the unit box, constraints `usage <= 1`); `save_design` /
  `load_controls`; CLI `uv run python -m diff_mat_char.experiment_design.optimize`.
- Setup: 5 mm beam, dt = 0.02 s, 2 s, three control points (18 variables), placeholder Mini40
  noise, start at the pull-with-twist baseline, budget 300.
- Result:

  | Trajectory | Log det | Std error mu (MPa) | Std error lam (MPa) | Largest limit use |
  |---|---|---|---|---|
  | Axial pull, 3 mm | 21.520 | 2.96e-3 | 3.65e-1 | 0.834 (Fz) |
  | Pull 3 mm + twist 0.6 rad | 25.982 | 3.56e-4 | 4.26e-2 | 0.823 (Fz) |
  | Optimized | 32.492 | 6.79e-5 | 4.28e-3 | 0.99993 (Fy), 0.9995 (Fx) |

  True values: mu = 0.4517, lam = 4.0655 MPa. The optimized trajectory improves the standard
  errors over the axial pull by 44x (mu) and 85x (lam), and over pull with twist by 5.2x and
  10x. It uses 69% of the axial force limit, 50% and 56% of the bending torque limits, 10% of
  the twist torque limit, 32% of the speed limit and 63% of the acceleration limit.
- Optimized control points (mm, rad): `[1.346, -0.651, 3.320, -0.337, 0.198, 0.631]`,
  `[1.257, 1.002, 2.278, -0.440, -0.184, 0.041]`, `[3.135, 1.606, 1.906, -0.328, -0.500,
  0.501]`. One rotation component sits on its box bound (-0.5 rad), so the box, not only the
  rig, shapes the answer.
- Run: 370 simulated trajectories in 976 s, none failed, 112 inside the limits. The budget
  was 300; COBYQA ran past it. Best feasible value by evaluation count: 26.0 (start), 29.9
  (40), 31.6 (60), 32.1 (150), 32.4 (250), 32.5 (300). Re-evaluating the result three times
  gives the same log det to 1e-10.
- What the candidates showed: bending is where the information is (pull + 0.3 rad bend alone
  scores 31.1), and the lateral force limits are what bind.
- Check: optimized log det 32.49 beats axial pull (21.52) and pull with twist (25.98), and no
  limit is exceeded. The test re-simulates the committed file and requires a margin of 5 in
  log det (more than 100x in the determinant) over each baseline.
- Caveats: the design is locally optimal for the assumed (mu, lam) and the placeholder noise,
  on the 5 mm mesh (about 5% too stiff, see step 1). It sits exactly on two force limits, so
  on hardware it has no margin for a stiffer specimen than assumed.
- Tests: `tests/test_experiment_design_optimize.py` (7 pass: 5 on CPU, 2 on the GPU, one of
  them a slow 45-evaluation optimization).

## Step 9: demo script and figure (done)

- `experiment_design/demo.py`: `run(samples, seed)` scores each trajectory of
  `assets/designs/beam_d_optimal.json` and Monte Carlos it with `estimate.monte_carlo`;
  `summarize` prints the comparison; `plot` draws the figure; `--replot` redraws from the
  JSON without simulating. README has an "Experiment-design demonstration" section.
- Check, clean checkout: a fresh clone, then exactly the README's steps (`git submodule
  update --init`, `uv sync --extra cuda`, the `newton_mk` build, the demo with `--samples
  20`). The submodule came up at `44c9045`, the demo wrote its figure and JSON, and the fast
  tests passed 33 of 33 in the clone. (The clone was of the local repository at the step 9
  commit before it was pushed; the submodule was fetched from GitHub.)
- Committed run, `--samples 200 --out docs/figures` (23 minutes; 5 mm beam, 2 s at 50 Hz):

  | Trajectory | Log det | mu: predicted / Monte Carlo (% of mu) | lam: predicted / Monte Carlo (% of lam) | Variance / bound (mu, lam) | Joint (2 expected) |
  |---|---|---|---|---|---|
  | Axial pull | 21.520 | 0.655 / 0.621 | 8.99 / 8.21 | 0.90, 0.83 | 27.5 |
  | Pull with twist | 25.982 | 0.0787 / 0.0782 | 1.048 / 1.044 | 0.99, 0.99 | 2.00 |
  | Optimized | 32.492 | 0.0150 / 0.0150 | 0.1054 / 0.1032 | 1.00, 0.96 | 2.02 |

  Sampling error on a variance ratio at 200 samples is 0.10 (one sigma). Monte Carlo spread
  of the optimized trajectory against axial pull: 41.4x tighter in mu, 79.5x in lam; against
  pull with twist: 5.2x and 10.1x. Log det gain: 10.97 and 6.51.
- So the goal's two claims hold: the optimized trajectory has the larger D-optimal
  information, and the recovered parameters tighten to match the prediction.
- **Axial pull does not fill its predicted region.** Its marginal spreads agree with the
  bound, but the joint figure is 27.5 instead of 2. Diagnosed: along the well-determined
  combination of (mu, lam) the fits are biased by 37 standard errors of the mean and 20x
  over-dispersed, and that error is a quadratic function of the error along the poorly
  determined combination (correlation -0.955). The fits follow a curve: lam ranges over
  +-20%, and the model is not linear over that range. A one-step linear estimate has a joint
  figure of 1.7 on the same data, full Gauss-Newton 35 and the frozen-Jacobian iteration 16
  (12 samples), so it is the nonlinearity, not the estimator shortcut. The other two
  trajectories show nothing of the kind (variance ratios 0.96 to 1.07 in both
  eigen-directions). `summarize` reports the joint figure and flags it.
- A scare that was not one: at 20 and 24 samples the optimized trajectory's variance ratios
  were 1.2 and 1.4. At 200 they are 1.00 and 0.96.
- Figure: made with the dataviz skill's procedure. Three categorical colours, validated for
  all-pairs colour-vision separation (worst 10.8); marker shape and direct labels also carry
  identity. First render had a legend over a marker and two colliding labels; fixed.
- Tests: `tests/test_experiment_design_demo.py` (4 pass on CPU, on made-up results). Whole
  fast suite: 34 pass.
