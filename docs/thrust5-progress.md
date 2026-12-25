# Thrust 5: the FFD design as primary candidate, and safety derivatives in the geometry adjoint

The only record of where this thrust stands. Read it first, every iteration; trust it over
memory. The loop prompt (goal, rule, background, decisions, repository rules) is the
`/loop` input; its step list is reproduced below.

**Goal.** (A) The free-form-deformation (FFD) joint design is the primary geometry-design
candidate: record, demo and README treat it as the design, its evidence is firmed up, its
manufacturability is stated as measured controls. (B) The derivatives of the nonlocal
safety measures (averaged stretch, peel and shear on the bonded faces) go into the geometry
adjoint, so the shape optimizer is steered by them through a gradient; then measure whether
that changes the FFD design.

**The rule.** A negative result is a result. The current FFD joint design stays the primary
candidate until a new one beats it by the demo's claim rule (inside every limit on every
mesh at both sizes, lowest log det above the other's highest by twice the larger recorded
sd). Never tune a weight or a smoothing parameter to a result: set it from a measurement of
the quantity it controls, record the measurement, then run.

## Status

| # | Step | State |
|---|------|-------|
| 0 | Set up: branch `thrust5-ffd-safety-adjoint`, this file | **done** (`69a68e6`) |
| 1 | The FFD joint design as the primary candidate: (i) six 1.8 mm meshes for it and for the bar; (ii) manufacturability as measured controls, exported surface; (iii) named primary in `designs.py`, the demo, this file | **done** (`c0325bc`) |
| 2 | Differentiable safety measures (JAX, gradients to positions and rest positions); smooth maximum chosen by measurement; frozen or smooth neighbourhoods decided by measurement | **done** (`5ee4488`) |
| 3 | The smoothed safety cost through `information_gradient`'s reverse pass; checked against finite differences of rollouts down to the 288 FFD variables | **done** (`5ee4488`) |
| 4 | The optimizer uses it, behind an option; weight set from a measurement | **done** (`5ee4488`) |
| 5 | Re-run the FFD designs with the safety gradient: shape from the bar, joint from the bar, joint continued from the primary candidate; the table at 2.5 mm (five) and 1.8 mm (six) | **done** (`2d81bb3`): the primary candidate is unchanged; the geometry phase gained 0.000 with the gradient |
| 6 | The record: demo, README, ablation; animation and surface if the primary candidate changed | **done** (`a306f90`): clean-checkout demo, exit 0, verdicts match the README |

Outer repo: branch `thrust5-ffd-safety-adjoint`, cut from `thrust4-representations` at
`0dfc811`. Submodule `external/diff-vbd`: branch `experiment-design` at `37c693b`.

## The steps and their checks (from the loop prompt)

0. **Set up.** Cut the branch; create this file. *Check:* the branch is pushed; the suite's
   last-read state is carried over from Thrust 4.
1. **The FFD joint design as the primary candidate.** (i) Add fresh 1.8 mm meshes until the
   FFD joint design and the bar under its best trajectory each have at least six, in the
   same record. (ii) Manufacturability as measured controls on the committed design:
   thinnest wall, largest displacement and displacement gradient against the backend's
   range, envelope clearance, volume, mounting faces unmoved, one body; export the
   conforming solid's surface as a file a workshop could use, with the trajectory beside
   it. (iii) Mark it as the primary candidate in `designs.py`, the demo and here.
   *Check:* the table with means and sds at both sizes; whether it is inside every limit on
   every new mesh (if not, that is the outcome: the primary candidate becomes that design
   with its trajectory repaired at 1.8 mm, re-measured); the exported surface encloses the
   bar's volume within 0.5%.
2. **Differentiable safety measures, before touching the adjoint.** The three measures as
   JAX functions of a trajectory's deformed positions and of the rest positions, with
   gradients to both. (a) The smooth maximum over elements, face nodes and time steps
   (p-norm or log-sum-exp): its gap to the exact maximum measured on the bar and on the FFD
   joint design at 5 and 2.5 mm, its parameter chosen from that. (b) Averaging
   neighbourhoods frozen per mesh or made smooth: measure what freezing costs (finite
   differences of the exact measure with neighbourhoods rebuilt, against the frozen
   gradient, along FFD directions of 0.1 to 1 mm boundary motion).
   *Check:* each gradient matches finite differences of the same smoothed function to
   round-off; smoothed values agree with `safety.SafetyMeasures` within the recorded gap;
   the answer to (b) with its numbers.
3. **Through the geometry adjoint.** Carry the smoothed safety cost through
   `information_gradient`'s reverse pass (the `state_cost` hook first; extend it here if
   the traction needs more; if `newton_mk` itself must change, STOP and ask the user).
   *Check:* on a quadratic 5 mm bar and on the FFD joint shape, the derivative of each
   smoothed measure along three FFD design directions matches same-mesh finite differences
   of full rollouts to 2e-4 relative, through `realization.pull` to the 288 variables; with
   the cost off, the gradient equals the present one to solver repeatability.
4. **The optimizer uses it.** Behind an option, present behaviour the default until step 5
   is read. The ascent direction includes the gradient of the safety charge; the merit
   charges the same smoothed quantity. Weight from a measurement: the size of the safety
   gradient against the information gradient at 90% and 100% of a limit, on the FFD joint
   shape. *Check:* predicted against realized change of each safety measure, step by step,
   over a short run on one mesh; trials refused for safety with the option off and on, same
   budget, same start; the suite passes with the option off, unchanged.
5. **Re-run the FFD designs with the safety gradient on**, at Thrust 4 step 5b's budgets:
   (i) shape under the bar's best trajectory, from the bar; (ii) joint, from the bar;
   (iii) joint continued from the primary candidate. *Check:* one table, fresh meshes at
   2.5 mm (five) and 1.8 mm (six): today's FFD shape and joint designs against the three
   new ones: log det, every limit, the gain of the geometry phase alone (today 0.02). By
   the claim rule, does any new design replace the primary candidate; did the gradient let
   the geometry phase do more. If nothing changed, say so.
6. **The record.** Demo, README section "Information-optimal specimen design", ablation
   record; animation (`animate --thrust4`) and re-exported surface if the primary candidate
   changed. *Check:* the demo runs end to end from a clean checkout following the README
   and its verdicts match the README.

## Assumptions for the user to confirm (carried from Thrust 4, not reopened here)

Averaging radius 5 mm; nonlocal stretch limit 1.5; peel and shear limits 0.65 MPa each (no
bond-strength data); 4 mm feature; pointwise stretch 1.5; the noise model. The safety
gradient of this thrust steers against these numbers.

## What the next iteration must know

- Everything under "What the next iteration must know" in `docs/thrust4-progress.md` still
  holds: how to make a design (`designs.py` CLI), one GPU job at a time, linbox03 and how
  to reach it (helpers in the scratch folder; a reboot may have cleared them), the two
  flaky finite-difference tests, map backends carrying a bar mesh.
- **Suite state carried over from Thrust 4** (no code has changed since): the whole
  directory was last read at Thrust 4's step 7 (307 passed and 21 rerun, the 9 known errors
  in `tests/test_fem_engine.py` and `tests/test_materials.py`, the known legacy failure in
  `tests/test_gpu.py`); after that only the modules changed in steps 8 to 11 were run
  (demo, demo_thrust2, designs, topology, solid, density: all pass). Step 1 changes
  `designs.py` and the demo, so the whole suite is to be run and read at step 1.
- The primary candidate today: `assets/designs/t4_ffd_joint.{npz,json}`; record
  `assets/designs/t4_comparison.json` (five 2.5 mm meshes: 31.463 +- 0.005; three 1.8 mm:
  31.531 +- 0.077; stretch 1.46 to 1.47). Bar under its best trajectory:
  30.598 +- 0.003 / 30.631 +- 0.001.
- Untracked and never to be committed: `thrust1.md`, `thrust2.md`, `thrust3.md`,
  `assets/designs/t4_*_partial.*`.

## Step 0: set up (done, 2026-12-23)

Branch `thrust5-ffd-safety-adjoint` cut from `thrust4-representations` at `0dfc811` and
pushed; this file created. No code changed, so there is nothing new for the suite to say;
its last-read state is recorded above.

## Step 1: the FFD joint design as the primary candidate (done 2026-12-23, `c0325bc`)

**The primary candidate is `designs.PRIMARY = "ffd, joint"`** (`assets/designs/t4_ffd_joint.*`),
measured against `designs.REFERENCE = "bar, its best trajectory"`. Later steps compare with it
by these names.

Code: `designs.py` (`PRIMARY`, `REFERENCE`, `summarize`, `extend`, CLI `--extend N --size`),
new `geometry_design/manufacture.py` (`bar_surface`, `design_surface`, `write_stl`,
`read_stl`, `controls`, `export`, CLI), `demo.py` (the row is labelled "(primary candidate)";
`primary()` prints its verdict against the bar and its manufacturability controls in the
summary). Tests: `tests/test_geometry_design_manufacture.py` (6), one more in
`tests/test_geometry_design_demo.py`. Files: `assets/designs/primary_candidate.stl`
(57,600 triangles, vertices 0.5 mm apart on the bar, mm, z along the bar),
`.trajectory.json`, `.report.json`.

**(i) The evidence, six fresh 1.8 mm meshes each** (three new ones each, on linbox03, about
8 minutes a mesh; `assets/designs/t4_comparison.json`, earlier meshes kept):

| design | 2.5 mm, 5 meshes | 1.8 mm, 6 meshes | inside every limit |
|---|---|---|---|
| bar, its best trajectory | 30.598 +- 0.003 (30.596 to 30.603) | 30.628 +- 0.004 (30.623 to 30.633) | yes, all 11 |
| FFD joint (primary) | 31.463 +- 0.005 (31.458 to 31.471) | 31.519 +- 0.056 (31.481 to 31.619) | yes, all 11 |

Gain +0.865 / +0.891. By the claim rule at 1.8 mm: its lowest minus the bar's highest is
+0.848 against twice the larger sd, 0.112: holds. The three new FFD readings are 31.487,
31.485, 31.551; the sd over six is 0.056 (it was 0.077 over three; one of the first three,
31.619, is the outlier). The bar's sd over six is 0.004 (0.001 over three was too small).
Margins on the 11 meshes, FFD joint: pointwise stretch 1.443 to 1.470 (limit 1.5); nonlocal
stretch 1.425 to 1.435 (1.5); **peel 0.615 to 0.641 MPa (0.65): the tightest, 98.6% of the
limit at 1.8 mm**; shear 0.591 to 0.627 MPa (0.65); rig usage 0.994. The bar: stretch 1.405
to 1.421, peel 0.573 to 0.596, shear 0.526 to 0.569, rig usage 1.000.
So: inside every limit on every new mesh; the candidate stands as it is, no repair. The
peel margin is 0.009 MPa at 1.8 mm, and peel drifts upward by 3.6% per refinement (Thrust 4
step 2b): on a still finer mesh this design would probably read over 0.65. That is a
statement about the assumed limit and the unconverged measure, not a failure on record.

**(ii) Manufacturability, measured on the committed design** (`manufacture.controls`):

| control | measured | limit | |
|---|---|---|---|
| thinnest wall | 19.28 mm | >= 4 mm | PASS |
| largest control displacement | 5.40 mm | <= 6 mm (backend range) | PASS |
| largest displacement gradient | 0.383 | <= 0.5 (backend range) | PASS |
| largest surface displacement | 2.59 mm | reported | |
| clearance to the envelope | 2.95 mm | >= 0 | PASS |
| volume, backend integral | 1.0000002 of the bar's | within 0.5% | PASS |
| volume enclosed by the exported surface | 1.000005 | within 0.5% | PASS |
| volume read back from the STL file | 1.000005 | within 0.5% | PASS |
| largest motion of a mounting-zone surface point | 0 mm (exactly) | 0 | PASS |
| smallest determinant of the map | 0.735 | > 0: one body, no fold | PASS |
| open edges of the exported surface | 0 | 0: closed | PASS |

What the numbers say about the shape: it is a gentle one. No wall thinner than 19.3 mm of
the bar's 20, the surface moved by at most 2.6 mm: a bend and shear of the section along
the span more than a thinning. Nothing here needs a small tool or a thin web. Not measured:
surface curvature, draft or parting for moulding, tolerance of the information to
manufacturing error (deferred with the other sensitivity checks).

**(iii)** Named in `designs.py`, the demo and here (above).

**The check.** Table at both sizes: above. Inside every limit on every new mesh: yes. The
exported surface encloses 1.000005 of the bar's volume: within 0.5%.

The ablation record `docs/figures/thrust4_ablation.json` was regenerated from the extended
comparison (FFD joint at 1.8 mm now 31.519 +- 0.056, +0.89; every design's gain at 1.8 mm
moved by 0.003 with the bar's mean, 30.631 to 30.628). **The README still quotes the
three-mesh figures (31.531 +- 0.077, +0.90): step 6 rewrites that section.**

## Step 2: differentiable safety measures (done 2026-12-23, `5ee4488`)

Started while step 1's meshes ran, on the user's instruction ("Start on step 2 while the
meshes run").

Code: new `geometry_design/safety_gradient.py` (`SmoothSafety`, `Readings`, `smooth_maximum`,
`gap_study`, `freezing_study`, CLI `--gap`, `--freezing`). Tests:
`tests/test_geometry_design_safety_gradient.py` (9, no simulation). Record:
`docs/figures/thrust5_smooth_safety.json`.

**What it is.** Everything is in units of usage (fraction of the limit, as
`safety.limit_usage`). Per step, in JAX: element-mean deformation gradients, averaged by rest
volume over each element's neighbourhood, largest principal stretch; and the cone-averaged
traction on the bonded faces from `grad_x` of the elastic potential, its normal part (peel)
and the size of its tangential part (shear). A smooth maximum over elements (face nodes) and
steps. `value_and_gradients(positions (K, V, 3), rest)` returns the three usages and their
gradients with respect to every step's positions and to the rest positions. The tractions'
gradient is a derivative of `grad_x E`, taken by JAX (reverse over reverse); nothing in the
solver was touched. Frozen per mesh: the neighbourhoods, and the bonded faces' areas, cone
weights and normals (the mounting zones do not move under any design). The volumes that
weight the average and the gradient operators follow the rest positions. Entries whose term
is below exp(-30) of the largest, or where the quantity has no derivative (two equal
principal stretches, zero tangential traction), are left out; the set is chosen per
evaluation and not differentiated.

**(a) The smooth maximum, by measurement.** Two candidates: plain log-sum-exp ("lse", never
below the maximum) and the volume-weighted, normalized form ("mean", never above it). One
fresh quadratic mesh per case, real rollouts; gap = smooth minus exact, in usage, for
(nonlocal stretch, peel, shear):

| case (elements, face nodes) | exact usage | lse 40 | lse 80 | lse 160 | lse 320 | mean 160 | mean 320 |
|---|---|---|---|---|---|---|---|
| bar, 5 mm (2222, 150) | 0.762 0.832 0.805 | +0.113 +0.095 +0.084 | +0.046 +0.041 +0.039 | +0.019 +0.017 +0.017 | +0.008 +0.007 +0.007 | -0.064 -0.048 -0.043 | -0.034 -0.026 -0.023 |
| bar, 2.5 mm (17788, 506) | 0.787 0.883 0.871 | +0.150 +0.094 +0.083 | +0.058 +0.038 +0.033 | +0.022 +0.016 +0.013 | +0.008 +0.007 +0.005 | -0.068 -0.057 -0.059 | -0.036 -0.030 -0.031 |
| FFD joint, 5 mm (2099, 133) | 0.807 0.911 0.911 | +0.117 +0.086 +0.079 | +0.048 +0.038 +0.033 | +0.020 +0.017 +0.014 | +0.008 +0.007 +0.006 | -0.059 -0.050 -0.054 | -0.031 -0.026 -0.028 |
| FFD joint, 2.5 mm (17726, 484) | 0.858 0.945 0.949 | +0.134 +0.093 +0.088 | +0.049 +0.038 +0.037 | +0.017 +0.016 +0.015 | +0.007 +0.006 +0.006 | -0.072 -0.057 -0.057 | -0.038 -0.030 -0.030 |

(Sharpness 10 and 20 are in the record: gaps of 0.2 to 0.9.) Two things were not what I
expected: the plain log-sum-exp gap does NOT grow with the element count (eight times the
elements from 5 to 2.5 mm, gap within 0.003 at sharpness 160), and it closes on the maximum
about three times faster than the weighted form.
**Chosen: log-sum-exp, sharpness 160** (`safety_gradient.KIND`, `SHARPNESS`). Reason, from
the table: its gap is 0.013 to 0.022 on both designs at both sizes, a fifth of the band
between where the charge starts (0.90 of a limit) and the limit; it never reads below the
true maximum, so a charge on it cannot let a violation through unseen; and it is the same
at 5 and 2.5 mm. Sharpness 80 would put the gap at 0.03 to 0.06, half the band. The exact
maxima from the new code equal `safety.SafetyMeasures` to 3e-15 in all four cases.

**(b) Neighbourhoods: frozen.** The primary candidate's 5 mm mesh, carried along three random
FFD directions by 0.1, 0.25, 0.5 and 1 mm of boundary motion both ways and simulated (24
rollouts). The exact nonlocal stretch with neighbourhoods rebuilt on the moved mesh and with
the unmoved mesh's neighbourhoods agree to 1e-15 at every step size; the smooth one to 8e-9
at worst (1 mm), against changes of 1e-3 to 1.4e-2. So freezing costs nothing measurable.
Why: the stretch peaks at the mount edge, where the nodes do not move under any design, so
the peak element's neighbourhood is the same set; the neighbourhoods that do change carry
weights below 1e-8 in the smooth maximum. This holds while the peak stays at the mounts; a
design whose peak moves into the designable span would need the measurement again.
Also read off the same runs: the response is linear over the whole range (the change at
1 mm is 10.0 times the change at 0.1 mm for stretch and peel in all three directions), and
the smooth measure's change is within 5% of the exact one's for stretch, 2 to 6% for peel
(shear changes are ten times smaller and differ by up to 60% in relative terms, 1e-4 in
absolute terms).

**The check.**
- *Gradients against finite differences of the same smoothed function, to round-off*: made-up
  trajectory (pull, twist, bend; 3 steps) on the 5 mm bar, linear and quadratic tets, both
  kinds, random directions in positions and in rest positions (mid-edge rest nodes at their
  corners' midpoints), entry sets held fixed. Central differences, relative error by step:
  1e-4: up to 1.4e-4; 1e-5: up to 1.4e-6; 1e-6: 3e-8 at worst (falls as the step squared
  until round-off). The test holds 1e-6 at step 1e-6.
- *Smoothed values against `safety.SafetyMeasures`*: within the gap of the table (0.013 to
  0.022 above, at the chosen setting).
- *(b)*: above.

Cost: reading every element at every step, and the gradient, on the 5 mm quadratic bar took
0.4 s and 1.4 s for 4 steps on CPU.

## Step 3: through the geometry adjoint (done 2026-12-23, `5ee4488`)

Started ahead while step 1's last meshes ran (same instruction as step 2).

Code: `safety_gradient.measure_cost`, `charge`, `add_costs`: `state_cost` functions for
`information_gradient.log_det_shape_gradient`. **The existing `state_cost` hook carries all
three measures unchanged**: each is a function of the deformed positions and the rest
positions only (the traction is `grad_x` of the elastic potential at the held nodes, which
needs no solver quantity). Nothing in `information_gradient.py` or in `newton_mk` changed.
Tests: one GPU test and one for `charge` / `add_costs` in
`tests/test_geometry_design_safety_gradient.py` (11 in all). Records:
`docs/figures/thrust5_safety_adjoint_{bar,ffd}.json`.

**The check**, quadratic 5 mm mesh, the full 100-step trajectory, three random FFD directions
normalized to 1 mm of boundary motion, central differences of full rollouts with design steps
of 1e-2 and 1e-3, the derivative of each smooth usage (log-sum-exp, 160) pulled back through
`realization.pull` to the 288 variables:

| shape, trajectory | usage (stretch, peel, shear) | derivative sizes | worst relative difference, step 1e-2 | step 1e-3 |
|---|---|---|---|---|
| bar, its best trajectory | 0.749 0.864 0.793 | 7e-4 to 9e-3 | 9.9e-7 | 4.1e-7 |
| FFD joint shape, its trajectory | 0.812 0.913 0.946 | 2e-4 to 8e-3 | 4.4e-6 | 8.8e-7 |

Held to 2e-4 (the information gradient's tolerance): met with a factor of 45 to spare.
*With the cost off*: the plain gradient repeated gives a largest difference of 1.4e-12 (bar)
and 6e-13 (FFD) against a largest entry of 4e-2, and with a cost on the log det of the same
run differs from the plain one by under 1e-11: solver repeatability.
Cost of a gradient evaluation with a safety cost: 24 to 52 s against 48 to 64 s plain on the
shared GPU (the plain one includes compilation): no measurable overhead.

**A false alarm worth keeping.** The committed GPU test first failed: peel off by 1.17%,
shear by 6.7%, the same in every direction and at every step size, stretch erratic. Cause,
found by splitting the derivative into its parts: (1) `rollout.roll_out` returns the rest
state as its first frame (K + 1 frames), the adjoint's cost sees the K simulated ones; my
finite-difference function used all K + 1. (2) The test copied the information gradient's
10-step, 0.4 mm motion, where the usages are 0.05 to 0.07; there the rest frame's entries
(usage 0) carry visible weight in a log-sum-exp (exp(-160 x 0.06) each, thousands of them),
and the smooth stretch is not a smooth function of the design at all (at rest the principal
stretches coincide; which elements are left out for that flips between evaluations). At
working usage (0.75 to 0.95) the same extra frame weighs exp(-120) and the full-trajectory
check above was unaffected (it too had the extra frame). Fixed in the test, not in the
tolerance: same frames on both sides, eight times the motion (usages 0.11 to 0.30), 5.5e-6
at worst. `safety_gradient._rolled` now drops the rest frame too.
**Consequence for step 4:** the smooth measures steer only where a usage is well above zero;
that is where they are charged (beyond 0.9), so it costs nothing, but a charge level near
zero would not work.

## Step 4: the optimizer uses it (done 2026-12-23, `5ee4488`)

Code: `optimize_geometry.Options.safety_gradient` (default False) and
`safety_gradient_weight` (`SAFETY_GRADIENT_WEIGHT = 30`). With the option, `optimize_shape`
builds one `SmoothSafety` per mesh and adds `safety_gradient.charge(smooth, weight,
safety_target)` to the `state_cost` the adjoint differentiates, so the charge is inside
`gradient.objective` and its gradient inside the ascent direction; nothing is charged
outside. Each row gains `smooth_safety_use`; `safety_cost` is the charge either way;
`stretch_cost` is the pointwise-stretch cost alone. **The level is `safety_target` (0.9) on
every mesh**, not the larger of that and the mesh's starting use: that rule existed because
a charge without a gradient stopped the optimizer on meshes that read high (Thrust 4, 5b);
with a gradient the optimizer is steered instead. Test: one GPU test in
`tests/test_geometry_design_safety_gradient.py`. Records:
`docs/figures/thrust5_safety_weight.json`, `thrust5_step4_short_runs.json`.

**The weight, from a measurement.** Sizes in the optimizer's own metric (boundary motion,
damped, within the equal-volume tangent): the rate of change of a function along its own
steepest direction per unit of metric length. Quadratic 5 mm meshes.

| shape (mesh) | log det alone | smooth usage: stretch, peel, shear | cosine with log det | weight at which the charge's gradient equals log det's at usage 1.0 |
|---|---|---|---|---|
| FFD joint (mesh A) | 0.0626 | 0.0145 0.0108 0.0100 | 0.27 0.31 0.33 | 21.6 29.0 31.3 |
| FFD joint (mesh B) | 0.0640 | 0.0146 0.0123 0.0087 | 0.25 0.27 0.43 | 22.0 26.1 36.8 |
| bar, its best trajectory | 0.0604 | 0.0137 0.0122 0.0092 | 0.39 0.40 0.61 | 22.0 24.9 33.0 |

(weight = size(log det) / (2 x 0.1 x size(usage)): the charge is w (u - 0.9)^2, its gradient
at u = 1.0 is 0.2 w grad u; at u = 0.9 it is zero.) **Chosen: 30**, inside the measured 22 to
37 for all three measures on all three meshes. All three usages rise with log det on both
shapes (positive cosines), so there is a trade for the gradient to steer; stretch and peel
gradients are nearly parallel (cosine 0.98), shear is separate (0.55 to 0.65).
Also seen: on one of three fresh 5 mm meshes the FFD joint design carried a pointwise-stretch
cost of 3.55 whose gradient was 500 times the log det's (merit gradient 33.7); on the other
two that cost was zero. The pointwise stretch of the designable part on a 5 mm mesh is that
mesh-dependent.

**The check.**
1. *Predicted against realized change of each safety measure, step by step* (the six steps
   the "on" run below kept; per-measure gradients by three extra adjoint solves at each
   point; change of smooth usage for stretch, peel, shear, and of log det):

   | step | boundary travel, mm | predicted | realized | log det predicted / realized |
   |---|---|---|---|---|
   | 1 | 0.039 | -0.00070 -0.00062 +0.00012 | -0.00070 -0.00063 +0.00012 | +0.0052 / +0.0053 |
   | 2 | 0.010 | -0.00001 -0.00000 +0.00001 | -0.00001 -0.00000 +0.00001 | -0.0001 / -0.0001 |
   | 3 | 0.020 | -0.00008 -0.00008 -0.00001 | -0.00008 -0.00008 -0.00001 | +0.0005 / +0.0005 |
   | 4 | 0.029 | -0.00010 -0.00007 +0.00018 | -0.00010 -0.00007 +0.00018 | +0.0042 / +0.0042 |
   | 5 | 0.022 | -0.00007 -0.00005 +0.00013 | -0.00007 -0.00005 +0.00013 | +0.0031 / +0.0031 |
   | 6 | 0.033 | -0.00003 -0.00002 +0.00004 | -0.00003 -0.00002 +0.00004 | -0.0004 / -0.0004 |

   Agreement to the digits shown. The steps are short (0.01 to 0.04 mm), so this confirms
   the gradient along the optimizer's own steps, not a long linear range; step 2's
   measurement showed linearity to 1 mm along random directions.
2. *Off against on, same start, same mesh, 12 evaluations each.* Start: the FFD shape-only
   design under the primary candidate's trajectory (nearly the candidate's own shape:
   thinnest wall 19.3 mm in both), one 5 mm mesh shared by patching `backend.realize`,
   no validation meshes.

   | | off | on |
   |---|---|---|
   | log det, start to end | 31.538 to 31.544 | 31.538 to 31.551 |
   | trials kept, of 11 | 3 | 6 |
   | trials refused for a safety limit | 0 | 0 |
   | exact usage at the end (stretch, peel, shear) | 0.804 0.918 0.878 | 0.804 0.918 0.878 |
   | safety charge | 0 (level = this mesh's start, 0.919) | 0.041 to 0.039 |

   **What bounds the shape here is the lattice's range, not safety.** In both runs the
   trials were turned back by the backend's own range penalty (`field` in the log): a
   0.16 mm step cost 0.62 of penalty for +0.02 of log det. That penalty starts at 0.9 of the
   6 mm control-displacement bound, 5.4 mm, and the candidate's largest control displacement
   is 5.40 mm (step 1's table). With the safety gradient on, the direction changes enough to
   keep twice as many trials, for +0.007 more log det in 12 evaluations on one mesh: not a
   result, a sign.
   An earlier pair of runs from the primary candidate itself (kept in
   `runs/t5logs/step4_from_primary.log`): one step (travel 0.62 mm) that removed a
   pointwise-stretch cost of 0.25 specific to that mesh, at -0.008 of log det, then "no
   uphill step of any useful size", identically off and on (safety usage 0.89, under the
   level). The candidate is near a stationary point of the shape phase under its trajectory.
3. *The suite with the option off*: passes, see below.

**What this says before step 5.** In Thrust 4's joint FFD run the geometry phase gained 0.02.
The cause now measured is the 6 mm displacement range of the lattice (a bound set in Thrust 4
step 4 from element inversion: no inverted element up to a displacement gradient of 0.5; the
record gives no measurement behind the 6 mm displacement bound itself), not the safety limits, which no
trial broke. So the safety gradient is not expected to change the FFD design much; step 5
measures it as specified. **For the user:** whether the 6 mm control-displacement bound should
be raised is a decision; the candidate's displacement gradient is 0.383 of an allowed 0.5, so
the inversion criterion itself has room.

## The suite, read for steps 1 to 4 (2026-12-23 16:32)

The whole directory on the final code of steps 1 to 4 (option off by default), local GPU
shared with other users' jobs: **340 passed, 5 skipped, the 9 known errors**
(`tests/test_fem_engine.py`, `tests/test_materials.py`: baseline files absent), no failure,
75 minutes. The legacy `tests/test_gpu.py` test that is known to fail passed this time. New
in this thrust: `test_geometry_design_manufacture.py` (6), `test_geometry_design_safety_
gradient.py` (12, two on the GPU), one more in `test_geometry_design_demo.py`. An earlier
suite run on linbox03 (code of steps 1 to 3) was stopped at 45% after 50 minutes, with only
the known errors, when the local run on the final code made it redundant.

## Step 5: the FFD designs re-run with the safety gradient (done 2026-12-23, `2d81bb3`)

`designs.py`: `STEERED` (the Thrust 4 options with `safety_gradient=True`), CLI `--steered`
(files `assets/designs/t5_ffd_<mode>.*`), `--mode joint_continued` (`continued_design`: the
primary candidate, a geometry phase, a trajectory phase, repair), `--extend N --names ...`.
`saved_designs` lists them as "ffd, shape, steered", "ffd, joint, steered", "ffd,
joint_continued, steered". The first two ran on linbox03, the third locally; the comparison
ran on both machines and was merged (`runs/t5logs/`, the merge keeps every mesh that was
run; linbox03's remaining meshes were stopped once every design had six at 1.8 mm).

**The three runs** (Thrust 4 budgets: shape 40 evaluations; joint 100 trajectory and 30
geometry evaluations; validation on three fresh 2.5 mm meshes):

| run | validation log det | minutes | phases (log det on that phase's own 5 mm mesh) |
|---|---|---|---|
| (i) shape under the bar's best trajectory, from the bar | 31.054 +- 0.011 | 30 | 20 evaluations, then "no uphill step of any useful size" |
| (ii) joint, from the bar (starts from (i), as in Thrust 4) | 31.517 +- 0.009 | 111 | trajectory 31.130 to 31.348; **geometry 31.369 to 31.369** (validation 31.277); trajectory 31.363 to 31.571 |
| (iii) joint continued from the primary candidate | 30.779 +- 0.002 | 60 | **geometry 31.528 to 31.528** (validation 31.463, one step tried and not retained); trajectory 31.548 to 30.836 |

**The table: fresh quadratic meshes, mean +- sd (lowest to highest), meshes in brackets.**

| design | 2.5 mm | 1.8 mm | inside every limit |
|---|---|---|---|
| bar, its best trajectory | 30.598 +- 0.003 (30.596 to 30.603) [5] | 30.628 +- 0.004 (30.623 to 30.633) [6] | yes |
| FFD shape, Thrust 4 | 30.992 +- 0.006 (30.983 to 30.999) [5] | 31.011 +- 0.021 (30.985 to 31.038) [6] | yes |
| FFD shape, steered (i) | 31.056 +- 0.010 (31.042 to 31.069) [5] | 31.113 +- 0.111 (31.058 to 31.385) [8] | yes |
| **FFD joint, Thrust 4 (primary candidate)** | 31.463 +- 0.005 (31.458 to 31.471) [5] | 31.519 +- 0.056 (31.481 to 31.619) [6] | yes, all 11 |
| FFD joint, steered (ii) | 31.523 +- 0.006 (31.517 to 31.530) [5] | 31.571 +- 0.069 (31.514 to 31.696) [9] | **NO: largest principal stretch 1.594 on 1 of 9 meshes at 1.8 mm** (the other 13 meshes: 1.440 to 1.457) |
| FFD joint, continued (iii) | 30.781 +- 0.005 (30.775 to 30.786) [5] | 30.796 +- 0.008 (30.783 to 30.803) [6] | yes |

Safety margins on those meshes (peel MPa, limit 0.65; shear MPa, limit 0.65; nonlocal
stretch, limit 1.5): primary 0.615 to 0.641 / 0.591 to 0.627 / 1.425 to 1.435; steered joint
0.602 to 0.634 / 0.590 to 0.624 / 1.418 to 1.428; steered shape 0.584 to 0.608 / 0.551 to
0.614 / 1.404 to 1.412; continued 0.578 to 0.607 / 0.540 to 0.636 / 1.397 to 1.405.

**Does a new design replace the primary candidate, by the claim rule? No.**
- (ii) reads higher than the candidate at both sizes (+0.061 at 2.5 mm, where its lowest
  clears the candidate's highest by 0.046 against a required 0.012; +0.052 at 1.8 mm, inside
  the scatter of 0.06 to 0.07 there). But it is over the pointwise stretch limit on one of
  its nine 1.8 mm meshes (1.594, with log det 31.683 on that mesh). A design outside a limit
  on record cannot win a claim. This is the failure Thrust 4 saw for the spline-section
  joint design: the pointwise stretch at the mount edge is not mesh-converged, and a design
  passes eight meshes and fails the ninth. The candidate has no such mesh among its 11; with
  11 meshes that is not a proof that it has none.
- (iii) is 0.68 to 0.72 below the candidate. Its geometry phase kept nothing; its trajectory
  phase met a 5 mm mesh that read the candidate's own trajectory at 1.19 of the shear target
  (0.9 of the limit, so 1.07 of the limit on that mesh) and pulled the trajectory back to
  30.836 there (rig usage down to 0.939). Two 5 mm meshes of that one shape and trajectory
  read the safety usage at 0.90 and 0.98 within this run: the trajectory phase works on one
  5 mm mesh and takes that mesh's reading as the truth. A continuation from a converged
  design is therefore not neutral; it can lose 0.7 to one unlucky mesh.
- (i) is above Thrust 4's shape: +0.064 at 2.5 mm (lowest 31.042 against highest 30.999,
  required 0.020: holds), +0.10 at 1.8 mm with one high reading (31.385) among eight; without
  it the other seven span 31.058 to 31.086, all above Thrust 4's highest (31.038). By the
  rule's margin it holds at 2.5 mm and not at 1.8 mm (lowest minus highest +0.019 against
  twice the sd, 0.22 with the high reading in it).

**Did the gradient let the geometry phase do more? No: 0.000 in both joint runs** (Thrust 4:
0.02). And the gradient did not make any of the three designs:
- In (ii)'s geometry phase the smooth safety usage was 0.88, under the 0.9 level, so the
  charge and its gradient were zero; every one of four trials was turned back by the
  lattice's range penalty (steps of 0.01 to 0.04 mm of boundary travel cost 0.08 to 1.6).
- In (iii)'s the charge was active (0.028 on the first mesh, 0.30 on the second, which read
  0.98), the direction included its gradient, and the range penalty still turned every
  trial back.
- In (i) the charge was zero for the 16 evaluations that made the shape; it became active
  (0.040, usage 0.91) only on the last mesh, where no step was kept.
- So where (i) and (ii) differ from Thrust 4's designs, the cause is not the safety
  gradient: with the charge at zero the steered optimizer is the Thrust 4 optimizer except
  for the level rule, which also charged nothing there. The differences are two runs of one
  procedure on different meshes: 0.06 between shapes, 0.05 to 0.06 between joint designs.
  That is a measurement of the procedure's run-to-run spread, which Thrust 4 did not have
  (each design was one run).

**What binds the FFD shape** is the lattice's accepted range (control displacement within
6 mm, penalized from 5.4 mm): measured in step 4, seen again in every geometry phase here.
The safety limits bind the trajectory, not the shape: the trajectory phases end at 0.998 to
0.999 of a target (peel, Fy, shear).

**Scatter at 1.8 mm comes from occasional high readings**: 31.385 among eight near 31.07;
31.683 and 31.696 among nine near 31.54; 31.619 among six near 31.50. The sd at 1.8 mm is ten
times that at 2.5 mm for these designs. One of the three high readings came with the stretch
violation; the mechanism was not examined (Thrust 4 traced the neural design's version of it
to a few crushed elements at the mount edge).

**Outcome of step 5.** The primary candidate is unchanged: `t4_ffd_joint`. The safety
gradient is correct, costs nothing measurable per evaluation, and on this backend changes
nothing, because the safety limits were not what limited the shape.

## Step 6: the record (done 2026-12-23, `a306f90`)

- `demo.py`: rows for the three steered designs (the steered shape only with `--all`), three
  claims against the primary candidate and the earlier shape, and the primary candidate's
  verdict and manufacturability controls in the summary (step 1). `designs.ABLATION_ROWS`:
  the two steered joint designs; `docs/figures/thrust4_ablation.json` regenerated.
- `README.md`, "Information-optimal specimen design": the table with the number of 1.8 mm
  meshes per row and the three steered rows; new subsections "The primary candidate"
  (evidence, margins, the exported surface, the controls) and "Steering the shape by the
  safety limits" (what was checked, and that it changed nothing and why); five new entries
  under "Still not established" (run-to-run spread, the lattice's range, that the gradient
  helps anywhere, the peel margin, the scatter at 1.8 mm); the commands.
- The primary candidate did not change, so no new animation and no re-export.

**The check: the demo from a clean checkout, following the README.** Fresh clone of
`thrust5-ffd-safety-adjoint` at `a306f90` in the scratch folder; `git submodule update
--init`, `uv sync --extra cuda`, `uv run python -m diff_vbd.solver.newton_mk.build` (built
7 libraries), `uv run python -m diff_mat_char.geometry_design.demo`. **Exit 0, 44 minutes**,
11 designs on two fresh 2.5 mm meshes each. Means (lowest to highest), every control PASS
unless said: bar T1 28.438; bar best 30.602 (30.597 to 30.607); sections joint 31.250;
**primary candidate 31.454 (31.452 to 31.455)**; steered joint 31.511 (31.509 to 31.513);
candidate continued 30.780; neural joint 31.945; reconstructed bar 30.512; density shape
solid 30.574; density joint solid 30.774, stretch FAIL on a mesh; density joint shrunk
30.424. Every mean is within its recorded scatter.
Primary candidate: PASS against the bar (+0.846 from its lowest to the bar's highest), every
manufacturability control PASS. Claims: the bar's best trajectory beats Thrust 1's PASS; FFD
joint beats the bar PASS; sections joint FAIL and neural joint FAIL (outside a limit on
record); **the steered joint design beats the primary candidate FAIL (outside a limit on
record)**; **the candidate continued beats the candidate FAIL** (lower); all six density
claims FAIL. These are the README's statements: the verdicts match.

## Thrust 5: every step finished (2026-12-23)

Steps 0 to 6 are done and pushed on `thrust5-ffd-safety-adjoint`; diff-vbd is unchanged at
`37c693b` on `experiment-design`. What stands:
- **The primary candidate is the Thrust 4 FFD joint design**, now with six 1.8 mm meshes
  (31.519 +- 0.056 against the bar's 30.628 +- 0.004, +0.89), inside every limit on all 11
  meshes, peel at 98.6% of its limit at 1.8 mm, with its surface, trajectory and measured
  manufacturability controls exported.
- **The safety derivatives are in the geometry adjoint and verified** (4.4e-6 against finite
  differences of full rollouts down to the design variables; 2e-4 allowed), behind
  `Options.safety_gradient`, off by default.
- **They changed nothing in the FFD design**: the geometry phase gained 0.000 in both steered
  joint runs; the lattice's 6 mm control-displacement range stops the shape, the safety
  limits stop the trajectory. The steered joint design reads 0.05 to 0.06 higher and is over
  the stretch limit on 1 of 9 meshes at 1.8 mm; the candidate continued is 0.7 lower.
- **New facts**: two runs of the same FFD procedure differ by 0.05 to 0.06 (the first
  measure of run-to-run spread); 5 mm meshes read one design's safety usage anywhere from
  0.90 to 0.98; at 1.8 mm about one mesh in six to nine reads 0.1 to 0.3 high.

**For the user to decide** (nothing here was changed without a decision):
1. Whether to widen the FFD range (6 mm control displacement, no measurement behind it; the
   measured inversion bound, displacement gradient 0.5, is at 0.383). It is what limits the
   shape, and with it widened the safety gradient would have something to steer.
2. Whether `Options.safety_gradient` should become the default. It was left off: it made
   no design better here.
3. The assumptions still unconfirmed: averaging radius 5 mm, averaged-stretch limit 1.5,
   peel and shear limits 0.65 MPa (the candidate's peel margin is 0.009 MPa), 4 mm feature,
   the noise model.
4. Not examined: what the occasional high reading at 1.8 mm is; the trajectory phase taking
   one 5 mm mesh's safety reading as the truth (it cost the continued run 0.7).

## After the steps: the user's three decisions (2026-12-24)

The user answered the questions above: (1) widen the range, yes; (2) the safety gradient as
the default, yes; (3) research Formlabs Silicone 40A and estimate the limits.

**Changes.**
- `ffd.Range.displacement` 6 -> 12 mm. On the candidate 5.40 mm of control displacement moves
  the surface 2.59 mm, so about 10 mm reaches the envelope's clearance; beyond that the
  envelope and feature checks refuse a design.
- A correction to the record above: the 6 mm bound was not alone in holding the shape. The
  range penalty on the displacement gradient used the Frobenius norm, which read 0.462 on the
  candidate (spectral norm 0.383; 4 of 875 quadrature points over the penalty's 0.45 edge).
  It now uses the Schatten 8-norm (1 to 1.15 times the spectral norm). The bound itself, 0.5,
  is the measured one and is unchanged. The candidate now carries zero range penalty.
- `Options.safety_gradient` defaults to True. `designs.OPTIONS` (assessment, and how `t4_*`
  were made) pins it False; `designs.STEERED` is the optimizing configuration.
- `designs`: `--tag`, `WIDE = "t6"`, rows "..., wide range", `fine_repair(tag=)`.

**Runs** (logs: `runs/t5logs/run6_*`, `ext6_*`, `linbox03/run6_*`, `ext6_*`, `fine6_joint.log`).
| Design, widened range | run | 2.5 mm (5) | 1.8 mm (6) | inside |
|---|---|---|---|---|
| shape, from the bar | 111 min; own validation 30.973 +- 0.009 | 30.963 +- 0.003 | 30.980 +- 0.014 | yes |
| joint, from the bar (linbox03) | 179 min; geometry phase 30.680 -> 31.339; own validation 31.752 +- 0.017 at scale 1 | 31.836 +- 0.119 | 31.917 +- 0.181 | NO: stretch 2.216, 1.535 on 2 of 6 at 1.8 mm |
| joint, candidate continued | 148 min; geometry phase 31.479 -> 31.800; own validation 31.933 +- 0.107 after one shrink | 31.980 +- 0.292 | 32.126 +- 0.321 | NO: stretch 2.05 to 2.76 on 6 of 6 at 1.8 mm; 1.518 on 1 of 5 at 2.5 mm |

- Continued design's controls: wall 17.65 mm, control displacement 8.58 mm, displacement
  gradient 0.499 (bound 0.5), surface displacement 3.76 mm, envelope clearance 2.03 mm.
- Repair of the from-the-bar joint design on 1.8 mm meshes (three each): scale 1.000 32.094
  (sd 0.399), 0.980 31.764, 0.960 31.605, 0.941 31.512 (a stretch of 3.01 on one mesh), 0.922
  31.236; over the stretch limit at every scale. Stopped there by hand: already below the
  candidate's 31.519.
- Readings of the from-the-bar design fall in two groups (about 31.75 and 31.95 to 32.17),
  on meshes inside the limits too. Not examined.
- **By the claim rule the primary candidate is unchanged.** The geometry phase now gains
  0.32 to 0.66 where it gained 0.000; the gain is not inside the limits at 1.8 mm.

**Checks.** The suite on this code: 340 passed, 5 skipped, the 9 known errors, 90 min
(`runs/t5logs/suite_wide.log`). The clean-checkout demo was NOT rerun; the demo gained three
rows and two claims.

**Limits.** `docs/silicone-40a-limits.md` (commit `277ab02`): stretch 1.5 supported; peel and
shear estimated at 0.60 MPa (0.5 to 0.7). Not adopted in the code. Open with the user: which
adhesive and primer the rig uses; whether to adopt 0.60 and repair the candidate's trajectory
(estimated cost 0.26 in log det).

**What the next iteration must know.** `t4_*` and `t5_*` can no longer be reproduced by
their commands (they were made in the 6 mm range). Joint designs keep failing the pointwise
stretch limit at the mount edge at 1.8 mm after passing at 2.5 mm; the shape phase does not
see that limit at a resolving mesh size.

## After the steps: a rigid bond and a stretch limit of 2.5 (2026-12-24 to 25)

The user, on the open questions: the adhesive is Gorilla glue; the joint has held at loads
well above those modelled, so treat the bond as rigid; a specimen sees fewer than ten cycles,
so stretch 2.5. My reservations (estimate about 2.0 for one pull; constant model stiffness
against a data-sheet stiffness that doubles by 2.5) were stated and are in
`docs/silicone-40a-limits.md`, "Decisions taken after this estimate".

**Changes.**
- `constraints.LIMITS`: stretch 2.5, averaged stretch 2.5, peel and shear infinite.
  `constraints.BONDED` holds the earlier limits (1.5, 1.5, 0.65, 0.65).
- `Options.stretch_target` 1.45 -> 2.35 (90% of the way from 1 to the limit, as before).
  `designs.OPTIONS` and `STEERED` pin `BONDED` and 1.45: everything up to `t6_*` is judged as
  it was made. `designs.RIGID_OPTIONS` (tag `t7`, rows ending ", rigid bond") uses `LIMITS`.
- `SmoothSafety`: a measure with an infinite limit is switched off (usage and gradient zero);
  it gave NaN before. Test added.
- `designs --bar-trajectory --tag t7 --from-best`: the bar's search started from the earlier
  best trajectory. `--mode joint_fine` now repairs under the options of its tag (it used
  `OPTIONS` whatever the tag; harmless for `t6`, wrong for `t7`).
- The demo judges ", rigid bond" rows under `RIGID_OPTIONS`; three rows and six claims added.

**A mistake on the way.** The first `t7` runs (bar 71 min, joint stopped in its geometry
phase) ran with the rigid bond but the stretch limit still at 1.5: the edit to 2.5 had not
been made. Found from the log (stretch held at 1.45), stopped, set aside on linbox03 in
`~/t5logs/stretch15/`, not in the record. Its bar search read 30.365 on validation.

**Runs (linbox03; logs in `runs/t5logs/linbox03/`), fresh meshes 5 x 2.5 mm and 6 x 1.8 mm.**

| Design | 2.5 mm | 1.8 mm | Inside every limit |
|---|---|---|---|
| bar, search from Thrust 1's trajectory | 29.343 +- 0.003 | 29.379 +- 0.019 | yes |
| bar, search from the earlier best | 30.714 +- 0.017 | 30.737 +- 0.016 | yes |
| ffd joint from the bar | 32.112 +- 0.433 | 31.854 +- 0.123 | no: Fy 100.2% (1 of 5); Fy 102.2 to 102.7% (4 of 6) |
| the same, trajectory at 0.98 | 31.678 +- 0.329 | 31.744 +- 0.239 | no: Fy 100.1% and stretch 2.614 on 1 of 6 at 1.8 mm |

- The bar's search from Thrust 1's trajectory stalled against Fx (optimization mesh 29.718);
  under the stretch-1.5 run above the same search reached 30.446. The trajectory search is
  local; the bar to beat is the search from the earlier best.
- Joint run: trajectory 29.533 -> 30.505; geometry phase 30.413 -> 31.153 on validation
  (nine validations retained, the tenth not); trajectory 31.157 -> 31.656; own validation
  32.104 (sd 0.547: 31.77, 31.80, 32.74). Stretch on the optimization mesh 1.43 to 1.46
  throughout: the force limits bound, not the stretch limit.
- Repair at 1.8 mm: scale 1.000 31.931 (sd 0.140), Fy 101.2 to 103.9% and a stretch of 2.544;
  scale 0.980 31.901 (sd 0.557), inside on its three meshes.
- Two groups of meshes: pointwise stretch 1.51 to 1.55 with Fy at 95% (5 of the unrepaired
  design's 11), or 1.96 to 2.31 with Fy 95 to 103% (6 of 11). Averaged stretch 1.46 to 1.49
  everywhere. Peel 0.64 to 0.70 MPa, shear 0.53 to 0.67. Cause not examined.
- **By the claim rule the primary candidate is unchanged**, under these limits as under the
  earlier ones: it is inside them (they are looser), lowest 31.458 / 31.481 against the new
  bar's highest 30.743 / 30.756.

**What the next iteration must know.** The default limits are now the rigid-bond ones; code
that means the earlier limits must say `constraints.BONDED`. The two-group response is the
open problem: every joint design from the widened range shows it, under either set of limits.

**Checks.** The suite on this code: 340 passed, 5 skipped, the 9 known errors, the known
legacy failure in `tests/test_gpu.py`, and one new failure, 86 min
(`runs/t5logs/suite_rigid.log`). The new failure was
`test_usage_is_measured_against_the_targets_and_includes_the_stretch`: its fixture took the
default limits and expected peel and shear to be in use. The fixture now takes
`constraints.BONDED`; `tests/test_geometry_design_codesign.py`, `..._demo.py` and
`..._solid.py` rerun: 17 passed. The whole suite was not run again after that one-test
change. The clean-checkout demo was NOT rerun.
