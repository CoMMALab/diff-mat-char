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
| 0 | Set up: branch `thrust5-ffd-safety-adjoint`, this file | **done** |
| 1 | The FFD joint design as the primary candidate: (i) six 1.8 mm meshes for it and for the bar; (ii) manufacturability as measured controls, exported surface; (iii) named primary in `designs.py`, the demo, this file | not started |
| 2 | Differentiable safety measures (JAX, gradients to positions and rest positions); smooth maximum chosen by measurement; frozen or smooth neighbourhoods decided by measurement | not started |
| 3 | The smoothed safety cost through `information_gradient`'s reverse pass; checked against finite differences of rollouts down to the 288 FFD variables | not started |
| 4 | The optimizer uses it, behind an option; weight set from a measurement | not started |
| 5 | Re-run the FFD designs with the safety gradient: shape from the bar, joint from the bar, joint continued from the primary candidate; the table at 2.5 mm (five) and 1.8 mm (six) | not started |
| 6 | The record: demo, README, ablation; animation and surface if the primary candidate changed | not started |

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
