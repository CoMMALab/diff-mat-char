# Thrust 2 progress: geometry and trajectory co-design

The working record for the `/loop` that builds Thrust 2. Read this first every iteration.
Maths: `thrust2.md` (repo root, untracked; a proposal, verify as you implement). Thrust 1's
record, whose "must know" notes still apply: `docs/thrust1-progress.md`. This repo: branch
`thrust2-geometry`. Solver: `external/diff-vbd`, branch `experiment-design`.

## Status

| # | Step | State |
|---|------|-------|
| 1 | Neural geometry (residual SDF) | **done** (`5d4da8e`) |
| 2 | Geometry to simulation (dual contouring, fTetWild, Specimen) | next |
| 3 | Mesh motion (boundary on the level set, harmonic extension) | |
| 4 | Reference-geometry derivative of the wrench, in diff-vbd | |
| 5 | Gradient of the information objective (mixed adjoint) | |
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

None blocking.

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
- Tests for this work: `tests/test_geometry_design_*.py`. Step 1's run on CPU in 23 s.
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
