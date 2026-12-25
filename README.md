# diff-mat-char

Inverse parameter fitting for hyperelastic materials via differentiable simulation.

The simulation backbone is [diff-vbd](https://github.com/vindou/diff-vbd), a differentiable
Vertex Block Descent solver, vendored as a git submodule under
[`external/diff-vbd`](external/diff-vbd) and installed editable into this project's
[uv](https://docs.astral.sh/uv/) environment.

Three things live here:

- **Experiment design** ([`src/diff_mat_char/experiment_design`](src/diff_mat_char/experiment_design)):
  choosing the six-DoF fixture trajectory that tells the most about a specimen's material
  parameters, on diff-vbd's `newton_mk` solver. See [the demonstration](#experiment-design-demonstration).
- **Geometry design** ([`src/diff_mat_char/geometry_design`](src/diff_mat_char/geometry_design)):
  choosing the specimen's shape as well, alone or together with the trajectory, through
  interchangeable geometry representations (spline sections, free-form deformation, a neural
  signed-distance field, a density field). See
  [information-optimal specimen design](#information-optimal-specimen-design).
- **Legacy fitting** (`dmc-fit` and friends): still on the in-house hex FEM engine. The last
  commit before the diff-vbd work is tagged `legacy-hex-fem`, and reference outputs from it
  are in [`tests/baselines`](tests/baselines).

## Installation

```bash
git clone https://github.com/CoMMALab/diff-mat-char
cd diff-mat-char
git submodule update --init      # not --recursive, see below
uv sync --extra cuda             # CUDA 13 GPU wheels; plain `uv sync` for CPU
uv run python -m diff_vbd.solver.newton_mk.build   # once per machine, GPU only
```

The last line compiles the CUDA kernels of diff-vbd's `newton_mk` solver into
`~/.cache/diff_vbd/newton_mk/`. It needs an `nvcc` of the same CUDA major version as the
installed JAX plugin (CUDA 13), and must be rerun whenever the kernels' sources change, for
example after updating the submodule.

`uv sync` creates `.venv`, installs the versions pinned in `uv.lock`, and installs both this
package and `external/diff-vbd` in editable mode, so edits to either are live. Run things
with `uv run`, e.g. `uv run dmc-fit ...` or `uv run pytest`.

Do not pass `--recursive` to the submodule update: diff-vbd itself vendors fTetWild over an
SSH URL. It is only needed to regenerate diff-vbd's validation meshes, which are already
committed there.

Optional extras: `distill` (PySR symbolic distillation), `tracking` (Weights & Biases),
`viz` (XDMF/HDF5 trajectory export for ParaView). For example
`uv sync --extra cuda --extra distill`.

### Updating diff-vbd

```bash
git -C external/diff-vbd pull origin main   # or check out the commit you want
git add external/diff-vbd                   # record the new pin
uv sync --extra cuda                        # pick up any dependency changes
uv run pytest external/diff-vbd/tests       # the solver's own suite (CPU-safe part)
PYTHON=$PWD/.venv/bin/python external/diff-vbd/tools/newton_mk_gpu_check.sh   # rebuild + GPU tests
```

## Experiment-design demonstration

```bash
uv run python -m diff_mat_char.experiment_design.demo
```

Needs a CUDA GPU and the `newton_mk` build from the installation steps. It takes about ten
minutes for the default 200 samples (`--samples 20` for a two-minute look) and writes
`runs/experiment_design_demo/experiment_design_demo.{png,json}`.

The specimen is a 20 x 20 x 80 mm bar, fixed at one end and held at the other by a fixture
that carries a six-axis force/torque sensor. The fixture is moved for two seconds; the sensor's
wrench is the measurement; the unknowns are the Lame parameters (mu, lam) of a stable
Neo-Hookean material. The script compares three fixture trajectories, all inside the rig's
force, torque, speed and acceleration limits:

- **axial pull** and **pull with twist**: what one would try by hand;
- **optimized**: found by maximizing the D-optimal criterion, the log-determinant of the
  Fisher information of the wrench trajectory about (mu, lam).

For each it reports that criterion and the standard errors it predicts (the Cramer-Rao bound),
then checks the prediction by simulating many noisy experiments and fitting the parameters to
each one.

![Manual against optimized trajectories](docs/figures/experiment_design_demo.png)

The committed figure and its data ([`docs/figures`](docs/figures)) are one run of this script
with `--out docs/figures`. Everything in it is simulated: the sensor noise is a placeholder
(one resolution step of an ATI Mini40 SI-40-2 per axis), and the mesh is a coarse one.

Blender animations of the three motions are in [`docs/animations`](docs/animations)
(`axial_pull.mp4`, `pull_with_twist.mp4`, `optimized.mp4`). They are made by

```bash
uv run python -m diff_mat_char.experiment_design.animate --azimuth 305 --set ground_drop=0
```

which simulates each motion, writes it with diff-vbd's `export_simulation_npz`, and renders it
with the group's Blender renderer (`research/viz`: BlenderToolbox, Cycles). That renderer and
its Blender environment are not in this repository or the submodule; the script looks for them
at `~/nedo-runs/viz/src` and `~/nedo-runs/viz/env/bin/python`, or wherever `--renderer-src` and
`--renderer-python` (or `DMC_RENDERER_SRC` and `DMC_RENDERER_PYTHON`) point.

To design a trajectory yourself (about fifteen minutes):

```bash
uv run python -m diff_mat_char.experiment_design.optimize --out runs/my_design.json
```

Pieces, in the order they build on each other: `specimen` and `meshing` (the bar as a diff-vbd
problem, from STEP CAD), `trajectory` (the pose spline), `rollout` and `observations` (time
stepping and the sensor's wrench), `sensitivities` (d wrench / d parameters, through
diff-vbd's `tangent_step`), `information` and `estimate` (Fisher information and Gauss-Newton
recovery), `optimize`, `demo`. How each was checked, with numbers, is in
[`docs/thrust1-progress.md`](docs/thrust1-progress.md).

```bash
uv run pytest tests/test_experiment_design_*.py -m "not slow"    # about three minutes on the GPU
```

## Information-optimal specimen design

The specimen no longer has to be a bar. Its shape is designed, alone or together with the
fixture trajectory, for the same criterion as the trajectory: the log-determinant of the
Fisher information that the six-axis wrench record carries about (mu, lam). The optimizer
does not know what describes the shape. A geometry *backend*
([`backend.py`](src/diff_mat_char/geometry_design/backend.py)) offers design variables, a
simulation specimen for the current design, the pull-back of a gradient in nodal rest
positions to its variables, its own penalties and hard checks, and a conforming solid meshed
afresh for validation. The information adjoint, the merit, the step control and the
validation logic are shared.

| Backend | What the design variables are | Variables |
|---|---|---|
| Spline sections ([`parametric.py`](src/diff_mat_char/geometry_design/parametric.py)) | cubic B-splines along the axis for the section's semi-axes, centre offsets and twist; a smooth map of the bar | 40 |
| Free-form deformation ([`ffd.py`](src/diff_mat_char/geometry_design/ffd.py)) | displacements of a 4 x 4 x 10 B-spline control lattice around the bar | 288 |
| Neural SDF ([`sdf.py`](src/diff_mat_char/geometry_design/sdf.py)) | weights of a network correcting the bar's distance field: piecewise-differentiable shape optimization with periodic remeshing | 2,273 |
| Density ([`density.py`](src/diff_mat_char/geometry_design/density.py), [`topology.py`](src/diff_mat_char/geometry_design/topology.py)) | one density per element of a fixed 5 mm background mesh of the 30 x 30 x 80 mm envelope (filter, projection, SIMP on stiffness and mass) | 2,592 |

### The rules every number here obeys

- **Equal volume.** Every design has the bar's volume to within 0.5% (measured: 0.07% or
  less). Nothing is gained by adding material.
- **Identical mounting.** The two 20 x 20 mm bonded faces and the 10 mm zones behind them
  are the bar's, in every backend.
- **Identical limits.** The rig's wrench, speed and acceleration limits; largest principal
  stretch 1.5; a stretch averaged over 5 mm, limit 1.5, everywhere including the mounting
  zones; peel and shear traction on the bonded faces, 0.65 MPa each; 4 mm minimum feature;
  30 x 30 mm envelope; one connected body. A design outside any of them on any mesh is
  marked, not quoted as a result.
- **Quadratic tetrahedra, fresh meshes.** Linear tets lock at nu = 0.45 and are used for no
  number here. Designs are optimized on a 5 mm mesh; every reported number is a mean and
  standard deviation over meshes the optimizer never saw: five at 2.5 mm and at least three
  at 1.8 mm (six or more for the bar under its best trajectory, the primary candidate and
  every design compared with it; the count is in the table).
- **A density design counts only as its solid.** Intermediate density cannot be made. The
  density field is thresholded to the bar's volume, its surface extracted and meshed
  conformingly ([`solid.py`](src/diff_mat_char/geometry_design/solid.py)), and that solid is
  judged like every other design. The density model's own log det is shown only to state
  the gap.

### Results

log det of the Fisher information; +- is the standard deviation over fresh meshes, the number
of 1.8 mm meshes is in brackets. "Gain" is over the bar under its best trajectory at 1.8 mm.
Record: [`assets/designs/t4_comparison.json`](assets/designs/t4_comparison.json) and
[`docs/figures/thrust4_ablation.json`](docs/figures/thrust4_ablation.json).

| Design | Variables | 2.5 mm (5 meshes) | 1.8 mm | Gain | Inside every limit |
|---|---|---|---|---|---|
| Bar, Thrust 1's trajectory | 0 | 28.433 +- 0.007 | 28.426 +- 0.051 (3) | -2.20 | yes |
| Bar, its best trajectory | 0 | 30.598 +- 0.003 | 30.628 +- 0.004 (6) | 0 | yes |
| Spline sections, shape only | 40 | 30.989 +- 0.012 | 31.004 +- 0.007 (3) | +0.38 | yes |
| Free-form deformation, shape only | 288 | 30.992 +- 0.006 | 31.011 +- 0.021 (6) | +0.38 | yes |
| Free-form deformation, shape only, made again | 288 | 31.056 +- 0.010 | 31.113 +- 0.111 (8) | +0.49 | yes |
| Neural SDF, shape only | 2,273 | 31.299 +- 0.016 | 31.296 +- 0.014 (3) | +0.67 | yes |
| Spline sections, joint | 40 | 31.252 +- 0.007 | 31.273 +- 0.013 (3) | +0.64 | marginal: stretch 1.511 on 1 of 7 meshes at 1.8 mm, 1.502 on 1 of 7 at 2.5 mm |
| **Free-form deformation, joint: the primary candidate** | 288 | **31.463 +- 0.005** | **31.519 +- 0.056 (6)** | **+0.89** | yes, on all 11 meshes |
| Free-form deformation, joint, made again | 288 | 31.523 +- 0.006 | 31.571 +- 0.069 (9) | | **no**: stretch 1.594 on 1 of 9 meshes at 1.8 mm |
| Free-form deformation, joint, the primary candidate continued | 288 | 30.781 +- 0.005 | 30.796 +- 0.008 (6) | +0.17 | yes |
| Free-form deformation, shape only, widened range | 288 | 30.963 +- 0.003 | 30.980 +- 0.014 (6) | +0.35 | yes |
| Free-form deformation, joint, widened range | 288 | 31.836 +- 0.119 | 31.917 +- 0.181 (6) | | **no**: stretch 2.22 and 1.54 on 2 of 6 meshes at 1.8 mm |
| Free-form deformation, joint, the primary candidate continued, widened range | 288 | 31.980 +- 0.292 | 32.126 +- 0.321 (6) | | **no**: stretch 2.05 to 2.76 on all 6 meshes at 1.8 mm, 1.52 on 1 of 5 at 2.5 mm |
| Bar, its best trajectory, rigid bond and stretch 2.5 (search from Thrust 1's trajectory) | 0 | 29.343 +- 0.003 | 29.379 +- 0.019 (6) | -1.25 | yes; the search stalled |
| Bar, its best trajectory, rigid bond and stretch 2.5 (search from the earlier best) | 0 | 30.714 +- 0.017 | 30.737 +- 0.016 (6) | +0.11 | yes, on all 11 meshes |
| Free-form deformation, joint, rigid bond and stretch 2.5 | 288 | 32.112 +- 0.433 | 31.854 +- 0.123 (6) | | **no**: Fy at 102.2 to 102.7% on 4 of 6 meshes at 1.8 mm, 100.2% on 1 of 5 at 2.5 mm |
| Free-form deformation, joint, rigid bond and stretch 2.5, trajectory shrunk to 0.98 | 288 | 31.678 +- 0.329 | 31.744 +- 0.239 (6) | | **no**: Fy at 100.1% and stretch 2.61 on 1 of 6 meshes at 1.8 mm |
| Neural SDF, joint | 2,273 | 31.933 +- 0.033 | 32.397 +- 0.413 (3) | | **no**: stretch 2.0 to 2.4 at 1.8 mm |
| Bar, reconstructed from its density field (control) | 0 | 30.533 +- 0.015 | 30.509 +- 0.032 (3) | -0.12 | yes |
| Density, shape only, as a solid | 2,592 | 30.589 +- 0.040 | 30.620 +- 0.063 (3) | -0.01 | marginal: stretch 1.574 on 1 of 6 meshes at 1.8 mm |
| Density, joint, as a solid | 2,592 | 30.747 +- 0.036 | 30.851 +- 0.147 (3) | | **no**: stretch 1.51 to 1.60 on 5 of 8 fresh meshes |
| Density, joint, as a solid, trajectory shrunk to 0.96 | 2,592 | 30.387 +- 0.017 | 30.456 +- 0.060 (3) | -0.17 | **no**: stretch 1.59 on 2 of 5 meshes at 2.5 mm |

"Shape only" is the shape under the bar's best trajectory; "joint" is shape and trajectory
optimized together by alternation. "Made again" and "continued" are the runs with the shape
phase steered by the gradient of the safety limits ([below](#steering-the-shape-by-the-safety-limits));
"widened range" are the same runs after the lattice's range was widened
([below](#widening-the-lattices-range)). The "rigid bond and stretch 2.5" rows were made and
are judged under different limits from every other row
([below](#a-rigid-bond-and-a-stretch-limit-of-25)): no limit on peel or shear, and a stretch
limit of 2.5 where the others have 1.5.

### The primary candidate

The free-form-deformation joint design
([`assets/designs/t4_ffd_joint.npz`](assets/designs/t4_ffd_joint.npz), `designs.PRIMARY`) is
the design to build: the highest log det among the designs that are inside every limit on
every mesh on record. Over six fresh 1.8 mm meshes it reads 31.519 +- 0.056 against the bar's
30.628 +- 0.004; its lowest reading clears the bar's highest by 0.85. Its margins on those 11
meshes: pointwise stretch 1.44 to 1.47 (limit 1.5), averaged stretch 1.43 (1.5), shear 0.59 to
0.63 MPa (0.65), and **peel 0.615 to 0.641 MPa (0.65): 98.6% of the limit at 1.8 mm**, the
tightest. Peel still rises by about 3.6% per mesh refinement, so on a finer mesh this design
would probably read over 0.65; that limit has no bond-strength data behind it.

Its surface, as the bar's surface carried by the design's map (57,600 triangles, mm, z along
the bar), is [`assets/designs/primary_candidate.stl`](assets/designs/primary_candidate.stl),
with the fixture trajectory and the measured controls beside it
(`.trajectory.json`, `.report.json`; [`manufacture.py`](src/diff_mat_char/geometry_design/manufacture.py)):

| Control | Measured | Limit |
|---|---|---|
| Thinnest wall | 19.28 mm | at least 4 mm |
| Largest control-point displacement | 5.40 mm | at most 12 mm (the backend's range; 6 mm when the design was made) |
| Largest displacement gradient | 0.383 | at most 0.5 (the backend's range) |
| Largest surface displacement | 2.59 mm | reported |
| Clearance to the 30 x 30 mm envelope | 2.95 mm | at least 0 |
| Volume enclosed by the exported surface | 1.000005 of the bar's | within 0.5% |
| Motion of the mounting zones | 0 | 0 |
| Smallest determinant of the map | 0.735 | above 0: one body, no fold |
| Open edges of the exported surface | 0 | 0: closed |

It is a gentle shape: the section is bent and sheared along the span by at most 2.6 mm and no
wall is thinner than 19.3 of the bar's 20 mm. Not measured: curvature, draft or parting for
moulding, and how much information is lost to manufacturing error.

### Steering the shape by the safety limits

The averaged stretch and the peel and shear tractions on the bonded faces are hard maxima
over elements, face nodes and time steps, so until now the shape optimizer could only be
charged for them after a trial, without a gradient.
[`safety_gradient.py`](src/diff_mat_char/geometry_design/safety_gradient.py) writes each as a
smooth maximum (a log-sum-exp) with derivatives in the deformed states and in the rest
positions, and the existing cost hook of the information adjoint carries them to the design
variables; nothing in the solver changed. With `Options.safety_gradient` the shape phase
charges these smooth measures beyond 90% of each limit inside the objective it
differentiates. The hard limits are still judged with the exact measures on fresh meshes.

What was checked:

- **The smooth maximum sits 0.013 to 0.022 of a limit above the exact one**, on the bar and
  on the primary candidate, at 5 and 2.5 mm alike (sharpness 160, chosen from that
  measurement). It never reads below the exact maximum.
- **The averaging neighbourhoods can be frozen per mesh.** Rebuilding them after up to 1 mm
  of boundary motion changes the smooth stretch by at most 8e-9, because the stretch peaks at
  the mount edge, which no design moves.
- **The derivative is right.** Against finite differences of full rollouts, pulled back to
  the 288 lattice variables, the three measures agree to 4.4e-6 or better on the bar and on
  the candidate's shape (the information gradient's own test allows 2e-4). Along the
  optimizer's own steps the predicted and realized changes agree to the digits recorded.
- **The weight comes from a measurement**: the information gradient is 4 to 7 times the size
  of each safety measure's, so a weight of 30 makes the charge's gradient as large as the
  information's when a measure reaches its limit.

What it did to the designs in the range they were made in: **nothing.** The three free-form-deformation runs were repeated
with it (the shape from the bar, the joint design from the bar, and the primary candidate
continued).

- The geometry phase of both joint runs gained 0.000 (0.02 without the gradient). In every
  geometry phase the trials were turned back by the lattice's own range, a bound of 6 mm on
  control-point displacement that the candidate sits against at 5.40 mm, not by a safety
  limit; in the run from the bar the safety measures were below 90% of their limits the whole
  time, so the charge and its gradient were zero.
- The joint design made again reads 0.05 to 0.06 above the candidate at both mesh sizes, and
  is over the pointwise stretch limit on one of its nine 1.8 mm meshes (1.594), so it does
  not replace it. The shape made again reads 0.06 above the earlier shape at 2.5 mm. Neither
  difference is the gradient's doing: these are two runs of one procedure on different
  meshes, and 0.05 to 0.06 is its run-to-run spread.
- The candidate continued came out 0.7 lower: its geometry phase kept nothing, and its
  trajectory phase, working on one 5 mm mesh that read the candidate's own trajectory 7% over
  the shear limit, pulled the trajectory back. Two 5 mm meshes of that one design read 0.90
  and 0.98 of a limit.

So the safety limits bind the trajectory, and the lattice's range binds the shape. The
gradient is in place for a backend or a range where safety is what stops the shape.

### Widening the lattice's range

Two things held the free-form deformation's shape, neither of them a measured limit: the 6 mm
bound on control-point displacement, and a penalty on the displacement gradient that used a
norm reading 0.462 where the measured quantity (the spectral norm, bounded by 0.5 against
element inversion) was 0.383. The displacement bound is now 12 mm, where the envelope and
feature checks take over, and the penalty follows the spectral norm; the inversion bound of
0.5 is unchanged. The safety gradient is the optimizer's default. The three runs were then
repeated (`t6_*`):

- **The geometry phase now does work**: +0.66 on the validation meshes in the joint run from
  the bar (30.680 to 31.339) and +0.32 in the run continued from the candidate, against 0.000
  in the earlier range.
- **Neither joint design is inside every limit at 1.8 mm.** From the bar: 31.917 +- 0.181,
  stretch 2.22 and 1.54 on two of six meshes. Continued from the candidate: 32.126 +- 0.321,
  stretch 2.05 to 2.76 on all six. Both passed on their own three 2.5 mm meshes. The failure
  is the local collapse at the mount edge that only the finer mesh resolves, which took the
  neural and spline-section joint designs before. The continued design sits at a displacement
  gradient of 0.499: the inversion bound is what holds it now.
- **Shrinking the trajectory does not rescue the design from the bar** before it falls below
  the candidate: at scales 0.98, 0.96, 0.94 and 0.92 it read 31.76, 31.61, 31.51 and 31.24 on
  three 1.8 mm meshes each and was over the stretch limit every time (the repair was stopped
  there).
- **The shape alone came out no better**: 30.980 +- 0.014 against 31.011 and 31.113 for the
  two shapes made in the earlier range.

So the primary candidate is unchanged. The wider range buys information that the pointwise
stretch limit at the mount edge then takes back; what would be needed is a shape phase that
sees that limit on a mesh fine enough to resolve it.

### A rigid bond and a stretch limit of 2.5

Two decisions of the user's (2026-12-24), from the rig: the glued joint has held at loads well
above those modelled here, so the bond is treated as rigid (peel and shear on the bonded
faces are measured and reported but limit nothing); and a specimen is loaded fewer than ten
times, so the stretch limit is 2.5, pointwise and averaged. These are now the default limits
(`constraints.LIMITS`); every earlier design stays in the record judged under the limits it
was made under (`constraints.BONDED`: stretch 1.5, peel and shear 0.65 MPa).
[`docs/silicone-40a-limits.md`](docs/silicone-40a-limits.md) estimates about 2.0 for a single
pull, and the material model's stiffness is constant where the data sheet's about doubles by
a stretch of 2.5: above about 1.5 the model's forces are low. The bar's trajectory and the
free-form-deformation joint design were made again under these limits (`t7_*`):

- **The bar gains 0.11**: 30.714 +- 0.017 and 30.737 +- 0.016, inside every limit on all 11
  meshes. The gain comes from the bond limits going: its stretch stays at 1.41 to 1.43 and
  its peel rises to 0.58 to 0.60 MPa. This search started from the earlier best trajectory,
  which the looser limits also admit; a search from Thrust 1's trajectory stalled against the
  Fx limit at 29.34. The trajectory search is local and its result depends on its start.
- **The geometry phase did more than in any earlier run**: +0.74 on the validation meshes
  (30.413 to 31.153).
- **The joint design is not inside every limit**, and the limit it breaks is a force, not
  stretch or the bond: Fy at 102.2 to 102.7% on four of six meshes at 1.8 mm. With its
  trajectory shrunk to 0.98 on 1.8 mm meshes it passed its three meshes and then read Fy at
  100.1% and a stretch of 2.61 on one of six fresh ones; its lowest reading at 2.5 mm
  (31.504) is also not clear of the candidate's highest by the claim rule.
- **The design answers in two ways, depending on the mesh.** On 5 of its 11 meshes the
  pointwise stretch is 1.51 to 1.55 and Fy is at 95% of its limit; on the other 6 the stretch
  is 1.96 to 2.31 and Fy at 95 to 103%. log det varies by up to 1.0 between meshes at 2.5 mm.
  The averaged stretch is 1.46 to 1.49 on every mesh: the high stretch is local. The same
  split showed in the widened-range designs. Its cause was not examined; if the simulated
  response is switching between two states, the specimen may do so on the rig.
- **The stretch limit of 2.5 was not what bound.** On the optimization mesh the stretch
  stayed at 1.43 to 1.46 through the geometry phase and the force limits were active.

So the primary candidate is unchanged under these limits too: it is inside them, and it is
above the bar made under them by the claim rule (lowest 31.45 against the bar's highest
30.76).

### What was shown, and the control each claim survived

1. **A designed shape is more informative than the bar under the same trajectory, at equal
   volume.** All three shape backends, both mesh sizes, inside every limit: +0.38 (spline
   sections), +0.38 (free-form deformation), +0.67 (neural SDF) against mesh scatter of
   0.004 to 0.021. Controls survived: equal volume; quadratic elements; fresh meshes at two
   sizes; the averaged stretch and bonded-face limits.
2. **A joint design is more informative than the best trajectory on the bar and than the
   shape alone, for the free-form-deformation backend.** +0.89 over the bar's best trajectory
   and +0.51 over its own shape under that trajectory, at 1.8 mm (six meshes each), with
   margin on the stretch limit (1.44 to 1.47). Same controls. Nearly all of the joint gain
   over the shape alone comes from re-optimizing the trajectory for the shape.
3. **Forty spline variables do as well as 288 lattice variables for the shape alone**
   (30.989 +- 0.012 against 30.992 +- 0.006). As joint designs the lattice is 0.21 to 0.25
   ahead and keeps margin on the stretch limit where the spline design has none.
4. **The neural SDF earns its place as a shape, and only there.** Its shape under the bar's
   trajectory is 0.3 ahead of both other backends, outside the noise.

### Which representation earns its place

Per unit of complexity the spline sections give the most: 40 variables buy +0.64 as a joint
design (+0.38 as a shape), and the free-form deformation's 288 buy +0.89 (+0.38). The
lattice's extra 248 variables are worth nothing for the shape alone and 0.21 to 0.25 for the
joint design, with margin on the stretch limit that the spline design lacks: the
free-form-deformation joint design is the one to build. The neural SDF's 2,273 weights buy
0.3 more as a shape and nothing usable as a joint design; the density field's 2,592
variables buy nothing. Inside the noise: spline sections against free-form deformation as
shapes, and the fixed-trajectory density solid against the bar. Optimization cost was 2 to
4 hours for each joint design on one RTX 4090, and about 2.7 hours for the density designs
with their reconstruction.

### What failed, and what the bar still wins

- **The neural SDF joint design fails at 1.8 mm.** It passed validation at 2.5 mm (31.93,
  inside every limit) and at 1.8 mm reads a largest stretch of 2.0 to 2.4: a handful of
  elements at one corner where the moving mount meets the free surface are crushed
  mid-trajectory, and neither the 5 mm optimization mesh nor the 2.5 mm validation meshes
  resolve it. Shrinking its trajectory until it is inside every limit leaves 30.52, below
  the bar. The neural route for joint designs was abandoned at that point; its numbers stay
  in the table as measured.
- **Validation at 2.5 mm does not certify a joint design against the pointwise stretch limit
  at the mount edge.** One of three joint designs passed it and failed at 1.8 mm; a second
  sits on the limit. Designs are now checked, and their trajectories repaired, at 1.8 mm
  (`designs --mode joint_fine`).
- **Topology optimization gained nothing that survives as a solid.** In the density model
  the optimized fields read 31.34 (fixed trajectory) and 32.26 (joint) against 30.79 for the
  bar as a density field, with 98% of the elements black or white, the volume on the bar's
  and the merit rising within every continuation stage. As conforming solids they read 30.62
  and 30.85 at 1.8 mm: gaps of 0.7 and 1.4 between the model and the thing it models.
  - The fixed-trajectory solid is level with the bar (-0.01, inside its mesh scatter of
    0.04 to 0.06) and sits on the stretch limit (over it on 1 of 6 meshes at 1.8 mm).
  - The joint solid is 0.15 to 0.22 above the bar but over the stretch limit on 5 of 8 fresh
    meshes; with its trajectory shrunk by 4% it is 0.17 to 0.21 below the bar and still over
    the limit on 2 of 5 meshes at 2.5 mm. Neither version is a result.
  - The two fields are nearly the bar (the joint field differs from the fixed-trajectory one
    in one element of 3,456). The density-model gain comes from the 2% of near-threshold
    elements: at the sharpest projection, changes of a few hundredths in a handful of
    densities move the model's log det by more than 1.
  - Reconstruction itself costs 0.07 to 0.12 (the control row): the bar put through the same
    thresholding and smoothing comes back with rounded edges.
  - This is one density formulation on one 5 mm grid (filter radius 7.5 mm, SIMP exponent 3,
    the same factor on stiffness and mass). A finer grid, a robust formulation, or a
    stretch constraint posed on the solid were not tried.

### Still not established

- Anything physical. Every number is simulated; no specimen has been made or tested.
- The limits themselves. The averaging radius (5 mm), the averaged-stretch limit (1.5), the
  bonded-face limits (0.65 MPa, with no bond-strength data behind them), the 4 mm feature and
  the sensor noise model are assumptions.
- Sensitivity of the ranking to the noise model and to the assumed material (E = 1.31 MPa,
  nu = 0.45, stable Neo-Hookean); whether the designs still help when the material model is
  wrong (model form); how much of each backend's design space the optimizer explored. All
  deferred.
- nu = 0.49. log det is not mesh-converged there with either element; everything here is at
  0.45.
- Global optimality. The optimizers are local and the shape gradient's linear range is short
  (under 0.5 mm of boundary motion). The one design made twice, the free-form deformation,
  came out 0.05 to 0.06 apart between the two runs, as a shape and as a joint design: that is
  the only measure of run-to-run spread here, and differences of that size between designs
  that were each made once are not established.
- A design from the widened free-form-deformation range that is inside every limit at
  1.8 mm. The two joint designs made there read 0.3 to 0.6 above the candidate and break the
  pointwise stretch limit at the mount edge; one of them, with its trajectory shrunk on
  1.8 mm meshes, was still over the limit at a scale of 0.92, where it read 31.24, below the
  candidate. Why their readings fall in two groups about 0.2 to 0.4 apart from mesh to mesh
  was not examined.
- That steering the shape by the safety limits helps. The gradient is verified and is now the
  optimizer's default; no design made with it is both better than the candidate and inside
  every limit.
- The limits themselves. [`docs/silicone-40a-limits.md`](docs/silicone-40a-limits.md) is an
  engineering estimate for Formlabs Silicone 40A from published data: it supports a stretch
  limit of 1.5 for repeated loading and about 2.0 for one pull, and puts the peel and shear
  limits near 0.60 MPa (0.5 to 0.7, depending on the adhesive). The limits now in the code
  are the user's decisions from the rig (no bond limit, stretch 2.5); no bond strength and no
  stretch to failure were measured here.
- The model above a stretch of about 1.5. The material model's stiffness is constant; the
  data sheet's rises about twofold by 2.5. Designs that use the higher limit are simulated
  with forces that are too low there.
- A design made under the rigid-bond limits that is inside them on every mesh, and why the
  joint designs' response falls in two groups from mesh to mesh.
- The primary candidate's peel margin: 0.009 MPa at 1.8 mm, on a measure that still rises
  with refinement, against an assumed limit.
- The scatter at 1.8 mm. Every free-form-deformation design shows an occasional reading 0.1
  to 0.3 above the rest (one in six to nine meshes), which is most of its standard
  deviation there; one of them came with a stretch over the limit. Its cause was not
  examined.
- A neural SDF joint design with its trajectory re-optimized under 1.8 mm validation: not
  attempted.
- That density-based topology optimization cannot help here. What was shown is that this
  formulation did not, and that its density model was not a usable predictor of the solid.
- A handful of meshes does not certify a design against a pointwise limit: two repairs
  passed on their three meshes and the next fresh meshes read over the stretch limit, and
  the free-form-deformation joint design made again passed 13 of its 14 meshes.
  The pointwise stretch at the mount edge is not mesh-converged. The primary candidate has
  passed 11.
- Not attempted at all: classical level-set evolution with topological derivatives;
  unfitted or SDF-native mechanics; physical experiments.

### Running it

Needs what the experiment-design demonstration needs, plus the
[fTetWild](https://github.com/wildmeshing/fTetWild) binary, which meshes the shapes: build it
and put it at `~/.local/bin/fTetWild`, or point `DMC_FTETWILD` at it.

```bash
uv run python -m diff_mat_char.geometry_design.demo                 # half an hour to an hour
uv run python -m diff_mat_char.geometry_design.demo --all           # also the shape-only designs
uv run python -m diff_mat_char.geometry_design.demo --edge-length 1.8   # the finer check; several times slower
```

The demonstration meshes every committed design afresh with quadratic tetrahedra at 2.5 mm
(two meshes each by default), simulates its trajectory, and prints PASS or FAIL per design for
each control: `volume` (the bar's to 0.5%), `mounts` (unchanged), `geometry` (one body, inside
the envelope, no feature under 4 mm), `rig` (wrench, speed, acceleration), `stretch` (at most
1.5) and `safety` (averaged stretch, peel, shear). It then prints PASS or FAIL for each claim
above, where one design beats another only if it passes every control on every mesh, is inside
every limit on every mesh of the committed comparison, and its lowest log det clears the
other's highest by twice the mesh scatter on record for the two. It writes
`runs/geometry_design_demo/geometry_design_demo.json`. Expect FAIL where this section reports
a failure: the density designs against the bar, the neural SDF and spline-section joint designs
(outside the stretch limit on record), the free-form-deformation joint design made again
against the primary candidate (outside the stretch limit on record) and the candidate
continued against the candidate (lower), and at 1.8 mm the neural SDF joint design's stretch
control. It also prints the primary candidate's verdict against the bar and its
manufacturability controls. Numbers move by a few hundredths between runs because the mesher
is not reproducible.

The committed designs are in [`assets/designs`](assets/designs) (`t4_*`; `t5_*` for the
runs steered by the safety gradient; `t6_*` for those in the widened range; `t7_*` for those
under the rigid-bond limits). The `t4_*` and
`t5_*` designs were made with a 6 mm bound on control-point displacement and a tighter
penalty on the displacement gradient, so the commands below no longer reproduce them: a run
today works in the widened range. To make designs again (hours each on one RTX 4090; the
table above took about a day and a half):

```bash
uv run python -m diff_mat_char.geometry_design.designs --bar-trajectory                  # the bar's best trajectory
uv run python -m diff_mat_char.geometry_design.designs --backend sections --mode shape   # also ffd, neural
uv run python -m diff_mat_char.geometry_design.designs --backend ffd --mode joint
uv run python -m diff_mat_char.geometry_design.topology                                  # the density field
uv run python -m diff_mat_char.geometry_design.topology --joint                          # ... alternated with the trajectory
uv run python -m diff_mat_char.geometry_design.designs --topology-solid shape            # its solid, repaired at 1.8 mm; also joint
uv run python -m diff_mat_char.geometry_design.designs --backend ffd --mode shape --steered            # with the safety gradient; also joint
uv run python -m diff_mat_char.geometry_design.designs --backend ffd --mode joint_continued --steered  # the primary candidate continued
uv run python -m diff_mat_char.geometry_design.designs --backend ffd --mode joint --steered --tag t6   # saved as t6_...: the widened range
uv run python -m diff_mat_char.geometry_design.designs --bar-trajectory --tag t7 --from-best            # the bar under the rigid-bond limits
uv run python -m diff_mat_char.geometry_design.designs --backend ffd --mode joint --tag t7             # saved as t7_...: rigid bond, stretch 2.5; then --mode joint_fine
uv run python -m diff_mat_char.geometry_design.designs --compare                         # every saved design, fresh meshes, two sizes
uv run python -m diff_mat_char.geometry_design.designs --extend 6                        # more 1.8 mm meshes for the candidate and the bar
uv run python -m diff_mat_char.geometry_design.designs --ablation                        # the table
uv run python -m diff_mat_char.geometry_design.manufacture                               # the candidate's surface, trajectory and controls (no GPU)
uv run python -m diff_mat_char.geometry_design.safety_gradient --gap --freezing          # the two measurements behind the smooth safety measures
```

Blender animations of the bar, the spline-section and free-form-deformation designs and the
density designs' solids (one `.mp4` per design in the output folder; `--designs` picks some):

```bash
uv run python -m diff_mat_char.geometry_design.animate --thrust4 --out runs/thrust4_animations
```

How each piece was checked, with numbers, is in
[`docs/thrust5-progress.md`](docs/thrust5-progress.md) (the primary candidate and the safety
gradient), [`docs/thrust4-progress.md`](docs/thrust4-progress.md) (the backends and the table),
[`docs/thrust3-progress.md`](docs/thrust3-progress.md) (the objective: element choice, mesh
convergence, the gradient under remeshing) and
[`docs/thrust2-progress.md`](docs/thrust2-progress.md) (the first neural-SDF co-design).

```bash
uv run pytest tests/test_geometry_design_*.py    # GPU; over an hour
```

### The earlier co-design result (superseded)

An earlier version of this section reported a neural-SDF joint design at 31.75 against 31.35
for the bar ([`docs/figures/geometry_design_demo.png`](docs/figures/geometry_design_demo.png),
animations in [`docs/animations`](docs/animations), script `geometry_design.demo_thrust2`). Those numbers were computed on linear
tetrahedra, which lock at nu = 0.45, and the shape carried 108% of the bar's volume. They are
kept for the record and are replaced by the table above.

## Fitting models to `disp_smoothed.csv`

```bash
# Neo-Hookean (1 param)
uv run dmc-fit --model nh --data examples/disp_smoothed.csv --n-samples 40 --nu 0.45

# Mooney-Rivlin (3 params)
uv run dmc-fit --model mr --data examples/disp_smoothed.csv --n-samples 40 --nu 0.45

# Mooney-Rivlin 2-parameter with free bulk (3 optim params: c1, c2, k)
uv run dmc-fit --model mr2 --data examples/disp_smoothed.csv --n-samples 40 --nu 0.45

# Neural Material / ICNN (~400 params, GPU recommended)
uv run dmc-fit --model nn --data examples/disp_smoothed.csv --n-samples 40 --nu 0.45 --optimizer adam --lr 1e-3 --maxiter 200
```
