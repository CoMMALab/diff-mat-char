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
  standard deviation over meshes the optimizer never saw: five at 2.5 mm and three at
  1.8 mm.
- **A density design counts only as its solid.** Intermediate density cannot be made. The
  density field is thresholded to the bar's volume, its surface extracted and meshed
  conformingly ([`solid.py`](src/diff_mat_char/geometry_design/solid.py)), and that solid is
  judged like every other design. The density model's own log det is shown only to state
  the gap.

### Results

log det of the Fisher information; +- is the standard deviation over fresh meshes. "Gain" is
over the bar under its best trajectory at 1.8 mm. Record:
[`assets/designs/t4_comparison.json`](assets/designs/t4_comparison.json) and
[`docs/figures/thrust4_ablation.json`](docs/figures/thrust4_ablation.json).

| Design | Variables | 2.5 mm (5 meshes) | 1.8 mm (3 meshes) | Gain | Inside every limit |
|---|---|---|---|---|---|
| Bar, Thrust 1's trajectory | 0 | 28.433 +- 0.007 | 28.426 +- 0.051 | -2.21 | yes |
| Bar, its best trajectory | 0 | 30.599 +- 0.003 | 30.632 +- 0.001 | 0 | yes |
| Spline sections, shape only | 40 | 30.989 +- 0.012 | 31.004 +- 0.007 | +0.37 | yes |
| Free-form deformation, shape only | 288 | 30.992 +- 0.007 | 31.006 +- 0.016 | +0.37 | yes |
| Neural SDF, shape only | 2,273 | 31.299 +- 0.016 | 31.296 +- 0.014 | +0.66 | yes |
| Spline sections, joint | 40 | 31.252 +- 0.007 | 31.273 +- 0.013 | +0.64 | marginal: stretch 1.511 on 1 of 7 meshes at 1.8 mm, 1.502 on 1 of 7 at 2.5 mm |
| **Free-form deformation, joint** | 288 | **31.463 +- 0.005** | **31.531 +- 0.077** | **+0.90** | yes |
| Neural SDF, joint | 2,273 | 31.933 +- 0.033 | 32.397 +- 0.413 | | **no**: stretch 2.0 to 2.4 at 1.8 mm |
| Bar, reconstructed from its density field (control) | 0 | 30.533 +- 0.015 | 30.509 +- 0.032 | -0.12 | yes |
| Density, shape only, as a solid | 2,592 | 30.589 +- 0.040 | 30.620 +- 0.063 | -0.01 | marginal: stretch 1.574 on 1 of 6 meshes at 1.8 mm |
| Density, joint, as a solid | 2,592 | 30.747 +- 0.036 | 30.851 +- 0.147 | | **no**: stretch 1.51 to 1.60 on 5 of 8 fresh meshes |
| Density, joint, as a solid, trajectory shrunk to 0.96 | 2,592 | 30.387 +- 0.017 | 30.456 +- 0.060 | -0.18 | **no**: stretch 1.59 on 2 of 5 meshes at 2.5 mm |

"Shape only" is the shape under the bar's best trajectory; "joint" is shape and trajectory
optimized together by alternation.

### What was shown, and the control each claim survived

1. **A designed shape is more informative than the bar under the same trajectory, at equal
   volume.** All three shape backends, both mesh sizes, inside every limit: +0.37 (spline
   sections), +0.37 (free-form deformation), +0.66 (neural SDF) against mesh scatter of
   0.001 to 0.016. Controls survived: equal volume; quadratic elements; fresh meshes at two
   sizes; the averaged stretch and bonded-face limits.
2. **A joint design is more informative than the best trajectory on the bar and than the
   shape alone, for the free-form-deformation backend.** +0.90 over the bar's best trajectory
   and +0.53 over its own shape under that trajectory, at 1.8 mm, with margin on the stretch
   limit (1.46 to 1.47). Same controls. Nearly all of the joint gain over the shape alone
   comes from re-optimizing the trajectory for the shape.
3. **Forty spline variables do as well as 288 lattice variables for the shape alone**
   (30.989 +- 0.012 against 30.992 +- 0.007). As joint designs the lattice is 0.21 to 0.26
   ahead and keeps margin on the stretch limit where the spline design has none.
4. **The neural SDF earns its place as a shape, and only there.** Its shape under the bar's
   trajectory is 0.3 ahead of both other backends, outside the noise.

### Which representation earns its place

Per unit of complexity the spline sections give the most: 40 variables buy +0.64 as a joint
design (+0.37 as a shape), and the free-form deformation's 288 buy +0.90 (+0.37). The
lattice's extra 248 variables are worth nothing for the shape alone and 0.21 to 0.26 for the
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
    meshes; with its trajectory shrunk by 4% it is 0.18 to 0.21 below the bar and still over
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
- Global optimality. Each design is one run from the bar; the shape gradient's linear range
  is short (under 0.5 mm of boundary motion), and the optimizers are local.
- A neural SDF joint design with its trajectory re-optimized under 1.8 mm validation: not
  attempted.
- That density-based topology optimization cannot help here. What was shown is that this
  formulation did not, and that its density model was not a usable predictor of the solid.
- Three or five meshes do not certify a design that sits on a pointwise limit: two repairs
  passed on their three meshes and the next fresh meshes read over the stretch limit. The
  pointwise stretch at the mount edge is not mesh-converged.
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
(outside the stretch limit on record), and at 1.8 mm the neural SDF joint design's stretch
control. Numbers move by a few hundredths between runs because the mesher is not reproducible.

The committed designs are in [`assets/designs`](assets/designs) (`t4_*`). To make them again
(hours each on one RTX 4090; the table above took about a day):

```bash
uv run python -m diff_mat_char.geometry_design.designs --bar-trajectory                  # the bar's best trajectory
uv run python -m diff_mat_char.geometry_design.designs --backend sections --mode shape   # also ffd, neural
uv run python -m diff_mat_char.geometry_design.designs --backend ffd --mode joint
uv run python -m diff_mat_char.geometry_design.topology                                  # the density field
uv run python -m diff_mat_char.geometry_design.topology --joint                          # ... alternated with the trajectory
uv run python -m diff_mat_char.geometry_design.designs --topology-solid shape            # its solid, repaired at 1.8 mm; also joint
uv run python -m diff_mat_char.geometry_design.designs --compare                         # every saved design, fresh meshes, two sizes
uv run python -m diff_mat_char.geometry_design.designs --ablation                        # the table
```

Blender animations of the bar, the spline-section and free-form-deformation designs and the
density designs' solids (one `.mp4` per design in the output folder; `--designs` picks some):

```bash
uv run python -m diff_mat_char.geometry_design.animate --thrust4 --out runs/thrust4_animations
```

How each piece was checked, with numbers, is in
[`docs/thrust4-progress.md`](docs/thrust4-progress.md) (this section),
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
