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
  choosing the specimen's shape as well, a neural signed-distance field optimized together
  with the trajectory. See [the co-design demonstration](#geometry-and-trajectory-co-design).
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

## Geometry and trajectory co-design

```bash
uv run python -m diff_mat_char.geometry_design.demo --samples 10
```

Needs what the experiment-design demonstration needs, plus the
[fTetWild](https://github.com/wildmeshing/fTetWild) binary, which meshes the shapes: build it
and put it at `~/.local/bin/fTetWild`, or point `DMC_FTETWILD` at it. With `--samples 10` it
takes about seven minutes; the default 60 takes about half an hour. It writes
`runs/geometry_design_demo/geometry_design_demo.{png,json}` and prints a table and, for each
of the three claims below, PASS or FAIL.

The specimen no longer has to be a bar. Its shape is a neural signed-distance field: the
exact distance field of the 20 x 20 x 80 mm bar plus a small network's correction, switched
off within 10 mm of the two mounting faces so the bonded ends never change. The shape is
optimized for the same criterion as the trajectory, the log-determinant of the Fisher
information about (mu, lam), inside limits: the rig's wrench and motion limits, a largest
stretch of 1.5, a volume of 70% to 110% of the bar's, a 30 x 30 mm envelope, a 4 mm minimum
feature, one connected body. The script compares five designs:

- the bar under a **manual trajectory** (pull with twist) and under **Thrust 1's optimized
  trajectory**, as in the demonstration above;
- the bar under **its best trajectory**: Thrust 1's optimizer run again on the finer mesh
  used here (trajectory only);
- the **optimized shape** under Thrust 1's optimized trajectory (geometry only);
- the **joint design**: shape and trajectory optimized together, alternating the two.

![Bar, optimized shape and joint design](docs/figures/geometry_design_demo.png)

The committed figure and its data ([`docs/figures`](docs/figures)) are one run with
`--samples 200 --out docs/figures` (about 70 minutes). Standard errors are the Monte Carlo
ones, as a percentage of the parameter; the two right-hand columns are the same designs
averaged over several fresh meshes (five at 2.5 mm, three at 1.6 mm), from
[`assets/designs/joint_d_optimal.json`](assets/designs/joint_d_optimal.json):

| Design | log det, this run | error in mu | error in lam | log det, 2.5 mm meshes | log det, 1.6 mm meshes |
|---|---|---|---|---|---|
| Bar, manual trajectory | 25.17 | 0.067% | 1.63% | | |
| Bar, Thrust 1's optimized trajectory | 29.74 | 0.021% | 0.37% | 29.75 ± 0.03 | 29.13 ± 0.03 |
| Bar, its best trajectory | 31.35 | 0.014% | 0.21% | 31.40 ± 0.05 | 30.96 ± 0.01 |
| Optimized shape, Thrust 1's trajectory | 31.16 | 0.015% | 0.21% | 30.92 ± 0.09 | 30.50 ± 0.05 |
| Joint design | 31.75 | 0.012% | 0.16% | 31.69 ± 0.09 | 31.19 ± 0.05 |

The three claims, on this run:

1. **A designed shape is more informative than the bar under the same trajectory**: 31.16
   against 29.74.
2. **The joint design beats both the trajectory-only and the geometry-only designs**, with
   every design inside every limit: 31.75 against 31.35 and 31.16.
3. **Monte Carlo recovery matches the prediction**: for the three optimized designs the
   variance of the fits is within 9% of the Cramer-Rao bound (200 fits resolve 30%), and the
   fits fill the predicted region.

Every run meshes the shapes anew and the mesher is not reproducible, so log det of one design
moves by about 0.1 between runs (the optimized shape's mesh in this run was a favourable one:
31.16 against an average of 30.92). The averaged columns are the ones to quote.

What the optimizer does to the bar is modest: it thickens it towards the sensor end (the
cross-section grows by about 40% just before the mounting zone) within the volume cap. Most
of the improvement over Thrust 1's design comes from re-optimizing the trajectory on the finer
mesh; the shape adds a further 0.2 to 0.3 in log det on top of the best trajectory, which is
small but three to five times the scatter between meshes, at two mesh sizes. Every number is
simulated, with a placeholder noise model, on linear tetrahedra at a Poisson ratio of 0.45,
where log det itself still falls as the mesh is refined (compare the two columns).

Blender animations of the three optimized designs are in [`docs/animations`](docs/animations)
(`bar_best_trajectory.mp4`, `optimized_shape.mp4`, `joint_design.mp4`), made by

```bash
uv run python -m diff_mat_char.geometry_design.animate --azimuth 305 --set ground_drop=0
```

with the same renderer, found the same way, as the animations above.

The committed designs are in [`assets/designs`](assets/designs). To make them again (hours,
not minutes: the first is about one hour, the last about three):

```bash
uv run python -m diff_mat_char.geometry_design.optimize_geometry --updates 200 --evaluations 400   # shape, Thrust 1's trajectory
uv run python -m diff_mat_char.geometry_design.optimize_geometry --compare                          # ... against the bar, fresh meshes
uv run python -m diff_mat_char.geometry_design.codesign --bar-only --trajectory-evaluations 150      # the bar's best trajectory
uv run python -m diff_mat_char.geometry_design.codesign --rounds 2                                   # the joint design
uv run python -m diff_mat_char.geometry_design.codesign --compare                                    # all four, fresh meshes, two sizes
```

How it works, in the order the pieces build on each other: `sdf` (the field, its mask, volume
and Eikonal term), `extraction` and `tetmesh` (dual contouring with the field's own Hermite
data, then fTetWild: forward only, nothing is differentiated through them), `mesh_motion`
(between remeshes the mesh follows the field at fixed connectivity: boundary nodes slide to the
zero level set, interior nodes by harmonic extension; this is the differentiable map from the
network's weights to nodal coordinates), `shape_sensitivity` and `information_gradient` (the
derivative of log det with respect to the nodal rest coordinates: forward over the two
material parameters, reverse over the shape, through diff-vbd's `StepLinearization.pull`),
`constraints`, `optimize_geometry`, `codesign`, `demo`. How each was checked, with numbers, and
what is assumed, is in [`docs/thrust2-progress.md`](docs/thrust2-progress.md).

```bash
uv run pytest tests/test_geometry_design_*.py    # about half an hour on the GPU
```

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
