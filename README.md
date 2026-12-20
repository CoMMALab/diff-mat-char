# diff-mat-char

Inverse parameter fitting for hyperelastic materials via differentiable simulation.

The simulation backbone is [diff-vbd](https://github.com/vindou/diff-vbd), a differentiable
Vertex Block Descent solver, vendored as a git submodule under
[`external/diff-vbd`](external/diff-vbd) and installed editable into this project's
[uv](https://docs.astral.sh/uv/) environment.

Two things live here:

- **Experiment design** ([`src/diff_mat_char/experiment_design`](src/diff_mat_char/experiment_design)):
  choosing the six-DoF fixture trajectory that tells the most about a specimen's material
  parameters, on diff-vbd's `newton_mk` solver. See [the demonstration](#experiment-design-demonstration).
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
