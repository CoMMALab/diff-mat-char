# diff-mat-char

Inverse parameter fitting for hyperelastic materials via differentiable simulation.

The simulation backbone is [diff-vbd](https://github.com/vindou/diff-vbd), a differentiable
Vertex Block Descent solver, vendored as a git submodule under
[`external/diff-vbd`](external/diff-vbd) and installed editable into this project's
[uv](https://docs.astral.sh/uv/) environment.

> **Migration in progress.** The fitting code still runs on the in-house hex FEM engine
> while it is ported to diff-vbd. The last pre-migration commit is tagged `legacy-hex-fem`,
> and reference outputs from it are in [`tests/baselines`](tests/baselines).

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
