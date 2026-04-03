#!/usr/bin/env python3
"""Plot force-displacement results for a distilled PySR model.

Reads a PySR hall_of_fame.csv, constructs a DistilledMaterial for the
selected equation, runs a displacement-controlled FEM forward solve,
and produces a plot in the same style as plot_results.py.

Optionally overlays baseline models (NH, MR, NN) if fit_data JSON files
are provided.

Usage
-----
    # Plot the best PySR equation (lowest loss):
    python plot_distilled.py \\
        --hall-of-fame outputs/.../hall_of_fame.csv \\
        --D1 0.2487

    # Pick a specific complexity:
    python plot_distilled.py \\
        --hall-of-fame outputs/.../hall_of_fame.csv \\
        --D1 0.2487 --complexity 11

    # Overlay baseline models:
    python plot_distilled.py \\
        --hall-of-fame outputs/.../hall_of_fame.csv \\
        --D1 0.2487 \\
        --baselines fit_data_mr.json fit_data_nn.json

See ``python plot_distilled.py --help`` for all options.
"""

from __future__ import annotations

import argparse
import csv
import json
import time

from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from diff_mat_char.fem_engine import HexMesh, FEMEngine
from diff_mat_char.fitting import forward_solve, load_data
from diff_mat_char.eval_distill import DistilledMaterial, load_baselines


# ── Aesthetics (match plot_results.py) ─────────────────────────────

EXPERIMENT_FULL_COLOR = '#aaaaaa'
EXPERIMENT_SAMPLE_COLOR = '#444444'
ANNOT_FONTSIZE = 8
ANNOT_BOX_COLOR = 'wheat'
LEGEND_FONTSIZE = 7
TITLE_FONTSIZE = 12
AXIS_LABEL_FONTSIZE = 10
GRID_ALPHA = 0.2
FIG_WIDTH_PER_MODEL = 6
FIG_HEIGHT = 6

DISTILLED_COLOR = '#9467bd'     # purple
BASELINE_COLORS = {
    'NeoHookean':     '#1f77b4',
    'MooneyRivlin':   '#d62728',
    'NeuralMaterial': '#2ca02c',
}


# ======================================================================
#  Parse hall_of_fame.csv
# ======================================================================

def _load_hall_of_fame_rows(csv_path: str):
    """Parse all rows from PySR hall_of_fame.csv.

    Returns list of (complexity, loss, expr_str) sorted by complexity.
    """
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((
                int(row['Complexity']),
                float(row['Loss']),
                row['Equation'],
            ))
    rows.sort(key=lambda r: r[0])
    return rows


def select_equation(csv_path: str, complexity: int | None = None,
                    index: int | None = None):
    """Pick one equation from the hall of fame.

    Selection priority:
      1. If ``complexity`` is given, pick that row.
      2. If ``index`` is given, pick by 0-based row index.
      3. Otherwise pick the row with the lowest loss (best fit).

    Returns (complexity, loss, expr_str).
    """
    rows = _load_hall_of_fame_rows(csv_path)
    if not rows:
        raise ValueError(f"No equations in {csv_path}")

    if complexity is not None:
        matches = [r for r in rows if r[0] == complexity]
        if not matches:
            available = [r[0] for r in rows]
            raise ValueError(
                f"No equation with complexity={complexity}. "
                f"Available: {available}")
        return matches[0]

    if index is not None:
        if index < 0 or index >= len(rows):
            raise IndexError(
                f"Index {index} out of range [0, {len(rows)-1}]")
        return rows[index]

    # Default: lowest loss
    return min(rows, key=lambda r: r[1])


# ======================================================================
#  FEM evaluation
# ======================================================================

def run_fem(material, params, mesh, d_bar, f_bar, verbose=False):
    """Run displacement-controlled forward solve.

    Returns (f_sim, converged, wall_time).
    """
    engine = FEMEngine(mesh, material)
    t0 = time.time()
    _, f_sim, converged = forward_solve(
        engine, params, d_bar, f_bar=f_bar,
        n_load_steps_first=10, tol=1e-4, max_iter=30,
        verbose=verbose)
    wall_time = time.time() - t0
    return np.asarray(f_sim), converged, wall_time


# ======================================================================
#  Plotting (plot_results.py style)
# ======================================================================

def plot_distilled(d_full, f_full, d_bar, f_bar,
                   distilled_result, baseline_results=None,
                   save_path=None, dpi=150):
    """Produce a plot_results.py-style figure for the distilled model.

    If baseline_results are provided, they are shown in additional
    subplots alongside the distilled model.
    """
    # Determine subplot layout
    models = [('distilled', distilled_result)]
    if baseline_results:
        models.extend(baseline_results)

    n_models = len(models)
    fig, axes = plt.subplots(
        1, n_models,
        figsize=(FIG_WIDTH_PER_MODEL * n_models, FIG_HEIGHT),
        squeeze=False,
    )
    axes = axes[0]

    for idx, (mkey, res) in enumerate(models):
        ax = axes[idx]
        f_sim = res.get('f_sim')
        rmse = res.get('rmse_f', 0.0)
        label = res.get('label', mkey)
        nu = res.get('nu', 0.45)

        if mkey == 'distilled':
            color = DISTILLED_COLOR
        else:
            color = BASELINE_COLORS.get(label, '#333333')

        # Background: full experimental curve
        ax.plot(d_full, f_full, '-',
                color=EXPERIMENT_FULL_COLOR, linewidth=1.0,
                label='Experiment (full)', zorder=1)

        # Simulated fit
        if f_sim is not None:
            sort_idx = np.argsort(d_bar)
            d_sorted = d_bar[sort_idx]
            f_sorted = f_sim[sort_idx]

            ax.plot(d_sorted, f_sorted, '-',
                    color=color, linewidth=1.5, zorder=3,
                    label=f'{label} (RMSE={rmse:.3f} N)')

        # Annotation box
        lines = []
        if mkey == 'distilled':
            lines.append(f'c = {res.get("complexity", "?")}')
            lines.append(f'D1 = {res.get("D1", 0.0):.4f}')
            expr = res.get('expr_str', '')
            # Wrap long expressions
            if len(expr) > 40:
                # Split at operator boundaries for readability
                expr_display = expr[:40] + '\n' + expr[40:]
            else:
                expr_display = expr
            lines.append(f'psi_dev =')
            lines.append(f'  {expr_display}')
        else:
            params = res.get('params', [])
            param_names = res.get('param_names', [])
            if len(params) <= 10:
                for pn, pv in zip(param_names, params):
                    lines.append(f'{pn} = {pv:.4f}')
            else:
                lines.append(f'{len(params)} params')
                lines.append(f'|w| = {np.linalg.norm(params):.4f}')

        if rmse:
            lines.append(f'RMSE = {rmse:.4f} N')
        lines.append(f'nu = {nu}')
        text = '\n'.join(lines)
        ax.text(0.04, 0.96, text, transform=ax.transAxes,
                fontsize=ANNOT_FONTSIZE, verticalalignment='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.4',
                          facecolor=ANNOT_BOX_COLOR, alpha=0.8))

        ax.set_xlabel('Displacement [mm]', fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel('Force [N]', fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_title(f'{label}', fontsize=TITLE_FONTSIZE)
        ax.legend(loc='lower right', fontsize=LEGEND_FONTSIZE)
        ax.grid(True, alpha=GRID_ALPHA)

    fig.tight_layout()

    if save_path is None:
        save_path = Path(__file__).parent / 'distilled_results.png'
    else:
        save_path = Path(save_path)

    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"Plot saved: {save_path}")
    plt.close(fig)


# ======================================================================
#  Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Plot force-displacement results for a distilled '
                    'PySR model (plot_results.py style)')

    # --- Model source (pick one) ---
    parser.add_argument('--distilled-config', type=str, default=None,
                        help='Path to distilled_config.json from '
                             'distill_model.py (preferred; includes '
                             'convexified expression)')
    parser.add_argument('--hall-of-fame', type=str, default=None,
                        help='Path to PySR hall_of_fame.csv '
                             '(alternative to --distilled-config)')
    parser.add_argument('--D1', type=float, default=None,
                        help='Volumetric penalty coefficient '
                             '(required with --hall-of-fame)')

    # --- Equation selection (only with --hall-of-fame) ---
    parser.add_argument('--complexity', type=int, default=None,
                        help='Select equation by complexity '
                             '(default: best loss)')
    parser.add_argument('--index', type=int, default=None,
                        help='Select equation by 0-based index')

    # --- Experimental data ---
    parser.add_argument('--data', type=str, default='disp_smoothed.csv',
                        help='Experimental displacement-force CSV')
    parser.add_argument('--n-samples', type=int, default=40,
                        help='Number of displacement samples (default: 40)')

    # --- Mesh ---
    parser.add_argument('--mesh-res', type=int, nargs=3,
                        default=[32, 8, 2],
                        help='Mesh resolution (nx ny nz)')
    parser.add_argument('--mesh-order', type=int, default=2,
                        choices=[1, 2],
                        help='Element order (default: 2)')

    # --- Material ---
    parser.add_argument('--nu', type=float, default=0.45,
                        help='Poisson ratio (default: 0.45)')

    # --- Baselines ---
    parser.add_argument('--baselines', type=str, nargs='*', default=None,
                        help='fit_data JSON files for baseline overlays '
                             '(e.g. fit_data_mr.json fit_data_nn.json)')

    # --- Output ---
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output plot path '
                             '(default: distilled_results.png)')
    parser.add_argument('--export', type=str, default=None,
                        help='Export results as a fit_data JSON+NPZ pair '
                             'compatible with plot_results.py.  Give a path '
                             'stem, e.g. "fit_data_distilled" → writes '
                             'fit_data_distilled.json + .npz')
    parser.add_argument('--dpi', type=int, default=150,
                        help='Plot DPI (default: 150)')
    parser.add_argument('--verbose', '-v', action='store_true')

    args = parser.parse_args()

    # ==================================================================
    #  Step 1: Load experimental data
    # ==================================================================
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = Path(__file__).parent / data_path

    d_bar, f_bar, d_full, f_full = load_data(
        data_path, n_samples=args.n_samples)
    print(f"Loaded {len(d_bar)} samples from {data_path.name}")
    print(f"  Displacement range: {d_bar[0]:.2f} -- {d_bar[-1]:.2f} mm")
    print(f"  Force range: {f_bar[0]:.4f} -- {f_bar[-1]:.4f} N")

    # ==================================================================
    #  Step 2: Select and build the distilled model
    # ==================================================================
    if args.distilled_config:
        # Load from distill_model.py config (includes convexification)
        cfg_path = Path(args.distilled_config)
        if not cfg_path.is_absolute():
            cfg_path = Path(__file__).parent / cfg_path
        with open(cfg_path) as f:
            cfg = json.load(f)
        expr_str = cfg['expression']
        D1 = cfg['D1']
        complexity = cfg.get('complexity', 0)
        loss = cfg.get('loss', 0.0)
        nu = cfg.get('nu', args.nu)
        eps = cfg.get('epsilon', 0.0)
        method = cfg.get('method', 'pysr')
        print(f"\nLoaded from config: {cfg_path}")
        print(f"  method={method}, D1={D1:.6f}")
        if complexity:
            print(f"  complexity={complexity}")
        if eps > 0:
            print(f"  convexified: eps={eps:.6f}")
        print(f"  {expr_str}")
    elif args.hall_of_fame:
        if args.D1 is None:
            parser.error("--D1 is required when using --hall-of-fame")
        D1 = args.D1
        nu = args.nu
        hof_path = Path(args.hall_of_fame)
        if not hof_path.is_absolute():
            hof_path = Path(__file__).parent / hof_path
        complexity, loss, expr_str = select_equation(
            str(hof_path),
            complexity=args.complexity,
            index=args.index)
        print(f"\nSelected equation (complexity={complexity}, "
              f"loss={loss:.4f}):")
        print(f"  {expr_str}")
    else:
        parser.error("Either --distilled-config or --hall-of-fame "
                     "is required")

    mat_distilled = DistilledMaterial(
        expr_str, D1=D1, nu=nu,
        complexity=complexity, loss=loss)
    params_distilled = jnp.array([1.0])  # dummy

    # ==================================================================
    #  Step 3: Create mesh
    # ==================================================================
    mesh = HexMesh(dims=(80.0, 20.0, 2.0),
                   nelems=tuple(args.mesh_res),
                   bond_len=10.0, order=args.mesh_order)
    print(f"\nMesh: {mesh.n_nodes} nodes, {mesh.n_elems} elements, "
          f"{mesh.n_dof} DoFs (Q{args.mesh_order})")

    # ==================================================================
    #  Step 4: Run FEM for the distilled model
    # ==================================================================
    print(f"\nRunning FEM for distilled model (c={complexity}) ...")
    f_sim, converged, wall_time = run_fem(
        mat_distilled, params_distilled, mesh, d_bar, f_bar,
        verbose=args.verbose)

    rmse_f = float(np.sqrt(np.mean((f_sim - f_bar)**2)))
    status = "converged" if converged else "FAILED"
    print(f"  RMSE_f = {rmse_f:.4f} N, time = {wall_time:.1f}s, {status}")

    distilled_result = {
        'label': f'PySR (c={complexity})',
        'f_sim': f_sim,
        'rmse_f': rmse_f,
        'nu': nu,
        'complexity': complexity,
        'D1': D1,
        'expr_str': expr_str,
        'converged': converged,
    }

    # ==================================================================
    #  Step 5: Optionally run baselines
    # ==================================================================
    baseline_results = None
    if args.baselines:
        print(f"\nLoading baseline models ...")
        # Resolve paths
        resolved = []
        for bp in args.baselines:
            p = Path(bp)
            if not p.is_absolute():
                p = Path(__file__).parent / p
            resolved.append(str(p))

        baselines = load_baselines(resolved, nu_fallback=args.nu)
        baseline_results = []
        for label, mat, params in baselines:
            print(f"\nRunning FEM for {label} ...")
            f_sim_b, conv_b, wt_b = run_fem(
                mat, params, mesh, d_bar, f_bar,
                verbose=args.verbose)
            rmse_b = float(np.sqrt(np.mean((f_sim_b - f_bar)**2)))
            status_b = "converged" if conv_b else "FAILED"
            print(f"  RMSE_f = {rmse_b:.4f} N, "
                  f"time = {wt_b:.1f}s, {status_b}")

            # Determine param info for annotation
            if hasattr(mat, 'param_names'):
                param_names = mat.param_names
            else:
                param_names = []

            baseline_results.append((label, {
                'label': label,
                'f_sim': f_sim_b,
                'rmse_f': rmse_b,
                'nu': mat.nu,
                'params': np.asarray(params),
                'param_names': param_names,
                'converged': conv_b,
            }))

    # ==================================================================
    #  Step 6: Plot
    # ==================================================================
    print(f"\nGenerating plot ...")
    plot_distilled(
        d_full, f_full, d_bar, f_bar,
        distilled_result,
        baseline_results=baseline_results,
        save_path=args.output,
        dpi=args.dpi)

    # ==================================================================
    #  Step 7 (optional): Export fit_data JSON + NPZ for plot_results.py
    # ==================================================================
    if args.export:
        export_stem = Path(args.export)
        if not export_stem.is_absolute():
            export_stem = Path(__file__).parent / export_stem

        json_path = export_stem.with_suffix('.json')
        npz_path  = export_stem.with_suffix('.npz')

        model_key = 'distilled'
        json_out = {
            'models': {
                model_key: {
                    'param_names': ['D1'],
                    'model_name': f'Distilled (c={complexity})',
                    'nu':         nu,
                    'rmse':       rmse_f,
                    'rmse_f':     rmse_f,
                    'total_time': wall_time,
                    'w_f':        1.0,
                }
            }
        }

        npz_arrays = {
            'd_full':                np.asarray(d_full),
            'f_full':                np.asarray(f_full),
            f'{model_key}/params':   np.array([D1]),
            f'{model_key}/d_bar':    np.asarray(d_bar),
            f'{model_key}/f_bar':    np.asarray(f_bar),
            f'{model_key}/f_sim':    np.asarray(f_sim),
        }

        with open(json_path, 'w') as fout:
            json.dump(json_out, fout, indent=2)
        np.savez(npz_path, **npz_arrays)
        print(f"\nExported for plot_results.py:")
        print(f"  {json_path}")
        print(f"  {npz_path}")

    # ==================================================================
    #  Summary
    # ==================================================================
    print(f"\n{'='*50}")
    print(f"  Summary")
    print(f"{'='*50}")
    print(f"  Distilled (c={complexity}): "
          f"RMSE={rmse_f:.4f} N, {wall_time:.1f}s")
    if baseline_results:
        for label, res in baseline_results:
            print(f"  {label}: "
                  f"RMSE={res['rmse_f']:.4f} N")
    print(f"{'='*50}")
    print(f"\nDone.")


if __name__ == '__main__':
    main()
