#!/usr/bin/env python3
"""
Standalone plotting script for inverse FE parameter fitting results.

Reads the JSON data file produced by fit_parameters.py and generates
force-displacement comparison plots.  Run repeatedly to tweak aesthetics
without re-running the expensive optimisation.

Usage:
    python plot_results.py                        # defaults
    python plot_results.py --data fit_data.json   # explicit input
    python plot_results.py --output my_plot.pdf   # change format / name
    python plot_results.py --dpi 300              # publication quality
"""

import argparse
import json
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ── Aesthetics (edit these freely) ──────────────────────────────────

COLORS = {
    'nh': '#3594cc',   # blue
    'mr': '#d62728',   # red / pink
    'mr2': '#ff7f0e',  # orange
    'nn': '#54a1a1',   # teal
    'distilled': '#B7E6A5',   # green
}

MARKERS = {
    'nh': 's',         # square
    'mr': 'D',         # diamond
    'mr2': '^',        # triangle
}

EXPERIMENT_FULL_COLOR = '#aaaaaa'
EXPERIMENT_SAMPLE_COLOR = '#444444'
ANNOT_FONTSIZE = 8
ANNOT_BOX_COLOR = 'white'
LEGEND_FONTSIZE = 7
TITLE_FONTSIZE = 10
AXIS_LABEL_FONTSIZE = 10
GRID_ALPHA = 0.2
UQ_BAND_ALPHA = 0.2           # transparency for uncertainty band
FIG_WIDTH_PER_MODEL = 4       # inches per subplot
FIG_HEIGHT = 4                # inches

# ────────────────────────────────────────────────────────────────────


def _npz_get(npz, key, default=None):
    """Safely fetch an array from an npz archive, or return *default*."""
    return npz[key] if key in npz else default


def load_fit_data(path='fit_data.json'):
    """Load fit results from a JSON + NPZ pair (or legacy JSON-only file).

    The current format stores metadata in a ``.json`` and all heavy
    numerical arrays in a companion ``.npz`` with the same stem.
    For backward compatibility, the loader also handles the old format
    where arrays were embedded directly in the JSON.

    Returns
    -------
    results : dict  {model_key: result_dict}  with numpy arrays
    d_full  : np.ndarray
    f_full  : np.ndarray
    """
    path = Path(path)
    npz_path = path.with_suffix('.npz')

    with open(path) as f:
        raw = json.load(f)

    # --- Determine whether arrays live in a companion .npz ---
    has_npz = npz_path.exists()
    npz = np.load(npz_path, allow_pickle=False) if has_npz else None

    # --- Experimental data ---
    if has_npz:
        d_full = npz['d_full']
        f_full = npz['f_full']
    else:
        d_full = np.array(raw['d_full'])
        f_full = np.array(raw['f_full'])

    results = {}
    for key, m in raw['models'].items():

        # --- Arrays: prefer NPZ, fall back to JSON ---
        if has_npz:
            params = npz[f'{key}/params']
            d_bar  = npz[f'{key}/d_bar']
            f_bar  = npz[f'{key}/f_bar']
            f_sim  = _npz_get(npz, f'{key}/f_sim')
        else:
            params = np.array(m['params'])
            d_bar  = np.array(m['d_bar'])
            f_bar  = np.array(m['f_bar'])
            f_sim  = np.array(m['f_sim']) if m.get('f_sim') is not None \
                     else None

        res = {
            'params':      params,
            'param_names': m['param_names'],
            'model_name':  m['model_name'],
            'nu':          m['nu'],
            'd_bar':       d_bar,
            'f_bar':       f_bar,
            'f_sim':       f_sim,
            'rmse':        m.get('rmse', 0.0),
            'rmse_d':      m.get('rmse_d'),
            'rmse_f':      m.get('rmse_f'),
            'total_time':  m.get('total_time', 0.0),
            'w_f':         m.get('w_f', 1.0),
        }

        # Load UQ data if present
        uq_raw = m.get('uq')
        if uq_raw is not None:
            if has_npz:
                cov  = npz[f'{key}/uq_cov']
                corr = npz[f'{key}/uq_corr']
                f_sim_jac = _npz_get(npz, f'{key}/uq_f_sim_jac')
            else:
                cov  = np.array(uq_raw['cov'])
                corr = np.array(uq_raw['corr'])
                f_sim_jac = np.array(uq_raw['f_sim_jac']) \
                            if uq_raw.get('f_sim_jac') is not None else None
            res['uq'] = {
                'cov':        cov,
                'std':        np.array(uq_raw['std']),
                'ci95_half':  np.array(uq_raw['ci95_half']),
                'corr':       corr,
                'f_sim_jac':  f_sim_jac,
            }
        else:
            res['uq'] = None

        results[key] = res

    if npz is not None:
        npz.close()

    return results, d_full, f_full


def plot_fit_results(results, d_full, f_full, save_path=None, dpi=600):
    """Plot force-displacement fits for all models in *results*.

    Parameters
    ----------
    results   : dict  {model_key: result_dict}
    d_full    : full experimental displacement array (background curve)
    f_full    : full experimental force array
    save_path : Path to save the figure (default: fit_results.png)
    dpi       : output resolution
    """
    n_models = len(results)
    if n_models == 0:
        print("No models to plot.")
        return

    fig, axes = plt.subplots(
        1, n_models,
        figsize=(FIG_WIDTH_PER_MODEL * n_models, FIG_HEIGHT),
        squeeze=False,
    )
    axes = axes[0]

    for idx, (mkey, res) in enumerate(results.items()):
        ax = axes[idx]
        color = COLORS.get(mkey, '#333333')
        marker = MARKERS.get(mkey, 'o')

        d_bar = res['d_bar']
        f_bar = res['f_bar']
        f_sim = res.get('f_sim')
        rmse = res.get('rmse', 0.0)
        model_name = res.get('model_name', mkey.upper())
        param_names = res.get('param_names', [])
        params = res.get('params', [])
        nu = res.get('nu', 0.45)

        # Background: full experimental curve
        ax.plot(d_full, f_full, '-',
                color=EXPERIMENT_FULL_COLOR, linewidth=1.0,
                label='Experiment (full)', zorder=1)

        # Sampled experimental points
        ax.plot(d_bar, f_bar, 'o',
                color=EXPERIMENT_SAMPLE_COLOR, markersize=2,
                label=f'Experiment (samples, n={len(d_bar)})', zorder=2)

        # Simulated fit
        uq = res.get('uq')
        if f_sim is not None:
            sort_idx = np.argsort(d_bar)
            d_sorted = d_bar[sort_idx]
            f_sorted = f_sim[sort_idx]

            # Uncertainty band (95% CI from parameter covariance)
            if (uq is not None and uq.get('f_sim_jac') is not None
                    and uq.get('cov') is not None):
                J = uq['f_sim_jac']       # (n_samples, n_params)
                cov = uq['cov']           # (n_params, n_params)
                # Variance of f_sim at each sample point:
                #   var_f_i = J_i @ Sigma_p @ J_i^T
                var_f = np.sum((J @ cov) * J, axis=1)  # (n_samples,)
                var_f = np.maximum(var_f, 0.0)
                sigma_f = np.sqrt(var_f)
                ci95_f = 1.96 * sigma_f

                f_lo = f_sim[sort_idx] - ci95_f[sort_idx]
                f_hi = f_sim[sort_idx] + ci95_f[sort_idx]
                ax.fill_between(d_sorted, f_lo, f_hi,
                                color=color, alpha=UQ_BAND_ALPHA,
                                label='95% CI (params)', zorder=2.5)

            ax.plot(d_sorted, f_sorted, '-',
                    color=color, linewidth=1.0, zorder=3)
            ax.plot(d_bar, f_sim, marker, color=color, markersize=2,
                    label=f'{model_name} fit (RMSE={rmse:.3f} N)', zorder=4)

        # Parameter annotation box
        # Skip per-weight listing for high-dimensional models (e.g.
        # NeuralMaterial with hundreds of ICNN weights); show a
        # compact summary instead.
        lines = []
        if len(params) <= 10:
            for i, (pn, pv) in enumerate(zip(param_names, params)):
                if uq is not None:
                    ci = uq['ci95_half'][i]
                    lines.append(f'{pn} = {pv:.4f} $\pm$ {ci:.4f}')
                else:
                    lines.append(f'{pn} = {pv:.4f}')
        else:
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
        ax.set_title(f'{model_name} Fit: Force-Displacement Curve', fontsize=TITLE_FONTSIZE)
        ax.legend(loc='lower right', fontsize=LEGEND_FONTSIZE)
        ax.grid(True, alpha=GRID_ALPHA)

    fig.tight_layout()

    if save_path is None:
        save_path = Path(__file__).parent / 'fit_results.png'
    else:
        save_path = Path(save_path)

    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"Plot saved: {save_path}")
    plt.close(fig)


# ── CLI ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Plot fitting results from fit_data.json')
    parser.add_argument('--data', type=str, default='fit_data.json',
                        help='Path to JSON data file from fit_parameters.py')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output file path (default: fit_results.png)')
    parser.add_argument('--dpi', type=int, default=150,
                        help='Output DPI (default: 150)')
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = Path(__file__).parent / data_path

    results, d_full, f_full = load_fit_data(data_path)
    print(f"Loaded {len(results)} model(s) from {data_path.name}: "
          f"{', '.join(results.keys())}")

    save_path = args.output
    if save_path is not None:
        save_path = Path(save_path)
        if not save_path.is_absolute():
            save_path = Path(__file__).parent / save_path

    plot_fit_results(results, d_full, f_full,
                     save_path=save_path, dpi=args.dpi)


if __name__ == '__main__':
    main()
