#!/usr/bin/env python3
"""Evaluate distilled PySR models against baseline materials.

Runs FEM forward simulations for every equation in a PySR
hall_of_fame.csv plus the baseline materials (NH, MR, NN) loaded
from fit_data JSON/NPZ files.  Produces a force-displacement overlay
plot and a timing/accuracy summary table.

Usage
-----
    python eval_distill.py \\
        --fit-data fit_data.json \\
        --hall-of-fame outputs/.../hall_of_fame.csv \\
        --data disp_smoothed.csv \\
        --n-samples 40

See ``python eval_distill.py --help`` for all options.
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

from diff_mat_char.materials import NeoHookean, MooneyRivlin, NeuralMaterial
from diff_mat_char.fem_engine import HexMesh, FEMEngine
from diff_mat_char.fitting import forward_solve, load_data


# ======================================================================
#  DistilledMaterial — wraps a PySR symbolic expression for FEM
# ======================================================================

class DistilledMaterial:
    """FEMEngine-compatible material from a symbolic PySR expression.

    Uses the **deviatoric/volumetric split** matching the ICNN's
    internal structure:

        psi(F) = psi_dev(I1b - 3, I2b - 3) + D1 * (J - 1)^2 - offset

    where I1b, I2b are isochoric invariants and the expression string
    contains only the deviatoric polynomial (PySR variables: I1b, I2b).

    The offset is subtracted so that psi(I) = 0 at the reference
    configuration.

    Uses JAX AD for PK1 stress and tangent stiffness.

    Parameters
    ----------
    expr_str : str
        PySR equation string in isochoric variables, e.g.
        ``"(I1b * (I1b * 0.17)) + (I2b * -1.7)"``
    D1 : float
        Volumetric penalty coefficient.
    nu : float
        Poisson ratio (stored for reference).
    complexity : int
        Expression complexity (for labelling).
    loss : float
        PySR training loss (for reference).
    """

    def __init__(self, expr_str: str, D1: float,
                 nu: float = 0.45,
                 complexity: int = 0, loss: float = 0.0):
        import sympy as sp

        self.nu = nu
        self.D1 = D1
        self.complexity = complexity
        self.loss = loss
        self.expr_str = expr_str

        # --- Parse the expression ---
        I1b, I2b = sp.symbols('I1b I2b')
        self._expr = sp.sympify(expr_str, locals={
            'I1b': I1b, 'I2b': I2b})

        # Lambdify to a numpy-compatible function (works with JAX arrays)
        self._psi_dev_fn = sp.lambdify(
            (I1b, I2b), self._expr, modules='numpy')

        # --- FEMEngine compatibility ---
        self.n_params = 1
        self.param_names = ['_dummy']
        self.param_lower = [0.0]
        self.param_upper = [1.0]

        # --- Compute offset so psi(I) = 0 ---
        # At F = I: I1b = I2b = 3, so I1b-3 = I2b-3 = 0; J = 1, (J-1)^2 = 0
        self._psi_offset = float(self._psi_dev_fn(0.0, 0.0))

    def __repr__(self):
        return f"DistilledMaterial(c={self.complexity}, D1={self.D1:.4f})"

    # ------------------------------------------------------------------
    #  Core: scalar psi from a single (3,3) F
    # ------------------------------------------------------------------
    def _psi_single(self, F, params):
        """Strain energy density for a single (3,3) deformation gradient.

        Computes isochoric invariants from F, evaluates the deviatoric
        polynomial, and adds the analytical volumetric penalty.
        """
        C = F.T @ F
        I1 = jnp.trace(C)
        I2 = 0.5 * (I1**2 - jnp.trace(C @ C))
        J = jnp.linalg.det(F)
        Jc = jnp.maximum(J, 1e-30)

        # Isochoric invariants (volume-preserving)
        I1b = Jc ** (-2.0 / 3.0) * I1
        I2b = Jc ** (-4.0 / 3.0) * I2

        # Deviatoric part (PySR polynomial)
        psi_dev = self._psi_dev_fn(I1b - 3.0, I2b - 3.0)

        # Volumetric part (analytical, always convex & stabilising)
        psi_vol = self.D1 * (J - 1.0) ** 2

        return psi_dev + psi_vol - self._psi_offset

    def _pk1_single(self, F, params):
        """PK1 stress via AD of psi."""
        return jax.grad(self._psi_single, argnums=0)(F, params)

    # ------------------------------------------------------------------
    #  Batched API (matches NeoHookean / MooneyRivlin / NeuralMaterial)
    # ------------------------------------------------------------------
    def psi_batch(self, F, params):
        """Strain energy density.  F: (..., 3, 3) -> (...)."""
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        out = jax.vmap(lambda f: self._psi_single(f, params))(F_flat)
        return out.reshape(batch_shape)

    def pk1_batch(self, F, params):
        """First Piola-Kirchhoff stress via AD.  F: (..., 3, 3) -> (..., 3, 3)."""
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        out = jax.vmap(lambda f: self._pk1_single(f, params))(F_flat)
        return out.reshape(batch_shape + (3, 3))

    def dpk1_dF_batch(self, F, params):
        """Material tangent dP/dF via AD.  F: (..., 3, 3) -> (..., 3, 3, 3, 3)."""
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        jac_fn = jax.jacfwd(self._pk1_single, argnums=0)
        out = jax.vmap(lambda f: jac_fn(f, params))(F_flat)
        return out.reshape(batch_shape + (3, 3, 3, 3))

    def dpk1_dp_batch(self, F, params):
        """dP/dp (trivially zero — no learnable params)."""
        batch_shape = F.shape[:-2]
        z = jnp.zeros(batch_shape + (3, 3))
        return [z]


# ======================================================================
#  Load baseline materials from fit_data JSON/NPZ
# ======================================================================

_MATERIAL_CLASSES = {
    'NeoHookean': NeoHookean,
    'MooneyRivlin': MooneyRivlin,
    'NeuralMaterial': NeuralMaterial,
}


def load_baselines(fit_data_paths: list[str], nu_fallback: float = 0.45):
    """Load all baseline models from one or more fit_data JSON/NPZ files.

    Returns
    -------
    baselines : list of (name, material, params_array)
    """
    merged_meta = {}   # model_key -> JSON metadata dict
    merged_params = {} # model_key -> numpy params array

    for path_str in fit_data_paths:
        path = Path(path_str)
        npz_path = path.with_suffix('.npz')

        with open(path) as f:
            raw = json.load(f)

        has_npz = npz_path.exists()
        npz = np.load(npz_path, allow_pickle=False) if has_npz else None

        for key, m in raw['models'].items():
            merged_meta[key] = m
            if has_npz and f'{key}/params' in npz:
                merged_params[key] = npz[f'{key}/params']
            elif 'params' in m:
                merged_params[key] = np.array(m['params'])

        if npz is not None:
            npz.close()

    baselines = []
    for key, meta in merged_meta.items():
        model_name = meta['model_name']
        nu = meta.get('nu', nu_fallback)
        params = merged_params.get(key)
        if params is None:
            print(f"  WARNING: no params for '{key}', skipping")
            continue

        if model_name == 'NeoHookean':
            mat = NeoHookean(nu=nu)
        elif model_name == 'MooneyRivlin':
            mat = MooneyRivlin(nu=nu)
        elif model_name == 'NeuralMaterial':
            hidden = tuple(meta.get('hidden_sizes', [16, 16]))
            seed = meta.get('nn_seed', 42)
            mat = NeuralMaterial(hidden_sizes=hidden, mu_init=0.5,
                                nu=nu, seed=seed, n_calib_steps=0)
            # Recompute _psi_offset with trained weights
            p = jnp.array(params)
            variables = mat._unravel(p)
            mat._psi_offset = float(
                mat.model.apply(variables, jnp.zeros(mat.N_INV)))
        else:
            print(f"  WARNING: unknown model '{model_name}' for '{key}', skipping")
            continue

        label = model_name
        baselines.append((label, mat, jnp.array(params)))
        print(f"  Loaded {label} (key='{key}', {len(params)} params, nu={nu})")

    return baselines


# ======================================================================
#  Parse hall_of_fame.csv
# ======================================================================

def load_hall_of_fame(csv_path: str, D1: float,
                      nu: float = 0.45,
                      max_complexity: int | None = None,
                      top_n: int | None = None):
    """Parse PySR hall_of_fame.csv and create DistilledMaterial instances.

    Parameters
    ----------
    csv_path : str
    D1 : float
        Volumetric penalty coefficient for the distilled models.
    nu : float
    max_complexity : int | None
        Skip equations with complexity above this value.
    top_n : int | None
        If set, keep only the *top_n* equations with lowest loss.

    Returns
    -------
    models : list of (label, DistilledMaterial, params_array)
    """
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            complexity = int(row['Complexity'])
            loss = float(row['Loss'])
            expr_str = row['Equation']

            if max_complexity is not None and complexity > max_complexity:
                continue

            rows.append((complexity, loss, expr_str))

    # Sort by loss (ascending) and keep only top_n if requested
    rows.sort(key=lambda r: r[1])
    if top_n is not None:
        rows = rows[:top_n]

    models = []
    for complexity, loss, expr_str in rows:
        mat = DistilledMaterial(
            expr_str, D1=D1, nu=nu, complexity=complexity, loss=loss)
        label = f'PySR (c={complexity})'
        params = jnp.array([1.0])  # dummy
        models.append((label, mat, params))

    print(f"  Loaded {len(models)} PySR equations from {csv_path} (D1={D1:.4f})")
    return models


# ======================================================================
#  Run FEM forward simulation for a single model
# ======================================================================

def evaluate_model(label, material, params, mesh, d_bar, f_bar,
                   verbose=False):
    """Run a forward solve and return results dict.

    Returns dict with keys: label, f_sim, rmse_f, wall_time, converged.
    Returns None if simulation crashes entirely.
    """
    try:
        engine = FEMEngine(mesh, material)

        t0 = time.time()
        _, f_sim, converged = forward_solve(
            engine, params, d_bar, f_bar=f_bar,
            n_load_steps_first=10, tol=1e-4, max_iter=30,
            verbose=verbose)
        wall_time = time.time() - t0

        rmse_f = float(np.sqrt(np.mean((f_sim - f_bar)**2)))

        return {
            'label': label,
            'f_sim': f_sim,
            'rmse_f': rmse_f,
            'wall_time': wall_time,
            'converged': converged,
        }

    except Exception as e:
        print(f"  ERROR evaluating {label}: {e}")
        return {
            'label': label,
            'f_sim': None,
            'rmse_f': float('inf'),
            'wall_time': 0.0,
            'converged': False,
        }


# ======================================================================
#  Plotting
# ======================================================================

BASELINE_COLORS = {
    'NeoHookean':      '#1f77b4',
    'MooneyRivlin':    '#d62728',
    'NeuralMaterial':  '#2ca02c',
}


def plot_results(d_full, f_full, d_bar, results, save_path, dpi=150):
    """Force-displacement overlay plot."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Background: full experimental curve
    ax.plot(d_full, f_full, '-', color='#bbbbbb', linewidth=1.0,
            label='Experiment', zorder=1)

    # --- Baselines: solid lines ---
    for res in results:
        if res['f_sim'] is None:
            continue
        label = res['label']
        if label in BASELINE_COLORS:
            color = BASELINE_COLORS[label]
            sort_idx = np.argsort(d_bar)
            ax.plot(d_bar[sort_idx], res['f_sim'][sort_idx], '-',
                    color=color, linewidth=1.8,
                    label=f"{label} (RMSE={res['rmse_f']:.3f} N)",
                    zorder=3)

    # --- PySR equations: dashed lines, colored by complexity ---
    pysr_results = [r for r in results
                    if r['label'].startswith('PySR') and r['f_sim'] is not None]
    if pysr_results:
        complexities = [int(r['label'].split('=')[1].rstrip(')'))
                        for r in pysr_results]
        cmap = plt.cm.viridis
        c_min, c_max = min(complexities), max(complexities)
        norm = plt.Normalize(vmin=c_min, vmax=c_max)

        sort_idx = np.argsort(d_bar)
        for res, c in zip(pysr_results, complexities):
            color = cmap(norm(c))
            ax.plot(d_bar[sort_idx], res['f_sim'][sort_idx], '--',
                    color=color, linewidth=1.2, alpha=0.8,
                    label=f"{res['label']} (RMSE={res['rmse_f']:.3f} N)",
                    zorder=2)

    ax.set_xlabel('Displacement [mm]', fontsize=11)
    ax.set_ylabel('Force [N]', fontsize=11)
    ax.set_title('Distilled Models vs Baselines', fontsize=13)
    ax.legend(loc='upper left', fontsize=6.5, ncol=2)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"\nPlot saved: {save_path}")
    plt.close(fig)


# ======================================================================
#  Summary table
# ======================================================================

def print_summary(results):
    """Print timing and accuracy comparison table."""
    hdr = (f"  {'Model':<22s}  {'Cmplx':>5s}  {'RMSE_f [N]':>10s}  "
           f"{'Solve [s]':>9s}  {'Conv':>4s}")
    sep = "  " + "─" * len(hdr.strip())

    print(f"\n{'='*len(hdr.strip())}")
    print("  Model Comparison")
    print(f"{'='*len(hdr.strip())}")
    print(hdr)
    print(sep)

    for res in results:
        label = res['label']
        conv = "Yes" if res['converged'] else "NO"

        # Determine complexity
        if label.startswith('PySR'):
            cmplx = label.split('=')[1].rstrip(')')
        elif label == 'NeuralMaterial':
            cmplx = '421'
        elif label == 'MooneyRivlin':
            cmplx = '3'
        elif label == 'NeoHookean':
            cmplx = '1'
        else:
            cmplx = '?'

        rmse_str = f"{res['rmse_f']:.4f}" if np.isfinite(res['rmse_f']) else "FAIL"
        time_str = f"{res['wall_time']:.1f}"

        print(f"  {label:<22s}  {cmplx:>5s}  {rmse_str:>10s}  "
              f"{time_str:>9s}  {conv:>4s}")

    print(f"{'='*len(hdr.strip())}")


# ======================================================================
#  Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Evaluate distilled PySR models against baselines '
                    '(NH, MR, NN) via FEM forward simulation')

    parser.add_argument('--fit-data', type=str, nargs='+', required=True,
                        help='One or more fit_data JSON files (merged)')
    parser.add_argument('--hall-of-fame', type=str, required=True,
                        help='Path to PySR hall_of_fame.csv')
    parser.add_argument('--data', type=str, default='disp_smoothed.csv',
                        help='Experimental displacement-force CSV')
    parser.add_argument('--n-samples', type=int, default=40,
                        help='Number of displacement samples (default: 40)')
    parser.add_argument('--mesh-res', type=int, nargs=3, default=[32, 8, 2],
                        help='Mesh resolution (nx ny nz)')
    parser.add_argument('--mesh-order', type=int, default=2, choices=[1, 2],
                        help='Element order (default: 2)')
    parser.add_argument('--nu', type=float, default=0.45,
                        help='Poisson ratio for PySR materials')
    parser.add_argument('--D1', type=float, required=True,
                        help='Volumetric penalty coefficient for PySR models '
                             '(printed by distill_model.py)')
    parser.add_argument('--max-complexity', type=int, default=None,
                        help='Max PySR complexity to evaluate (default: all)')
    parser.add_argument('--top-n', type=int, default=None,
                        help='Keep only top N PySR equations by loss (default: all)')
    parser.add_argument('--output', '-o', type=str, default='eval_distill.png',
                        help='Output plot path (default: eval_distill.png)')
    parser.add_argument('--dpi', type=int, default=150,
                        help='Plot DPI (default: 150)')
    parser.add_argument('--verbose', '-v', action='store_true')

    args = parser.parse_args()

    # ==================================================================
    #  Step 1: Load experimental data
    # ==================================================================
    print("Loading experimental data ...")
    d_bar, f_bar, d_full, f_full = load_data(args.data, n_samples=args.n_samples)
    print(f"  {args.n_samples} samples, d=[{d_bar.min():.1f}, {d_bar.max():.1f}] mm")

    # ==================================================================
    #  Step 2: Load baseline models
    # ==================================================================
    print("\nLoading baseline models ...")
    baselines = load_baselines(args.fit_data, nu_fallback=args.nu)

    # ==================================================================
    #  Step 3: Parse hall_of_fame.csv
    # ==================================================================
    print("\nLoading PySR hall of fame ...")
    pysr_models = load_hall_of_fame(
        args.hall_of_fame, D1=args.D1, nu=args.nu,
        max_complexity=args.max_complexity, top_n=args.top_n)

    # ==================================================================
    #  Step 4: Create mesh and run simulations
    # ==================================================================
    all_models = baselines + pysr_models
    print(f"\nEvaluating {len(all_models)} models on mesh "
          f"{tuple(args.mesh_res)} Q{args.mesh_order} ...")

    mesh = HexMesh(dims=(80.0, 20.0, 2.0),
                   nelems=tuple(args.mesh_res),
                   bond_len=10.0, order=args.mesh_order)
    print(f"  {mesh.n_nodes} nodes, {mesh.n_elems} elements, "
          f"{mesh.n_dof} DoFs")

    results = []
    for i, (label, mat, params) in enumerate(all_models):
        print(f"\n[{i+1}/{len(all_models)}] {label} ...", flush=True)
        res = evaluate_model(
            label, mat, params, mesh, d_bar, f_bar,
            verbose=args.verbose)
        results.append(res)
        status = "OK" if res['converged'] else "FAILED"
        print(f"  -> RMSE_f={res['rmse_f']:.4f} N, "
              f"time={res['wall_time']:.1f}s, {status}")

    # ==================================================================
    #  Step 5: Plot
    # ==================================================================
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = Path(__file__).parent / out_path
    plot_results(d_full, f_full, d_bar, results,
                 save_path=out_path, dpi=args.dpi)

    # ==================================================================
    #  Step 6: Summary table
    # ==================================================================
    print_summary(results)

    print("\nDone.")


if __name__ == '__main__':
    main()
