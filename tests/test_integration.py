"""
Integration tests: full fitting pipeline.

Uses tiny mesh (4x2x1) with few samples for fast execution.
MR tests are marked as slow and may require cluster resources.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import time
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from pathlib import Path
from diff_mat_char.fem_engine import HexMesh, FEMEngine
from diff_mat_char.materials import NeoHookean, MooneyRivlin
from diff_mat_char.fitting import load_data, fit_model

DATA_PATH = Path(__file__).parent.parent / 'disp_smoothed.csv'


@pytest.fixture(scope="module")
def tiny_mesh():
    """Tiny mesh to reduce memory usage on dev nodes."""
    print("\n  [setup] Creating tiny mesh (4x2x1)...")
    t0 = time.perf_counter()
    mesh = HexMesh(dims=(80.0, 20.0, 2.0), nelems=(4, 2, 1), bond_len=10.0)
    dt = time.perf_counter() - t0
    print(f"  [setup] Mesh: {mesh.n_elems} elems, {mesh.n_nodes} nodes, "
          f"{mesh.n_dof} DOFs ({dt:.2f}s)")
    return mesh

@pytest.fixture(scope="module")
def test_data():
    """Load 5 samples from experimental data."""
    if not DATA_PATH.exists():
        pytest.skip(f"disp_smoothed.csv not found at {DATA_PATH}")
    d_bar, f_bar, _, _ = load_data(DATA_PATH, n_samples=5)
    print(f"\n  [setup] Loaded {len(d_bar)} samples: "
          f"d=[{d_bar[0]:.2f}..{d_bar[-1]:.2f}] mm, "
          f"f=[{f_bar[0]:.2f}..{f_bar[-1]:.2f}] N")
    return d_bar, f_bar

@pytest.fixture(scope="module")
def nh_result(tiny_mesh, test_data):
    """Fit NH once and reuse across tests."""
    d_bar, f_bar = test_data
    nh = NeoHookean(nu=0.45)
    print("\n  [fit] Starting Neo-Hookean fit (maxiter=20)...")
    t0 = time.perf_counter()
    result = fit_model(nh, d_bar, f_bar, tiny_mesh,
                       maxiter=20, verbose=True)
    dt = time.perf_counter() - t0
    print(f"  [fit] NH done in {dt:.1f}s: E={result['params'][0]:.4f}, "
          f"RMSE={result['rmse']:.4f} N, "
          f"iters={result['scipy_result'].nit}")
    return result


class TestFitNeoHookean:
    def test_fit_nh_converges(self, nh_result):
        """NH fitting converges to a reasonable E value."""
        E = nh_result['params'][0]
        print(f"\n  E = {E:.6f} MPa")
        assert 0.1 < E < 10.0, (
            f"E={E:.6f} out of reasonable range [0.1, 10.0]. "
            f"RMSE={nh_result['rmse']:.4f}, "
            f"iters={nh_result['scipy_result'].nit}")

    def test_fit_nh_rmse_reasonable(self, nh_result):
        """NH RMSE should be less than 2N on tiny mesh."""
        rmse = nh_result['rmse']
        print(f"\n  RMSE = {rmse:.4f} N")
        assert rmse < 2.0, (
            f"RMSE={rmse:.4f} exceeds 2.0 N threshold. "
            f"E={nh_result['params'][0]:.4f}, "
            f"iters={nh_result['scipy_result'].nit}")

    def test_fit_nh_finite(self, nh_result):
        """All simulated forces should be finite."""
        f_sim = nh_result['f_sim']
        n_finite = np.sum(np.isfinite(f_sim))
        print(f"\n  {n_finite}/{len(f_sim)} forces finite, "
              f"range=[{np.min(f_sim):.4f}, {np.max(f_sim):.4f}] N")
        assert np.all(np.isfinite(f_sim)), (
            f"Non-finite forces detected: {f_sim[~np.isfinite(f_sim)]}")


class TestFitMooneyRivlin:
    @pytest.mark.slow
    @pytest.mark.timeout(480)
    def test_fit_mr_converges(self, tiny_mesh, test_data, nh_result):
        """MR fitting converges when seeded from NH."""
        d_bar, f_bar = test_data
        E_nh = nh_result['params'][0]
        mu_nh = E_nh / (2.0 * (1.0 + 0.45))
        x0 = [mu_nh * 0.4, mu_nh * 0.6, 0.0]
        print(f"\n  [fit] Starting Mooney-Rivlin fit (maxiter=30)...")
        print(f"  [fit] Seeding from NH: E={E_nh:.4f}, mu={mu_nh:.4f}")
        print(f"  [fit] MR x0: C10={x0[0]:.4f}, C01={x0[1]:.4f}, C11={x0[2]:.4f}")

        mr = MooneyRivlin(nu=0.45)
        t0 = time.perf_counter()
        result = fit_model(mr, d_bar, f_bar, tiny_mesh,
                           x0=x0, maxiter=30, verbose=True)
        dt = time.perf_counter() - t0

        print(f"  [fit] MR done in {dt:.1f}s: "
              f"C10={result['params'][0]:.6f}, "
              f"C01={result['params'][1]:.6f}, "
              f"C11={result['params'][2]:.6f}")
        print(f"  [fit] MR RMSE={result['rmse']:.4f} N "
              f"(NH was {nh_result['rmse']:.4f} N), "
              f"iters={result['scipy_result'].nit}")

        assert result['rmse'] < nh_result['rmse'] * 2.0, (
            f"MR RMSE={result['rmse']:.4f} exceeds 2x NH RMSE "
            f"({nh_result['rmse']:.4f}). "
            f"Params: C10={result['params'][0]:.6f}, "
            f"C01={result['params'][1]:.6f}, "
            f"C11={result['params'][2]:.6f}")
        assert np.all(np.isfinite(result['f_sim'])), (
            f"Non-finite MR forces: "
            f"{result['f_sim'][~np.isfinite(result['f_sim'])]}")
