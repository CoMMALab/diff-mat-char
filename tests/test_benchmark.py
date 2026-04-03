"""
Performance benchmarks -- timing only, no assertions.

Run on the cluster with GPUs for meaningful results.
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


def _time_fn(fn, n_warmup=2, n_runs=5):
    """Time a function with warmup, return median time."""
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        # Block until JAX computation completes
        jax.block_until_ready(fn())
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return np.median(times)


class TestBenchForce:
    @pytest.mark.timeout(120)
    @pytest.mark.parametrize("nelems,label", [
        ((8, 4, 1), "8x4x1"),
        ((16, 8, 2), "16x8x2"),
        ((32, 8, 2), "32x8x2"),
    ])
    def test_bench_force_assembly(self, nelems, label):
        mesh = HexMesh(dims=(80.0, 20.0, 2.0), nelems=nelems, bond_len=10.0)
        nh = NeoHookean(nu=0.45)
        engine = FEMEngine(mesh, nh)
        u = jnp.zeros(mesh.n_dof).at[mesh.moving_dofs_x].set(5.0)
        params = jnp.array([1.3138])

        t = _time_fn(lambda: engine.global_force(u, params))
        print(f"\n  force_assembly {label} ({mesh.n_elems} elems, "
              f"{mesh.n_dof} DOFs): {t*1000:.1f} ms")


class TestBenchMatvec:
    @pytest.mark.timeout(120)
    @pytest.mark.parametrize("nelems,label", [
        ((8, 4, 1), "8x4x1"),
        ((16, 8, 2), "16x8x2"),
        ((32, 8, 2), "32x8x2"),
    ])
    def test_bench_stiffness_matvec(self, nelems, label):
        mesh = HexMesh(dims=(80.0, 20.0, 2.0), nelems=nelems, bond_len=10.0)
        nh = NeoHookean(nu=0.45)
        engine = FEMEngine(mesh, nh)
        u = jnp.zeros(mesh.n_dof).at[mesh.moving_dofs_x].set(5.0)
        params = jnp.array([1.3138])

        Ke_all = engine._element_stiffnesses(u, params)
        v = jnp.ones(engine.n_free)

        t = _time_fn(lambda: engine._stiffness_matvec_free(Ke_all, v))
        print(f"\n  stiffness_matvec {label} ({engine.n_free} free DOFs): "
              f"{t*1000:.1f} ms")


class TestBenchDirectSolve:
    @pytest.mark.timeout(120)
    @pytest.mark.parametrize("nelems,label", [
        ((8, 4, 1), "8x4x1"),
        ((16, 8, 2), "16x8x2"),
        ((32, 8, 2), "32x8x2"),
    ])
    def test_bench_direct_solve(self, nelems, label):
        mesh = HexMesh(dims=(80.0, 20.0, 2.0), nelems=nelems, bond_len=10.0)
        nh = NeoHookean(nu=0.45)
        engine = FEMEngine(mesh, nh)
        u = jnp.zeros(mesh.n_dof).at[mesh.moving_dofs_x].set(5.0)
        params = jnp.array([1.3138])

        f_int, Ke_all = engine._force_and_element_stiffnesses(u, params)
        rhs = -f_int[mesh.free_dofs]

        t = _time_fn(lambda: engine._direct_solve_free(Ke_all, rhs))
        print(f"\n  direct_solve {label} ({engine.n_free} free DOFs): "
              f"{t*1000:.1f} ms")


class TestBenchFullFit:
    @pytest.mark.timeout(300)
    def test_bench_fit_nh(self):
        if not DATA_PATH.exists():
            pytest.skip(f"disp_smoothed.csv not found at {DATA_PATH}")
        mesh = HexMesh(dims=(80.0, 20.0, 2.0), nelems=(8, 4, 1), bond_len=10.0)
        d_bar, f_bar, _, _ = load_data(DATA_PATH, n_samples=10)
        nh = NeoHookean(nu=0.45)

        print(f"\n  Starting NH fit benchmark: {mesh.n_elems} elems, "
              f"{len(d_bar)} samples...")
        t0 = time.perf_counter()
        result = fit_model(nh, d_bar, f_bar, mesh, maxiter=20, verbose=True)
        t1 = time.perf_counter()
        print(f"\n  fit_nh 8x4x1 10samples: {t1-t0:.1f}s, "
              f"RMSE={result['rmse']:.4f}, iters={result['scipy_result'].nit}")
