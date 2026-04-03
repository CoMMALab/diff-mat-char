"""
Test adjoint gradient correctness (Schumacher coupled formulation).

The Dirichlet-mode gradient tests have been removed; see
test_schumacher_objective.py for gradient vs FD validation.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import time
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from diff_mat_char.fem_engine import HexMesh, FEMEngine
from diff_mat_char.materials import NeoHookean, MooneyRivlin
from diff_mat_char.fitting import forward_solve_coupled, compute_gradient_coupled


@pytest.fixture
def small_mesh():
    return HexMesh(dims=(20.0, 5.0, 2.0), nelems=(4, 2, 1), bond_len=2.5)

@pytest.fixture
def test_data():
    """Small displacement-force dataset for gradient tests."""
    return (np.array([1.0, 2.0, 3.0]),
            np.array([0.5, 1.2, 2.1]))


class TestGradientVsFD:
    @pytest.mark.timeout(120)
    def test_gradient_nh_vs_fd(self, small_mesh, test_data):
        """NH coupled gradient matches central FD of Schumacher objective."""
        d_bar, f_bar = test_data
        nh = NeoHookean(nu=0.45)
        engine = FEMEngine(small_mesh, nh)
        params = jnp.array([1.0])
        forces = np.array(f_bar)
        w_f = 1.0
        print(f"\n  [NH grad] {len(d_bar)} samples, params={np.array(params)}")

        t0 = time.perf_counter()
        u_all, d_sim, Ke_list, lu_list, _ = forward_solve_coupled(
            engine, params, forces, d_bar,
            n_load_steps_first=5, tol=1e-6)
        grad_p, grad_f = compute_gradient_coupled(
            engine, params, forces, d_bar, f_bar,
            u_all, d_sim, Ke_list, lu_list, w_f)
        t_adj = time.perf_counter() - t0
        print(f"  [NH grad] Adjoint grad_p: {np.array(grad_p)}, "
              f"grad_f: {np.array(grad_f)}, time={t_adj:.2f}s")

        # Central FD for param
        eps = 1e-5
        pp = jnp.array([1.0 + eps])
        _, d_p, _, _, _ = forward_solve_coupled(
            engine, pp, forces, d_bar,
            n_load_steps_first=5, tol=1e-6)
        pm = jnp.array([1.0 - eps])
        _, d_m, _, _, _ = forward_solve_coupled(
            engine, pm, forces, d_bar,
            n_load_steps_first=5, tol=1e-6)

        obj_p = 0.5 * np.sum((d_p - d_bar)**2) + w_f * 0.5 * np.sum((forces - f_bar)**2)
        obj_m = 0.5 * np.sum((d_m - d_bar)**2) + w_f * 0.5 * np.sum((forces - f_bar)**2)
        fd_grad_p = (obj_p - obj_m) / (2 * eps)
        print(f"  [NH grad] FD grad_p: {fd_grad_p:.6e}")

        np.testing.assert_allclose(
            float(grad_p[0]), fd_grad_p, rtol=1e-3,
            err_msg=f"NH param gradient mismatch: AD={float(grad_p[0]):.6e}, "
                    f"FD={fd_grad_p:.6e}")

    @pytest.mark.timeout(300)
    def test_gradient_mr_vs_fd(self, small_mesh, test_data):
        """MR coupled gradient matches central FD for each param."""
        d_bar, f_bar = test_data
        mr = MooneyRivlin(nu=0.45)
        engine = FEMEngine(small_mesh, mr)
        params = jnp.array([0.1, 0.2, 0.05])
        forces = np.array(f_bar)
        w_f = 1.0
        print(f"\n  [MR grad] {len(d_bar)} samples, params={np.array(params)}")

        t0 = time.perf_counter()
        u_all, d_sim, Ke_list, lu_list, _ = forward_solve_coupled(
            engine, params, forces, d_bar,
            n_load_steps_first=5, tol=1e-6)
        grad_p, _ = compute_gradient_coupled(
            engine, params, forces, d_bar, f_bar,
            u_all, d_sim, Ke_list, lu_list, w_f)
        t_adj = time.perf_counter() - t0
        print(f"  [MR grad] Adjoint gradient: {np.array(grad_p)}, "
              f"time={t_adj:.2f}s")

        # Central FD for each parameter
        eps = 1e-5
        grad_fd = np.zeros(3)
        for k in range(3):
            pp = np.array([0.1, 0.2, 0.05])
            pp[k] += eps
            _, d_p, _, _, _ = forward_solve_coupled(
                engine, jnp.array(pp), forces, d_bar,
                n_load_steps_first=5, tol=1e-6)
            pp[k] -= 2 * eps
            _, d_m, _, _, _ = forward_solve_coupled(
                engine, jnp.array(pp), forces, d_bar,
                n_load_steps_first=5, tol=1e-6)
            obj_p = 0.5 * np.sum((d_p - d_bar)**2) + w_f * 0.5 * np.sum((forces - f_bar)**2)
            obj_m = 0.5 * np.sum((d_m - d_bar)**2) + w_f * 0.5 * np.sum((forces - f_bar)**2)
            grad_fd[k] = (obj_p - obj_m) / (2 * eps)
            print(f"  [MR grad] FD param {k}: done")
        print(f"  [MR grad] FD gradient: {grad_fd}")

        rel_err = np.abs(np.array(grad_p) - grad_fd) / (np.abs(grad_fd) + 1e-30)
        print(f"  [MR grad] Relative errors: {rel_err}")

        np.testing.assert_allclose(np.array(grad_p), grad_fd, rtol=1e-2, atol=1e-2,
            err_msg=f"MR adjoint gradient {np.array(grad_p)} != FD {grad_fd}")
