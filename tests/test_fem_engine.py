"""
Test suite for JAX FEM engine (HexMesh and FEMEngine).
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

BASELINES = os.path.join(os.path.dirname(__file__), 'baselines')


@pytest.fixture
def small_mesh():
    return HexMesh(dims=(80.0, 20.0, 2.0), nelems=(8, 4, 1), bond_len=10.0)

@pytest.fixture
def nh():
    return NeoHookean(nu=0.45)

@pytest.fixture
def engine_nh(small_mesh, nh):
    return FEMEngine(small_mesh, nh)

@pytest.fixture
def fem_baseline():
    return np.load(os.path.join(BASELINES, 'fem_engine.npz'))

@pytest.fixture
def newton_baseline():
    return np.load(os.path.join(BASELINES, 'newton_solve.npz'))


class TestDeformationGradient:
    def test_F_identity(self, engine_nh, small_mesh):
        u = jnp.zeros(small_mesh.n_dof)
        F_all = engine_nh._all_F(u)
        max_err = float(jnp.max(jnp.abs(
            F_all - jnp.eye(3)[None, None, :, :])))
        print(f"\n  F(u=0): max|F-I| = {max_err:.2e} across "
              f"{small_mesh.n_elems} elems x 8 qpts")
        for e in range(small_mesh.n_elems):
            for q in range(8):
                np.testing.assert_allclose(
                    np.array(F_all[e, q]), np.eye(3), atol=1e-14,
                    err_msg=f"F[{e},{q}] != I at zero displacement")

    def test_F_uniform_stretch(self, engine_nh, small_mesh):
        stretch = 0.1
        u = jnp.zeros(small_mesh.n_dof)
        x_coords = small_mesh.X[:, 0]
        u = u.at[jnp.arange(small_mesh.n_nodes) * 3].set(stretch * x_coords)
        F_all = engine_nh._all_F(u)
        f11_err = float(jnp.max(jnp.abs(F_all[:, :, 0, 0] - (1.0 + stretch))))
        print(f"\n  F11 at 10% stretch: max|F11-(1+s)| = {f11_err:.2e}")
        np.testing.assert_allclose(np.array(F_all[:, :, 0, 0]),
                                   1.0 + stretch, atol=1e-10,
                                   err_msg=f"F11 error: {f11_err}")
        np.testing.assert_allclose(np.array(F_all[:, :, 1, 1]), 1.0, atol=1e-14)
        np.testing.assert_allclose(np.array(F_all[:, :, 2, 2]), 1.0, atol=1e-14)


class TestForceAssembly:
    def test_force_zero_at_equilibrium(self, engine_nh, small_mesh):
        u = jnp.zeros(small_mesh.n_dof)
        params = jnp.array([1.0])
        f_int = engine_nh.global_force(u, params)
        max_f = float(jnp.max(jnp.abs(f_int)))
        print(f"\n  f_int(u=0): max|f| = {max_f:.2e}")
        np.testing.assert_allclose(np.array(f_int), 0.0, atol=1e-12,
            err_msg=f"Non-zero force at equilibrium: max|f|={max_f}")

    def test_force_vs_baseline(self, engine_nh, fem_baseline):
        u = jnp.array(fem_baseline['u'])
        params = jnp.array(fem_baseline['params'])
        f_ref = fem_baseline['f_int']
        f_jax = np.array(engine_nh.global_force(u, params))
        max_diff = np.max(np.abs(f_jax - f_ref))
        print(f"\n  force vs baseline: max|diff| = {max_diff:.2e}")
        np.testing.assert_allclose(f_jax, f_ref, atol=1e-10,
            err_msg=f"Force baseline mismatch: max|diff|={max_diff}")

    def test_F_vs_baseline(self, engine_nh, fem_baseline):
        u = jnp.array(fem_baseline['u'])
        F_ref = fem_baseline['F_all']
        F_jax = np.array(engine_nh._all_F(u))
        max_diff = np.max(np.abs(F_jax - F_ref))
        print(f"\n  F vs baseline: max|diff| = {max_diff:.2e}")
        np.testing.assert_allclose(F_jax, F_ref, atol=1e-12,
            err_msg=f"F baseline mismatch: max|diff|={max_diff}")


class TestStiffnessMatvec:
    def test_matvec_vs_dense(self, engine_nh, small_mesh):
        u = jnp.zeros(small_mesh.n_dof).at[small_mesh.moving_dofs_x].set(3.0)
        params = jnp.array([1.3138])
        Ke_all = engine_nh._element_stiffnesses(u, params)

        n_dof = small_mesh.n_dof
        K_dense = np.zeros((n_dof, n_dof))
        ed = np.array(small_mesh.elem_dofs)
        Ke_np = np.array(Ke_all)
        for e in range(small_mesh.n_elems):
            for i in range(24):
                for j in range(24):
                    K_dense[ed[e, i], ed[e, j]] += Ke_np[e, i, j]
        free = small_mesh.free_dofs
        K_ff_dense = K_dense[np.ix_(free, free)]

        rng = np.random.RandomState(42)
        v = jnp.array(rng.randn(len(free)))

        Kv_ebe = np.array(engine_nh._stiffness_matvec_free(Ke_all, v))
        Kv_dense = K_ff_dense @ np.array(v)
        max_diff = np.max(np.abs(Kv_ebe - Kv_dense))
        print(f"\n  matvec vs dense: max|diff| = {max_diff:.2e}, "
              f"n_free={len(free)}")
        np.testing.assert_allclose(Kv_ebe, Kv_dense, atol=1e-10,
            err_msg=f"Matvec mismatch: max|diff|={max_diff}")

    @pytest.mark.timeout(60)
    def test_sparse_solve_vs_dense(self, engine_nh, small_mesh):
        u = jnp.zeros(small_mesh.n_dof).at[small_mesh.moving_dofs_x].set(2.0)
        params = jnp.array([1.3138])
        Ke_all = engine_nh._element_stiffnesses(u, params)

        n_dof = small_mesh.n_dof
        K_dense = np.zeros((n_dof, n_dof))
        ed = np.array(small_mesh.elem_dofs)
        Ke_np = np.array(Ke_all)
        for e in range(small_mesh.n_elems):
            for i in range(24):
                for j in range(24):
                    K_dense[ed[e, i], ed[e, j]] += Ke_np[e, i, j]
        free = small_mesh.free_dofs
        K_ff = K_dense[np.ix_(free, free)]

        f_int = np.array(engine_nh.global_force(u, params))
        rhs = -f_int[free]
        x_dense = np.linalg.solve(K_ff, rhs)

        t0 = time.perf_counter()
        x_sp, info = engine_nh._direct_solve_free(Ke_all, jnp.array(rhs))
        dt = time.perf_counter() - t0
        max_diff = np.max(np.abs(np.array(x_sp) - x_dense))
        print(f"\n  sparse direct vs dense: info={info}, "
              f"max|diff|={max_diff:.2e}, time={dt:.3f}s")
        assert info == 0, f"Direct solve failed: info={info}"
        np.testing.assert_allclose(np.array(x_sp), x_dense, atol=1e-8,
            err_msg=f"Sparse vs dense mismatch: max|diff|={max_diff}")


class TestNewtonSolver:
    @pytest.mark.timeout(60)
    def test_newton_convergence(self, engine_nh):
        params = jnp.array([1.3138])
        t0 = time.perf_counter()
        u_eq, f_react, conv = engine_nh.solve_equilibrium_disp(
            params, applied_disp=5.0, tol=1e-4, max_iter=30, n_load_steps=5)
        dt = time.perf_counter() - t0
        print(f"\n  Newton d=5mm: conv={conv}, f_react={float(f_react):.4f} N, "
              f"time={dt:.2f}s")
        assert conv, "Newton did not converge at d=5mm"
        assert f_react > 0, f"Expected positive f_react, got {float(f_react)}"

    @pytest.mark.timeout(60)
    def test_newton_vs_baseline(self, engine_nh, newton_baseline):
        params = jnp.array(newton_baseline['params'])
        d = float(newton_baseline['applied_disp'])
        f_ref = float(newton_baseline['f_react'])
        u_eq, f_react, conv = engine_nh.solve_equilibrium_disp(
            params, applied_disp=d, tol=1e-4, max_iter=30, n_load_steps=5)
        diff = abs(float(f_react) - f_ref)
        print(f"\n  Newton vs baseline: d={d}mm, f_react={float(f_react):.6f}, "
              f"f_ref={f_ref:.6f}, |diff|={diff:.2e}")
        assert conv, "Newton did not converge"
        np.testing.assert_allclose(f_react, f_ref, atol=1e-3,
            err_msg=f"Newton baseline mismatch: f={float(f_react)} vs ref={f_ref}")

    @pytest.mark.timeout(120)
    def test_newton_large_disp(self, engine_nh):
        params = jnp.array([1.3138])
        t0 = time.perf_counter()
        u_eq, f_react, conv = engine_nh.solve_equilibrium_disp(
            params, applied_disp=25.0, tol=1e-4, max_iter=30, n_load_steps=15)
        dt = time.perf_counter() - t0
        print(f"\n  Newton d=25mm: conv={conv}, f_react={float(f_react):.4f} N, "
              f"time={dt:.2f}s")
        assert conv, "Newton did not converge at d=25mm"
        assert f_react > 0, f"Expected positive f_react, got {float(f_react)}"


class TestParamJacobian:
    def test_param_jacobian_ad_vs_fd(self, engine_nh, small_mesh):
        u = jnp.zeros(small_mesh.n_dof).at[small_mesh.moving_dofs_x].set(5.0)
        params = jnp.array([1.3138])
        dfint_dp_ad = np.array(engine_nh.global_force_param_deriv(u, params))

        eps = 1e-6
        f0 = np.array(engine_nh.global_force(u, params))
        dfint_dp_fd = np.zeros_like(dfint_dp_ad)
        for k in range(engine_nh.mat.n_params):
            pp = np.array(params, dtype=np.float64).copy()
            pp[k] += eps
            fp = np.array(engine_nh.global_force(u, jnp.array(pp)))
            dfint_dp_fd[:, k] = (fp - f0) / eps

        max_diff = np.max(np.abs(dfint_dp_ad - dfint_dp_fd))
        print(f"\n  param Jacobian AD vs FD: max|diff| = {max_diff:.2e}")
        # Use atol to handle near-zero entries where FD noise dominates
        np.testing.assert_allclose(dfint_dp_ad, dfint_dp_fd, atol=1e-6, rtol=1e-4,
            err_msg=f"Param Jacobian AD/FD mismatch: max|diff|={max_diff}")

    def test_param_jacobian_vs_baseline(self, engine_nh, fem_baseline):
        u = jnp.array(fem_baseline['u'])
        params = jnp.array(fem_baseline['params'])
        dfint_dp_ref = fem_baseline['dfint_dp']
        dfint_dp_jax = np.array(engine_nh.global_force_param_deriv(u, params))
        max_diff = np.max(np.abs(dfint_dp_jax - dfint_dp_ref))
        print(f"\n  param Jacobian vs baseline: max|diff| = {max_diff:.2e}")
        np.testing.assert_allclose(dfint_dp_jax, dfint_dp_ref, atol=1e-8,
            err_msg=f"Param Jacobian baseline mismatch: max|diff|={max_diff}")
