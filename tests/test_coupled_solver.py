"""
Test suite for the coupled interface solver (Schumacher Sec IV-D).

Tests the single-d interface coupling:
  - Coupled matvec consistency with dense assembly
  - Coupled Jacobi preconditioner
  - Coupled direct solve (sparse)
  - Coupled Newton solver (convergence, force balance, displacement output)
  - Coupled parameter Jacobian
  - Q2 element support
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
from diff_mat_char.materials import NeoHookean


@pytest.fixture
def tiny_mesh():
    return HexMesh(dims=(20.0, 5.0, 2.0), nelems=(4, 2, 1), bond_len=2.5)

@pytest.fixture
def nh():
    return NeoHookean(nu=0.45)

@pytest.fixture
def engine(tiny_mesh, nh):
    return FEMEngine(tiny_mesh, nh)


class TestCoupledDofMap:
    def test_coupled_map_shape(self, engine, tiny_mesh):
        """Coupled DOF map has correct shapes."""
        print(f"\n  n_coupled={engine.n_coupled}, n_free={engine.n_free}, "
              f"n_elems={tiny_mesh.n_elems}")
        assert engine.n_coupled == engine.n_free + 1, (
            f"n_coupled={engine.n_coupled} != n_free+1={engine.n_free + 1}")
        assert engine.elem_coupled_map.shape == (
            tiny_mesh.n_elems, tiny_mesh.dofs_per_elem)
        assert engine.elem_coupled_mask.shape == engine.elem_coupled_map.shape
        assert engine.elem_moving_mask.shape == engine.elem_coupled_map.shape

    def test_coupled_map_entries(self, engine, tiny_mesh):
        """Free DOFs map to 0..n_free-1, moving_x map to n_free."""
        map_np = np.array(engine.elem_coupled_map)
        mask_np = np.array(engine.elem_coupled_mask)
        n_valid = 0
        for e in range(tiny_mesh.n_elems):
            for i in range(tiny_mesh.dofs_per_elem):
                if mask_np[e, i]:
                    n_valid += 1
                    assert map_np[e, i] >= 0
                    assert map_np[e, i] <= engine.n_free
        print(f"\n  Validated {n_valid} active DOF map entries "
              f"(max idx={engine.n_free})")


class TestCoupledMatvec:
    def test_matvec_shape(self, engine):
        """Coupled matvec returns correct shape."""
        params = jnp.array([1.0])
        u = jnp.zeros(engine.mesh.n_dof)
        Ke_all = engine._element_stiffnesses(u, params)
        v = jnp.ones(engine.n_coupled)
        Kv = engine._coupled_matvec(Ke_all, v)
        print(f"\n  matvec: input={v.shape}, output={Kv.shape}")
        assert Kv.shape == (engine.n_coupled,)

    def test_matvec_symmetry(self, engine):
        """K_coupled should be symmetric: v1^T K v2 = v2^T K v1."""
        params = jnp.array([1.0])
        u = jnp.zeros(engine.mesh.n_dof)
        Ke_all = engine._element_stiffnesses(u, params)

        rng = np.random.default_rng(42)
        v1 = jnp.array(rng.standard_normal(engine.n_coupled))
        v2 = jnp.array(rng.standard_normal(engine.n_coupled))

        Kv1 = engine._coupled_matvec(Ke_all, v1)
        Kv2 = engine._coupled_matvec(Ke_all, v2)

        dot1 = float(v1 @ Kv2)
        dot2 = float(v2 @ Kv1)
        print(f"\n  v1^T K v2 = {dot1:.10e}, v2^T K v1 = {dot2:.10e}, "
              f"diff = {abs(dot1 - dot2):.2e}")
        np.testing.assert_allclose(dot1, dot2, rtol=1e-10,
            err_msg=f"Symmetry violation: {dot1} != {dot2}")

    def test_matvec_zero_input(self, engine):
        """K_coupled @ 0 = 0."""
        params = jnp.array([1.0])
        u = jnp.zeros(engine.mesh.n_dof)
        Ke_all = engine._element_stiffnesses(u, params)
        v = jnp.zeros(engine.n_coupled)
        Kv = engine._coupled_matvec(Ke_all, v)
        norm = float(jnp.linalg.norm(Kv))
        print(f"\n  ||K @ 0|| = {norm:.2e}")
        assert norm < 1e-15, f"K @ 0 should be zero, got norm={norm}"


class TestCoupledPreconditioner:
    def test_precond_shape(self, engine):
        """Coupled preconditioner has correct shape."""
        params = jnp.array([1.0])
        u = jnp.zeros(engine.mesh.n_dof)
        Ke_all = engine._element_stiffnesses(u, params)
        diag = engine._coupled_jacobi_precond(Ke_all)
        print(f"\n  precond shape={diag.shape}, "
              f"range=[{float(jnp.min(diag)):.4e}, {float(jnp.max(diag)):.4e}]")
        assert diag.shape == (engine.n_coupled,)

    def test_precond_positive(self, engine):
        """All diagonal entries should be positive at zero displacement."""
        params = jnp.array([1.0])
        u = jnp.zeros(engine.mesh.n_dof)
        Ke_all = engine._element_stiffnesses(u, params)
        diag = engine._coupled_jacobi_precond(Ke_all)
        min_val = float(jnp.min(diag))
        print(f"\n  min(diag) = {min_val:.6e}")
        assert min_val > 0, f"Non-positive diagonal entry: min={min_val}"

    def test_kdd_vs_direct(self, engine):
        """K_dd should equal 1^T K_mm 1 (sum of moving_x-moving_x block)."""
        params = jnp.array([1.0])
        u = jnp.zeros(engine.mesh.n_dof)
        Ke_all = engine._element_stiffnesses(u, params)
        diag = engine._coupled_jacobi_precond(Ke_all)
        K_dd_precond = float(diag[engine.n_free])

        # Compute K_dd via matvec: K_coupled @ e_d where e_d = (0,...,0,1)
        e_d = jnp.zeros(engine.n_coupled).at[engine.n_free].set(1.0)
        Kv = engine._coupled_matvec(Ke_all, e_d)
        K_dd_matvec = float(Kv[engine.n_free])

        print(f"\n  K_dd (precond) = {K_dd_precond:.10e}, "
              f"K_dd (matvec) = {K_dd_matvec:.10e}")
        np.testing.assert_allclose(K_dd_precond, K_dd_matvec, rtol=1e-10,
            err_msg=f"K_dd precond={K_dd_precond} != matvec={K_dd_matvec}")


class TestCoupledDirectSolve:
    @pytest.mark.timeout(60)
    def test_direct_identity_rhs(self, engine):
        """Direct solver should solve K_coupled @ x = K_coupled @ v for known v."""
        params = jnp.array([1.0])
        u = jnp.zeros(engine.mesh.n_dof)
        Ke_all = engine._element_stiffnesses(u, params)

        rng = np.random.default_rng(123)
        v = jnp.array(rng.standard_normal(engine.n_coupled) * 0.01)
        rhs = engine._coupled_matvec(Ke_all, v)

        t0 = time.perf_counter()
        x, info = engine._direct_solve_coupled(Ke_all, rhs)
        dt = time.perf_counter() - t0

        err = float(jnp.linalg.norm(x - v))
        print(f"\n  Direct solve info={info}, ||x-v||={err:.2e}, time={dt:.3f}s")
        assert info == 0, f"Direct solve failed: info={info}"
        np.testing.assert_allclose(np.array(x), np.array(v), atol=1e-8,
            err_msg=f"Direct solve error: ||x-v||={err}")


class TestCoupledNewtonSolver:
    @pytest.mark.timeout(60)
    def test_convergence_small_force(self, engine):
        """Coupled solver converges for a small applied force."""
        params = jnp.array([1.0])
        t0 = time.perf_counter()
        u, d_sim, conv, _, _, _ = engine.solve_equilibrium_coupled(
            params, f_applied=1.0, n_load_steps=3, tol=1e-6)
        dt = time.perf_counter() - t0
        print(f"\n  d_sim={float(d_sim):.6f}, conv={conv}, time={dt:.2f}s")
        assert conv, "Coupled solver did not converge for f=1.0"
        assert d_sim > 0, f"Expected d_sim > 0, got {float(d_sim)}"

    @pytest.mark.timeout(60)
    def test_force_balance(self, engine):
        """Reaction force at equilibrium matches applied force."""
        params = jnp.array([1.0])
        f_applied = 2.0
        u, d_sim, conv, _, _, _ = engine.solve_equilibrium_coupled(
            params, f_applied=f_applied, n_load_steps=5, tol=1e-6)
        assert conv, "Coupled solver did not converge"

        # Verify force balance: sum(f_int[moving_x]) should equal f_applied
        f_int = engine.global_force(u, params)
        f_react = float(jnp.sum(f_int[engine.mesh.moving_dofs_x]))
        print(f"\n  f_applied={f_applied}, f_react={f_react:.6f}, "
              f"d_sim={float(d_sim):.6f}, diff={abs(f_react - f_applied):.2e}")
        np.testing.assert_allclose(f_react, f_applied, atol=1e-4,
            err_msg=f"Force balance: f_react={f_react} != f_applied={f_applied}")

    @pytest.mark.timeout(60)
    def test_displacement_vs_dirichlet(self, engine):
        """Coupled d_sim should give consistent force in Dirichlet mode."""
        params = jnp.array([1.0])
        f_applied = 2.0
        u, d_sim, conv, _, _, _ = engine.solve_equilibrium_coupled(
            params, f_applied=f_applied, n_load_steps=5, tol=1e-6)
        assert conv, "Coupled solver did not converge"

        # Run Dirichlet with d_sim as applied displacement
        u2, f_react, conv2 = engine.solve_equilibrium_disp(
            params, applied_disp=d_sim, n_load_steps=3, tol=1e-6)
        print(f"\n  coupled: f_applied={f_applied}, d_sim={float(d_sim):.6f}")
        print(f"  dirichlet(d_sim): f_react={float(f_react):.6f}, conv={conv2}")
        assert conv2, "Dirichlet solver did not converge"
        np.testing.assert_allclose(f_react, f_applied, atol=0.01,
            err_msg=f"Coupled-Dirichlet inconsistency: "
                    f"f_react={float(f_react)} vs f_applied={f_applied}")

    @pytest.mark.timeout(60)
    def test_uniform_interface(self, engine):
        """All moving_x DOFs should have the same displacement after solve."""
        params = jnp.array([1.0])
        u, d_sim, conv, _, _, _ = engine.solve_equilibrium_coupled(
            params, f_applied=1.5, n_load_steps=3, tol=1e-6)
        assert conv, "Coupled solver did not converge"

        moving_x = engine.mesh.moving_dofs_x
        u_interface = np.array(u[moving_x])
        spread = float(np.max(np.abs(u_interface - d_sim)))
        print(f"\n  d_sim={float(d_sim):.6f}, "
              f"interface spread={spread:.2e}, "
              f"n_moving_x={len(moving_x)}")
        np.testing.assert_allclose(u_interface, d_sim, atol=1e-10,
            err_msg=f"Non-uniform interface: spread={spread}")


class TestCoupledParamDeriv:
    def test_shape(self, engine):
        """Coupled parameter Jacobian has shape (n_coupled, n_params)."""
        params = jnp.array([1.0])
        u = jnp.zeros(engine.mesh.n_dof)
        J = engine.global_force_param_deriv_coupled(u, params)
        print(f"\n  Jacobian shape={J.shape}, expected="
              f"({engine.n_coupled}, {engine.mat.n_params})")
        assert J.shape == (engine.n_coupled, engine.mat.n_params)

    def test_consistency_with_full(self, engine):
        """Coupled Jacobian matches projection of full Jacobian."""
        params = jnp.array([1.0])
        u = jnp.zeros(engine.mesh.n_dof)

        J_full = engine.global_force_param_deriv(u, params)
        J_coupled = engine.global_force_param_deriv_coupled(u, params)

        mesh = engine.mesh
        J_free = J_full[mesh.free_dofs]
        J_d = jnp.sum(J_full[mesh.moving_dofs_x], axis=0, keepdims=True)
        J_expected = jnp.concatenate([J_free, J_d], axis=0)

        err = float(jnp.linalg.norm(J_coupled - J_expected))
        print(f"\n  ||J_coupled - J_projected|| = {err:.2e}")
        np.testing.assert_allclose(
            np.array(J_coupled), np.array(J_expected), atol=1e-14,
            err_msg=f"Coupled vs projected Jacobian mismatch: ||diff||={err}")


class TestQ2CoupledSolver:
    @pytest.fixture
    def tiny_q2_mesh(self):
        return HexMesh(dims=(20.0, 5.0, 2.0), nelems=(2, 1, 1),
                       bond_len=2.5, order=2)

    @pytest.fixture
    def engine_q2(self, tiny_q2_mesh, nh):
        return FEMEngine(tiny_q2_mesh, nh)

    @pytest.mark.timeout(120)
    def test_q2_convergence(self, engine_q2):
        """Q2 coupled solver converges."""
        params = jnp.array([1.0])
        t0 = time.perf_counter()
        u, d_sim, conv, _, _, _ = engine_q2.solve_equilibrium_coupled(
            params, f_applied=1.0, n_load_steps=3, tol=1e-6)
        dt = time.perf_counter() - t0
        print(f"\n  Q2: d_sim={float(d_sim):.6f}, conv={conv}, time={dt:.2f}s")
        assert conv, "Q2 coupled solver did not converge"
        assert d_sim > 0, f"Expected d_sim > 0, got {float(d_sim)}"

    @pytest.mark.timeout(120)
    def test_q2_force_balance(self, engine_q2):
        """Q2 force balance at equilibrium."""
        params = jnp.array([1.0])
        f_applied = 1.5
        t0 = time.perf_counter()
        u, d_sim, conv, _, _, _ = engine_q2.solve_equilibrium_coupled(
            params, f_applied=f_applied, n_load_steps=5, tol=1e-6)
        dt = time.perf_counter() - t0
        assert conv, "Q2 coupled solver did not converge"
        f_int = engine_q2.global_force(u, params)
        f_react = float(jnp.sum(f_int[engine_q2.mesh.moving_dofs_x]))
        print(f"\n  Q2: f_applied={f_applied}, f_react={f_react:.6f}, "
              f"d_sim={float(d_sim):.6f}, time={dt:.2f}s")
        np.testing.assert_allclose(f_react, f_applied, atol=1e-3,
            err_msg=f"Q2 force balance: f_react={f_react} != f_applied={f_applied}")
