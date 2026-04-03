"""
Test suite for the Schumacher Eq. (1) objective and gradient.

Tests:
  - Forward solve (coupled, force-controlled)
  - Objective value computation
  - Gradient vs finite differences for params AND forces
  - FittingProblemSchumacher pack/unpack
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
from diff_mat_char.fitting import (forward_solve_coupled, compute_gradient_coupled,
                            FittingProblemSchumacher)


@pytest.fixture
def tiny_mesh():
    return HexMesh(dims=(20.0, 5.0, 2.0), nelems=(4, 2, 1), bond_len=2.5)

@pytest.fixture
def nh():
    return NeoHookean(nu=0.45)

@pytest.fixture
def engine(tiny_mesh, nh):
    return FEMEngine(tiny_mesh, nh)

@pytest.fixture
def test_data():
    """Small 3-sample dataset."""
    d_bar = np.array([1.0, 2.0, 3.0])
    f_bar = np.array([0.5, 1.2, 2.1])
    return d_bar, f_bar


class TestForwardSolveCoupled:
    @pytest.mark.timeout(60)
    def test_converges(self, engine, test_data):
        """Coupled forward solve converges for all samples."""
        d_bar, f_bar = test_data
        params = jnp.array([1.0])
        forces = np.array(f_bar)
        print(f"\n  [coupled fwd] params={np.array(params)}, "
              f"{len(d_bar)} samples")

        t0 = time.perf_counter()
        u_all, d_sim, _, _, conv = forward_solve_coupled(
            engine, params, forces, d_bar,
            n_load_steps_first=5, tol=1e-6)
        dt = time.perf_counter() - t0

        print(f"  [coupled fwd] d_sim={d_sim}, conv={conv}, time={dt:.2f}s")
        assert conv, "Coupled forward solve did not converge"
        assert len(u_all) == len(d_bar), (
            f"Expected {len(d_bar)} solutions, got {len(u_all)}")
        assert d_sim.shape == (3,), f"d_sim shape {d_sim.shape} != (3,)"
        assert all(np.isfinite(d_sim)), (
            f"Non-finite d_sim: {d_sim[~np.isfinite(d_sim)]}")

    @pytest.mark.timeout(60)
    def test_positive_displacement(self, engine, test_data):
        """Positive forces produce positive displacements."""
        d_bar, f_bar = test_data
        params = jnp.array([1.0])
        forces = np.array(f_bar)

        _, d_sim, _, _, _ = forward_solve_coupled(
            engine, params, forces, d_bar,
            n_load_steps_first=5, tol=1e-6)

        print(f"\n  [positive d] forces={forces}, d_sim={d_sim}")
        assert all(d_sim > 0), (
            f"Expected all positive displacements but got d_sim={d_sim}")

    @pytest.mark.timeout(60)
    def test_monotonic_displacement(self, engine, test_data):
        """Larger forces should produce larger displacements."""
        d_bar, f_bar = test_data
        params = jnp.array([1.0])
        forces = np.array(f_bar)

        _, d_sim, _, _, _ = forward_solve_coupled(
            engine, params, forces, d_bar,
            n_load_steps_first=5, tol=1e-6)

        print(f"\n  [monotonic] forces={forces}, d_sim={d_sim}")
        # Forces are monotonically increasing -> displacements should be too
        for i in range(len(d_sim) - 1):
            if forces[i] < forces[i+1]:
                assert d_sim[i] < d_sim[i+1], (
                    f"Non-monotonic: d_sim[{i}]={d_sim[i]:.6f} >= "
                    f"d_sim[{i+1}]={d_sim[i+1]:.6f} but "
                    f"forces[{i}]={forces[i]} < forces[{i+1}]={forces[i+1]}")


class TestSchumacherObjective:
    @pytest.mark.timeout(60)
    def test_objective_value(self, engine, test_data):
        """Objective value is non-negative and finite."""
        d_bar, f_bar = test_data
        params = jnp.array([1.0])
        forces = np.array(f_bar)
        w_f = 1.0

        u_all, d_sim, _, _, _ = forward_solve_coupled(
            engine, params, forces, d_bar,
            n_load_steps_first=5, tol=1e-6)

        obj_d = 0.5 * np.sum((d_sim - d_bar)**2)
        obj_f = w_f * 0.5 * np.sum((forces - f_bar)**2)
        obj = obj_d + obj_f

        print(f"\n  [obj] obj_d={obj_d:.6f}, obj_f={obj_f:.2e}, total={obj:.6f}")
        assert obj >= 0, f"Objective {obj} is negative"
        assert np.isfinite(obj), f"Objective {obj} is not finite"
        # Forces initialized at f_bar, so force term should be zero
        np.testing.assert_allclose(obj_f, 0.0, atol=1e-15,
            err_msg=f"Force term should be zero when forces==f_bar, got {obj_f}")


class TestSchumacherGradient:
    @pytest.mark.timeout(120)
    def test_grad_p_vs_fd(self, engine, test_data):
        """Param gradient matches central finite differences."""
        d_bar, f_bar = test_data
        params = jnp.array([1.0])
        forces = np.array(f_bar)
        w_f = 1.0

        print(f"\n  [grad_p] Computing adjoint gradient...")
        t0 = time.perf_counter()
        u_all, d_sim, Ke_list, lu_list, _ = forward_solve_coupled(
            engine, params, forces, d_bar,
            n_load_steps_first=5, tol=1e-6)
        grad_p, _ = compute_gradient_coupled(
            engine, params, forces, d_bar, f_bar,
            u_all, d_sim, Ke_list, lu_list, w_f)
        t_adj = time.perf_counter() - t0

        # Central FD
        print(f"  [grad_p] Computing FD gradient...")
        t0 = time.perf_counter()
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
        fd_grad = (obj_p - obj_m) / (2 * eps)
        t_fd = time.perf_counter() - t0

        print(f"  [grad_p] AD={float(grad_p[0]):.6e}, FD={fd_grad:.6e}, "
              f"times: adj={t_adj:.2f}s fd={t_fd:.2f}s")

        np.testing.assert_allclose(
            float(grad_p[0]), fd_grad, rtol=1e-3,
            err_msg=f"Param gradient mismatch: AD={float(grad_p[0]):.6e}, "
                    f"FD={fd_grad:.6e}")

    @pytest.mark.timeout(120)
    def test_grad_f_vs_fd(self, engine, test_data):
        """Force gradient for sample 0 matches finite differences."""
        d_bar, f_bar = test_data
        params = jnp.array([1.0])
        forces = np.array(f_bar)
        w_f = 1.0

        print(f"\n  [grad_f] Computing adjoint gradient...")
        t0 = time.perf_counter()
        u_all, d_sim, Ke_list, lu_list, _ = forward_solve_coupled(
            engine, params, forces, d_bar,
            n_load_steps_first=5, tol=1e-6)
        _, grad_f = compute_gradient_coupled(
            engine, params, forces, d_bar, f_bar,
            u_all, d_sim, Ke_list, lu_list, w_f)
        t_adj = time.perf_counter() - t0

        # Central FD for forces[0]
        print(f"  [grad_f] Computing FD gradient for forces[0]...")
        t0 = time.perf_counter()
        eps = 1e-5
        fp = forces.copy(); fp[0] += eps
        _, d_p, _, _, _ = forward_solve_coupled(
            engine, params, fp, d_bar,
            n_load_steps_first=5, tol=1e-6)
        fm = forces.copy(); fm[0] -= eps
        _, d_m, _, _, _ = forward_solve_coupled(
            engine, params, fm, d_bar,
            n_load_steps_first=5, tol=1e-6)

        obj_p = 0.5 * np.sum((d_p - d_bar)**2) + w_f * 0.5 * np.sum((fp - f_bar)**2)
        obj_m = 0.5 * np.sum((d_m - d_bar)**2) + w_f * 0.5 * np.sum((fm - f_bar)**2)
        fd_grad_f0 = (obj_p - obj_m) / (2 * eps)
        t_fd = time.perf_counter() - t0

        print(f"  [grad_f] AD={grad_f[0]:.6e}, FD={fd_grad_f0:.6e}, "
              f"full_grad_f={grad_f}, "
              f"times: adj={t_adj:.2f}s fd={t_fd:.2f}s")

        np.testing.assert_allclose(
            grad_f[0], fd_grad_f0, rtol=1e-3,
            err_msg=f"Force gradient mismatch: AD={grad_f[0]:.6e}, "
                    f"FD={fd_grad_f0:.6e}")


class TestFittingProblemSchumacher:
    def test_pack_unpack(self, engine, test_data):
        """Pack/unpack round-trips correctly."""
        d_bar, f_bar = test_data
        problem = FittingProblemSchumacher(engine, d_bar, f_bar)

        y = np.concatenate([np.array([1.0]), f_bar])
        params, forces = problem._unpack(y)

        print(f"\n  [pack] y={y} -> params={np.array(params)}, forces={forces}")
        np.testing.assert_allclose(np.array(params), [1.0])
        np.testing.assert_allclose(forces, f_bar)

    @pytest.mark.timeout(120)
    def test_objective_and_gradient(self, engine, test_data):
        """objective_and_gradient returns finite values with correct shapes."""
        d_bar, f_bar = test_data
        problem = FittingProblemSchumacher(engine, d_bar, f_bar, w_f=1.0)

        y = np.concatenate([np.array([1.0]), f_bar])
        t0 = time.perf_counter()
        obj, grad = problem.objective_and_gradient(y)
        dt = time.perf_counter() - t0

        print(f"\n  [obj+grad] obj={obj:.6f}, grad_norm={np.linalg.norm(grad):.6e}, "
              f"grad={grad}, time={dt:.2f}s")

        assert np.isfinite(obj), f"Objective {obj} is not finite"
        assert obj >= 0, f"Objective {obj} is negative"
        assert grad.shape == (1 + len(f_bar),), (
            f"Gradient shape {grad.shape} != ({1 + len(f_bar)},)")
        assert all(np.isfinite(grad)), (
            f"Non-finite gradient entries: {grad[~np.isfinite(grad)]}")
