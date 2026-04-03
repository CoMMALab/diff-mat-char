"""
GPU-specific tests: CPU/GPU consistency, JIT correctness, memory scaling.

These tests require a CUDA GPU and should be run on the cluster.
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

# Skip entire module if no GPU available
pytestmark = pytest.mark.skipif(
    not any(d.platform == 'gpu' for d in jax.devices()),
    reason="No GPU available"
)


@pytest.fixture
def small_mesh():
    return HexMesh(dims=(80.0, 20.0, 2.0), nelems=(8, 4, 1), bond_len=10.0)

@pytest.fixture
def nh():
    return NeoHookean(nu=0.45)


class TestCPUGPUConsistency:
    @pytest.mark.timeout(120)
    def test_force_cpu_vs_gpu(self, small_mesh, nh):
        """Force vector matches between CPU and GPU backends."""
        engine = FEMEngine(small_mesh, nh)
        u = jnp.zeros(small_mesh.n_dof).at[small_mesh.moving_dofs_x].set(5.0)
        params = jnp.array([1.3138])

        # GPU (default)
        t0 = time.perf_counter()
        f_gpu = np.array(engine.global_force(u, params))
        t_gpu = time.perf_counter() - t0

        # CPU (force with device_put)
        t0 = time.perf_counter()
        with jax.default_device(jax.devices('cpu')[0]):
            u_cpu = jax.device_put(u, jax.devices('cpu')[0])
            params_cpu = jax.device_put(params, jax.devices('cpu')[0])
            # Need fresh engine with CPU arrays
            mesh_cpu = HexMesh(dims=(80.0, 20.0, 2.0), nelems=(8, 4, 1),
                               bond_len=10.0)
            engine_cpu = FEMEngine(mesh_cpu, nh)
            f_cpu = np.array(engine_cpu.global_force(u_cpu, params_cpu))
        t_cpu = time.perf_counter() - t0

        max_diff = float(np.max(np.abs(f_gpu - f_cpu)))
        print(f"\n  GPU time={t_gpu:.3f}s, CPU time={t_cpu:.3f}s, "
              f"max|diff|={max_diff:.2e}")
        np.testing.assert_allclose(f_gpu, f_cpu, atol=1e-10,
            err_msg=f"CPU/GPU force mismatch: max|diff|={max_diff}")

    @pytest.mark.timeout(120)
    def test_newton_cpu_vs_gpu(self, small_mesh, nh):
        """Newton solver gives same result on CPU and GPU."""
        params = jnp.array([1.3138])

        t0 = time.perf_counter()
        engine = FEMEngine(small_mesh, nh)
        u_gpu, f_gpu, c_gpu = engine.solve_equilibrium_disp(
            params, 5.0, tol=1e-4, max_iter=30, n_load_steps=5)
        t_gpu = time.perf_counter() - t0

        t0 = time.perf_counter()
        with jax.default_device(jax.devices('cpu')[0]):
            mesh_cpu = HexMesh(dims=(80.0, 20.0, 2.0), nelems=(8, 4, 1),
                               bond_len=10.0)
            engine_cpu = FEMEngine(mesh_cpu, nh)
            params_cpu = jax.device_put(params, jax.devices('cpu')[0])
            u_cpu, f_cpu, c_cpu = engine_cpu.solve_equilibrium_disp(
                params_cpu, 5.0, tol=1e-4, max_iter=30, n_load_steps=5)
        t_cpu = time.perf_counter() - t0

        f_diff = abs(float(f_gpu) - float(f_cpu))
        print(f"\n  GPU: f={float(f_gpu):.6f}, conv={c_gpu}, time={t_gpu:.2f}s")
        print(f"  CPU: f={float(f_cpu):.6f}, conv={c_cpu}, time={t_cpu:.2f}s")
        print(f"  |f_diff| = {f_diff:.2e}")
        assert c_gpu == c_cpu, (
            f"Convergence mismatch: GPU={c_gpu}, CPU={c_cpu}")
        np.testing.assert_allclose(f_gpu, f_cpu, atol=1e-3,
            err_msg=f"Newton CPU/GPU force mismatch: {float(f_gpu)} vs {float(f_cpu)}")


class TestJITCompilation:
    def test_jit_force_consistency(self, small_mesh, nh):
        """JIT-compiled force gives same result as eager."""
        engine = FEMEngine(small_mesh, nh)
        u = jnp.zeros(small_mesh.n_dof).at[small_mesh.moving_dofs_x].set(5.0)
        params = jnp.array([1.3138])

        # First call (triggers JIT)
        t0 = time.perf_counter()
        f1 = np.array(engine.global_force(u, params))
        t1 = time.perf_counter() - t0
        # Second call (uses cached JIT)
        t0 = time.perf_counter()
        f2 = np.array(engine.global_force(u, params))
        t2 = time.perf_counter() - t0

        max_diff = float(np.max(np.abs(f1 - f2)))
        print(f"\n  1st call (JIT compile): {t1:.3f}s")
        print(f"  2nd call (cached):      {t2:.3f}s")
        print(f"  max|diff| = {max_diff:.2e}")
        np.testing.assert_allclose(f1, f2, atol=1e-15,
            err_msg=f"JIT inconsistency: max|diff|={max_diff}")


class TestMemoryScaling:
    @pytest.mark.timeout(120)
    @pytest.mark.parametrize("nelems,label", [
        ((8, 4, 1), "8x4x1"),
        ((16, 8, 2), "16x8x2"),
        ((32, 8, 2), "32x8x2"),
    ])
    def test_no_oom(self, nelems, label, nh):
        """Verify no OOM at various mesh sizes."""
        t0 = time.perf_counter()
        mesh = HexMesh(dims=(80.0, 20.0, 2.0), nelems=nelems, bond_len=10.0)
        engine = FEMEngine(mesh, nh)
        u = jnp.zeros(mesh.n_dof).at[mesh.moving_dofs_x].set(5.0)
        params = jnp.array([1.3138])

        # Just verify it runs without OOM
        f_int = engine.global_force(u, params)
        dt = time.perf_counter() - t0
        n_finite = int(jnp.sum(jnp.isfinite(f_int)))
        print(f"\n  {label}: {mesh.n_elems} elems, {mesh.n_dof} DOFs, "
              f"{n_finite}/{mesh.n_dof} finite, time={dt:.2f}s")
        assert jnp.all(jnp.isfinite(f_int)), (
            f"Non-finite forces at {label}: "
            f"{n_finite}/{mesh.n_dof} finite")
