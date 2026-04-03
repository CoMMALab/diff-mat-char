"""
Test suite for JAX material models (NeoHookean and MooneyRivlin).

Compares JAX autodiff derivatives against:
  - NumPy baseline outputs (captured before the rewrite)
  - Internal finite-difference checks
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import time
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from diff_mat_char.materials import NeoHookean, MooneyRivlin

BASELINES = os.path.join(os.path.dirname(__file__), 'baselines')


# ======================================================================
#  Fixtures
# ======================================================================

@pytest.fixture
def nh():
    return NeoHookean(nu=0.45)

@pytest.fixture
def mr():
    return MooneyRivlin(nu=0.45)

@pytest.fixture
def nh_baseline():
    return np.load(os.path.join(BASELINES, 'nh_material.npz'))

@pytest.fixture
def mr_baseline():
    return np.load(os.path.join(BASELINES, 'mr_material.npz'))

@pytest.fixture
def test_Fs():
    """5 test deformation gradients matching the baseline capture."""
    Fs = np.zeros((5, 3, 3))
    Fs[0] = np.eye(3)
    Fs[1] = np.diag([1.05, 1.0 / np.sqrt(1.05), 1.0 / np.sqrt(1.05)])
    Fs[2] = np.diag([1.30, 1.0 / np.sqrt(1.30), 1.0 / np.sqrt(1.30)])
    Fs[3] = np.array([[1.5, 0.1, 0.0], [0.05, 0.85, 0.0], [0.0, 0.0, 0.9]])
    Fs[4] = np.array([[1.2, 0.0, 0.0], [0.0, 1.15, 0.0],
                       [0.0, 0.0, 1.0 / (1.2 * 1.15)]])
    return jnp.array(Fs)


# ======================================================================
#  Neo-Hookean: PK1 vs baseline
# ======================================================================

class TestNeoHookeanBaseline:
    def test_pk1_vs_baseline(self, nh, nh_baseline):
        F = jnp.array(nh_baseline['F'])
        params = jnp.array(nh_baseline['params'])
        pk1_ref = nh_baseline['pk1']
        pk1_jax = np.array(nh.pk1_batch(F, params))
        max_diff = np.max(np.abs(pk1_jax - pk1_ref))
        print(f"\n  NH PK1 max|diff| = {max_diff:.2e} (atol=1e-12)")
        np.testing.assert_allclose(pk1_jax, pk1_ref, atol=1e-12,
            err_msg=f"NH PK1 baseline mismatch: max|diff|={max_diff}")

    def test_psi_vs_baseline(self, nh, nh_baseline):
        F = jnp.array(nh_baseline['F'])
        params = jnp.array(nh_baseline['params'])
        psi_ref = nh_baseline['psi']
        psi_jax = np.array(nh.psi_batch(F, params))
        max_diff = np.max(np.abs(psi_jax - psi_ref))
        print(f"\n  NH psi max|diff| = {max_diff:.2e} (atol=1e-12)")
        np.testing.assert_allclose(psi_jax, psi_ref, atol=1e-12,
            err_msg=f"NH psi baseline mismatch: max|diff|={max_diff}")

    def test_tangent_vs_baseline(self, nh, nh_baseline):
        """AD tangent should match stored analytical tangent."""
        F = jnp.array(nh_baseline['F'])
        params = jnp.array(nh_baseline['params'])
        tangent_ref = nh_baseline['tangent']
        tangent_jax = np.array(nh.dpk1_dF_batch(F, params))
        max_diff = np.max(np.abs(tangent_jax - tangent_ref))
        print(f"\n  NH tangent max|diff| = {max_diff:.2e} (atol=1e-8)")
        np.testing.assert_allclose(tangent_jax, tangent_ref, atol=1e-8,
            err_msg=f"NH tangent baseline mismatch: max|diff|={max_diff}")


# ======================================================================
#  Mooney-Rivlin: PK1 vs baseline
# ======================================================================

class TestMooneyRivlinBaseline:
    def test_pk1_vs_baseline(self, mr, mr_baseline):
        F = jnp.array(mr_baseline['F'])
        params = jnp.array(mr_baseline['params'])
        pk1_ref = mr_baseline['pk1']
        pk1_jax = np.array(mr.pk1_batch(F, params))
        max_diff = np.max(np.abs(pk1_jax - pk1_ref))
        print(f"\n  MR PK1 max|diff| = {max_diff:.2e} (atol=1e-12)")
        np.testing.assert_allclose(pk1_jax, pk1_ref, atol=1e-12,
            err_msg=f"MR PK1 baseline mismatch: max|diff|={max_diff}")

    def test_psi_vs_baseline(self, mr, mr_baseline):
        F = jnp.array(mr_baseline['F'])
        params = jnp.array(mr_baseline['params'])
        psi_ref = mr_baseline['psi']
        psi_jax = np.array(mr.psi_batch(F, params))
        max_diff = np.max(np.abs(psi_jax - psi_ref))
        print(f"\n  MR psi max|diff| = {max_diff:.2e} (atol=1e-12)")
        np.testing.assert_allclose(psi_jax, psi_ref, atol=1e-12,
            err_msg=f"MR psi baseline mismatch: max|diff|={max_diff}")


# ======================================================================
#  AD tangent vs finite differences
# ======================================================================

def _fd_tangent(model, F_single, params, eps=1e-6):
    """Central FD of PK1 w.r.t. F for a single (3,3) F."""
    T = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            Fp = np.array(F_single, dtype=np.float64).copy()
            Fm = np.array(F_single, dtype=np.float64).copy()
            Fp[k, l] += eps
            Fm[k, l] -= eps
            Pp = np.array(model.pk1_batch(jnp.array(Fp), params))
            Pm = np.array(model.pk1_batch(jnp.array(Fm), params))
            T[:, :, k, l] = (Pp - Pm) / (2.0 * eps)
    return T


class TestADTangentVsFD:
    def test_nh_tangent_ad_vs_fd(self, nh, test_Fs):
        params = jnp.array([1.3138])
        tangent_ad = np.array(nh.dpk1_dF_batch(test_Fs, params))
        for i in range(len(test_Fs)):
            if i == 0:
                continue  # skip identity (zero stress, trivial)
            T_fd = _fd_tangent(nh, test_Fs[i], params)
            max_rel = np.max(np.abs(tangent_ad[i] - T_fd) /
                           (np.abs(T_fd) + 1e-30))
            print(f"\n  NH tangent F[{i}]: max_rel_err={max_rel:.2e}")
            np.testing.assert_allclose(tangent_ad[i], T_fd, rtol=1e-5,
                                       err_msg=f"NH tangent mismatch at F[{i}]")

    def test_mr_tangent_ad_vs_fd(self, mr, test_Fs):
        params = jnp.array([0.0001, 0.2322, 0.1228])
        tangent_ad = np.array(mr.dpk1_dF_batch(test_Fs, params))
        for i in range(len(test_Fs)):
            if i == 0:
                continue
            T_fd = _fd_tangent(mr, test_Fs[i], params)
            max_rel = np.max(np.abs(tangent_ad[i] - T_fd) /
                           (np.abs(T_fd) + 1e-30))
            print(f"\n  MR tangent F[{i}]: max_rel_err={max_rel:.2e}")
            np.testing.assert_allclose(tangent_ad[i], T_fd, rtol=1e-5,
                                       err_msg=f"MR tangent mismatch at F[{i}]")


# ======================================================================
#  AD parameter derivatives vs finite differences
# ======================================================================

def _fd_dpk1_dp(model, F_single, params, eps=1e-7):
    """Forward FD of PK1 w.r.t. each param for a single (3,3) F."""
    P0 = np.array(model.pk1_batch(jnp.array(F_single), params))
    result = []
    for k in range(model.n_params):
        pp = np.array(params, dtype=np.float64).copy()
        pp[k] += eps
        Pp = np.array(model.pk1_batch(jnp.array(F_single), jnp.array(pp)))
        result.append((Pp - P0) / eps)
    return result


class TestADParamDerivVsFD:
    def test_nh_param_deriv_ad_vs_fd(self, nh, test_Fs):
        params = jnp.array([1.3138])
        dp_ad = nh.dpk1_dp_batch(test_Fs, params)  # list of (5, 3, 3)
        for i in range(len(test_Fs)):
            if i == 0:
                continue
            dp_fd = _fd_dpk1_dp(nh, test_Fs[i], params)
            for k in range(nh.n_params):
                max_rel = np.max(np.abs(np.array(dp_ad[k][i]) - dp_fd[k]) /
                               (np.abs(dp_fd[k]) + 1e-30))
                print(f"\n  NH dP/dp[{k}] at F[{i}]: max_rel_err={max_rel:.2e}")
                np.testing.assert_allclose(
                    np.array(dp_ad[k][i]), dp_fd[k], rtol=1e-4,
                    err_msg=f"NH dP/dp[{k}] mismatch at F[{i}]")

    def test_mr_param_deriv_ad_vs_fd(self, mr, test_Fs):
        params = jnp.array([0.0001, 0.2322, 0.1228])
        dp_ad = mr.dpk1_dp_batch(test_Fs, params)
        for i in range(len(test_Fs)):
            if i == 0:
                continue
            dp_fd = _fd_dpk1_dp(mr, test_Fs[i], params)
            for k in range(mr.n_params):
                max_rel = np.max(np.abs(np.array(dp_ad[k][i]) - dp_fd[k]) /
                               (np.abs(dp_fd[k]) + 1e-30))
                print(f"\n  MR dP/dp[{k}] at F[{i}]: max_rel_err={max_rel:.2e}")
                np.testing.assert_allclose(
                    np.array(dp_ad[k][i]), dp_fd[k], rtol=1e-4,
                    err_msg=f"MR dP/dp[{k}] mismatch at F[{i}]")


# ======================================================================
#  Shape checks
# ======================================================================

class TestShapes:
    def test_pk1_batch_shapes(self, nh, mr):
        params_nh = jnp.array([1.0])
        params_mr = jnp.array([0.1, 0.2, 0.05])

        # Single
        F1 = jnp.eye(3) * 1.1
        assert nh.pk1_batch(F1, params_nh).shape == (3, 3)
        assert mr.pk1_batch(F1, params_mr).shape == (3, 3)

        # Batch (5,)
        F5 = jnp.tile(F1, (5, 1, 1))
        assert nh.pk1_batch(F5, params_nh).shape == (5, 3, 3)
        assert mr.pk1_batch(F5, params_mr).shape == (5, 3, 3)

        # Batch (3, 4)
        F34 = jnp.tile(F1, (3, 4, 1, 1))
        assert nh.pk1_batch(F34, params_nh).shape == (3, 4, 3, 3)
        assert mr.pk1_batch(F34, params_mr).shape == (3, 4, 3, 3)
        print(f"\n  All PK1 batch shapes correct: (3,3), (5,3,3), (3,4,3,3)")

    def test_tangent_shapes(self, nh, mr):
        params_nh = jnp.array([1.0])
        params_mr = jnp.array([0.1, 0.2, 0.05])
        F = jnp.tile(jnp.eye(3) * 1.1, (4, 8, 1, 1))
        shape_nh = nh.dpk1_dF_batch(F, params_nh).shape
        shape_mr = mr.dpk1_dF_batch(F, params_mr).shape
        print(f"\n  NH tangent: {shape_nh}, MR tangent: {shape_mr}")
        assert shape_nh == (4, 8, 3, 3, 3, 3)
        assert shape_mr == (4, 8, 3, 3, 3, 3)

    def test_param_deriv_shapes(self, nh, mr):
        params_nh = jnp.array([1.0])
        params_mr = jnp.array([0.1, 0.2, 0.05])
        F = jnp.tile(jnp.eye(3) * 1.1, (4, 8, 1, 1))
        dp_nh = nh.dpk1_dp_batch(F, params_nh)
        assert len(dp_nh) == 1
        assert dp_nh[0].shape == (4, 8, 3, 3)
        dp_mr = mr.dpk1_dp_batch(F, params_mr)
        assert len(dp_mr) == 3
        for d in dp_mr:
            assert d.shape == (4, 8, 3, 3)
        print(f"\n  NH: {len(dp_nh)} param derivs, "
              f"MR: {len(dp_mr)} param derivs, all (4,8,3,3)")


# ======================================================================
#  Physical sanity checks
# ======================================================================

class TestPhysics:
    def test_energy_positive(self, nh, mr):
        """Psi > 0 for deformed states."""
        F = jnp.diag(jnp.array([1.3, 0.9, 0.85]))
        params_nh = jnp.array([1.0])
        params_mr = jnp.array([0.1, 0.2, 0.05])
        psi_nh = float(nh.psi_batch(F, params_nh))
        psi_mr = float(mr.psi_batch(F, params_mr))
        print(f"\n  psi_nh={psi_nh:.6f}, psi_mr={psi_mr:.6f} (both > 0)")
        assert psi_nh > 0, f"NH energy {psi_nh} <= 0"
        assert psi_mr > 0, f"MR energy {psi_mr} <= 0"

    def test_energy_zero_at_identity(self, nh, mr):
        """Psi = 0 at F = I (reference config)."""
        F = jnp.eye(3)
        params_nh = jnp.array([1.0])
        params_mr = jnp.array([0.1, 0.2, 0.05])
        psi_nh = float(nh.psi_batch(F, params_nh))
        psi_mr = float(mr.psi_batch(F, params_mr))
        print(f"\n  psi_nh(I)={psi_nh:.2e}, psi_mr(I)={psi_mr:.2e}")
        np.testing.assert_allclose(psi_nh, 0.0, atol=1e-15,
            err_msg=f"NH psi(I) = {psi_nh}, expected 0")
        np.testing.assert_allclose(psi_mr, 0.0, atol=1e-15,
            err_msg=f"MR psi(I) = {psi_mr}, expected 0")

    def test_stress_free_reference(self, nh, mr):
        """P(I, params) = 0 (stress-free in reference config)."""
        F = jnp.eye(3)
        params_nh = jnp.array([1.0])
        params_mr = jnp.array([0.1, 0.2, 0.05])
        P_nh = np.array(nh.pk1_batch(F, params_nh))
        P_mr = np.array(mr.pk1_batch(F, params_mr))
        max_nh = np.max(np.abs(P_nh))
        max_mr = np.max(np.abs(P_mr))
        print(f"\n  max|P_nh(I)|={max_nh:.2e}, max|P_mr(I)|={max_mr:.2e}")
        np.testing.assert_allclose(P_nh, 0.0, atol=1e-14,
            err_msg=f"NH P(I) not zero: max={max_nh}")
        np.testing.assert_allclose(P_mr, 0.0, atol=1e-14,
            err_msg=f"MR P(I) not zero: max={max_mr}")
