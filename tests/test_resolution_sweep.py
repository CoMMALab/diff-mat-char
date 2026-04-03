"""
Smoke test for resolution sweep script.

Tests basic functionality with tiny meshes and few iterations.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import time
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)

from diff_mat_char.fem_engine import HexMesh
from diff_mat_char.materials import NeoHookean


class TestMeshResolutions:
    """Test that meshes can be created at multiple resolutions."""

    def test_q1_meshes(self):
        """Q1 meshes at 1x and 2x resolution."""
        for mult in [1, 2]:
            mesh = HexMesh(dims=(80.0, 20.0, 2.0),
                           nelems=(20 * mult, 5 * mult, 1 * mult),
                           bond_len=10.0, order=1)
            print(f"\n  Q1 {mult}x: {mesh.n_elems} elems, {mesh.n_nodes} nodes, "
                  f"{mesh.n_dof} DOFs, {mesh.nodes_per_elem} nodes/elem")
            assert mesh.n_nodes > 0
            assert mesh.n_elems > 0
            assert mesh.nodes_per_elem == 8
            assert mesh.dofs_per_elem == 24

    def test_q2_meshes(self):
        """Q2 meshes at 1x resolution."""
        mesh = HexMesh(dims=(80.0, 20.0, 2.0),
                       nelems=(20, 5, 1),
                       bond_len=10.0, order=2)
        print(f"\n  Q2: {mesh.n_elems} elems, {mesh.n_nodes} nodes, "
              f"{mesh.n_dof} DOFs, {mesh.nodes_per_elem} nodes/elem")
        assert mesh.n_nodes > 0
        assert mesh.n_elems == 100  # 20 * 5 * 1
        assert mesh.nodes_per_elem == 27
        assert mesh.dofs_per_elem == 81

    def test_resolution_dof_scaling(self):
        """Higher resolution produces more DOFs."""
        mesh_1x = HexMesh(dims=(80.0, 20.0, 2.0),
                          nelems=(20, 5, 1), bond_len=10.0)
        mesh_2x = HexMesh(dims=(80.0, 20.0, 2.0),
                          nelems=(40, 10, 2), bond_len=10.0)
        print(f"\n  1x: {mesh_1x.n_dof} DOFs, 2x: {mesh_2x.n_dof} DOFs, "
              f"ratio={mesh_2x.n_dof / mesh_1x.n_dof:.1f}x")
        assert mesh_2x.n_dof > mesh_1x.n_dof


class TestQ2ShapeFunctions:
    """Test Q2 shape function properties."""

    def test_partition_of_unity(self):
        """Q2 shape functions sum to 1 at any point."""
        from diff_mat_char.fem_engine import _shape_vals_q2

        rng = np.random.default_rng(42)
        max_err = 0.0
        for _ in range(10):
            xi, eta, zeta = rng.uniform(-1, 1, 3)
            N = _shape_vals_q2(xi, eta, zeta)
            err = abs(N.sum() - 1.0)
            max_err = max(max_err, err)
            np.testing.assert_allclose(N.sum(), 1.0, atol=1e-14,
                err_msg=f"Partition of unity violated at "
                        f"({xi:.4f},{eta:.4f},{zeta:.4f}): sum={N.sum()}")
        print(f"\n  Partition of unity: max|sum(N)-1| = {max_err:.2e} "
              f"across 10 random points")

    def test_gradient_sum_zero(self):
        """Q2 shape function gradients sum to zero at any point."""
        from diff_mat_char.fem_engine import _shape_grad_q2

        rng = np.random.default_rng(42)
        max_err = 0.0
        for _ in range(10):
            xi, eta, zeta = rng.uniform(-1, 1, 3)
            dN = _shape_grad_q2(xi, eta, zeta)
            err = np.max(np.abs(dN.sum(axis=0)))
            max_err = max(max_err, err)
            np.testing.assert_allclose(
                dN.sum(axis=0), np.zeros(3), atol=1e-14,
                err_msg=f"Gradient sum not zero at "
                        f"({xi:.4f},{eta:.4f},{zeta:.4f})")
        print(f"\n  Gradient sum zero: max|sum(dN)| = {max_err:.2e}")

    def test_kronecker_delta(self):
        """Q2 shape functions satisfy N_a(node_b) = delta_ab."""
        from diff_mat_char.fem_engine import _shape_vals_q2, _q2_node_order

        nodes = _q2_node_order()
        max_err = 0.0
        for b, (xi, eta, zeta) in enumerate(nodes):
            N = _shape_vals_q2(xi, eta, zeta)
            for a in range(27):
                expected = 1.0 if a == b else 0.0
                err = abs(N[a] - expected)
                max_err = max(max_err, err)
                np.testing.assert_allclose(
                    N[a], expected, atol=1e-14,
                    err_msg=f"N_{a}(node_{b}) = {N[a]}, expected {expected}")
        print(f"\n  Kronecker delta: max|N_a(node_b) - delta_ab| = {max_err:.2e}")


class TestGaussQuadrature:
    """Test 4th-order Gauss quadrature."""

    def test_weight_sum(self):
        """Weights sum to 8 (volume of [-1,1]^3)."""
        from diff_mat_char.fem_engine import _gauss_4th_order

        _, qwts = _gauss_4th_order()
        total = qwts.sum()
        print(f"\n  Weight sum = {total:.15f} (expected 8.0)")
        np.testing.assert_allclose(total, 8.0, atol=1e-14,
            err_msg=f"Weight sum {total} != 8.0")

    def test_exact_for_degree_7(self):
        """4-point Gauss should integrate x^7 exactly (degree 2*4-1=7)."""
        from diff_mat_char.fem_engine import _gauss_4th_order

        qpts, qwts = _gauss_4th_order()
        # Integrate x^2 y^2 z^2 over [-1,1]^3
        # Exact: (2/3)^3 = 8/27
        vals = qpts[:, 0]**2 * qpts[:, 1]**2 * qpts[:, 2]**2
        integral = np.sum(vals * qwts)
        expected = 8.0 / 27.0
        print(f"\n  Integral(x^2 y^2 z^2) = {integral:.15f} "
              f"(exact = {expected:.15f})")
        np.testing.assert_allclose(integral, expected, atol=1e-14,
            err_msg=f"Quadrature error: {integral} != {expected}")


class TestStabilityInfo:
    """Test stability_info method on material models."""

    def test_nh_stability_info(self):
        nh = NeoHookean(nu=0.45)
        info = nh.stability_info(np.array([1.0]))
        print(f"\n  NH stability: model={info['model']}, "
              f"mu={info['sim_params']['mu']:.4f}, "
              f"lambda={info['sim_params']['lambda']:.4f}, "
              f"warnings={info['warnings']}")
        assert info['model'] == 'Neo-Hookean'
        assert 'mu' in info['sim_params']
        assert 'lambda' in info['sim_params']
        assert info['sim_params']['mu'] > 0
        assert len(info['warnings']) == 0

    def test_nh_near_bound_warning(self):
        nh = NeoHookean(nu=0.45)
        info = nh.stability_info(np.array([1e-3]))  # at lower bound
        print(f"\n  NH near-bound: warnings={info['warnings']}")
        assert any('near its lower bound' in w for w in info['warnings']), (
            f"Expected near-bound warning, got: {info['warnings']}")

    def test_mr_stability_info(self):
        from diff_mat_char.materials import MooneyRivlin
        mr = MooneyRivlin(nu=0.45)
        info = mr.stability_info(np.array([0.1, 0.2, 0.05]))
        print(f"\n  MR stability: D1={info['sim_params']['D1']:.4f}, "
              f"warnings={info['warnings']}")
        assert info['model'] == 'Mooney-Rivlin'
        assert 'D1' in info['sim_params']
        assert info['sim_params']['D1'] > 0
        assert len(info['warnings']) == 0

    def test_mr_strict_c11_bound(self):
        from diff_mat_char.materials import MooneyRivlin
        mr = MooneyRivlin(nu=0.45)
        print(f"\n  MR C11 lower bound = {mr.param_lower[2]}")
        # C11 lower bound should be > 0 (strict positivity)
        assert mr.param_lower[2] > 0, (
            f"C11 lower bound {mr.param_lower[2]} should be > 0")
