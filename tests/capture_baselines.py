#!/usr/bin/env python3
"""
Capture reference outputs from the current NumPy implementation.

Run this ONCE before the JAX rewrite to generate baseline .npz files
that the test suite will compare against.

Usage:
    cd parameter_fitting
    python tests/capture_baselines.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from diff_mat_char.materials import NeoHookean, MooneyRivlin
from diff_mat_char.fem_engine import HexMesh, FEMEngine

BASELINES_DIR = os.path.join(os.path.dirname(__file__), 'baselines')
os.makedirs(BASELINES_DIR, exist_ok=True)


def generate_test_F():
    """Generate 5 test deformation gradients for baseline comparison."""
    rng = np.random.RandomState(42)
    Fs = np.zeros((5, 3, 3))

    # 1. Identity
    Fs[0] = np.eye(3)

    # 2. Small uniaxial stretch (5%)
    Fs[1] = np.diag([1.05, 1.0 / np.sqrt(1.05), 1.0 / np.sqrt(1.05)])

    # 3. Moderate uniaxial stretch (30%)
    Fs[2] = np.diag([1.30, 1.0 / np.sqrt(1.30), 1.0 / np.sqrt(1.30)])

    # 4. Large stretch with shear
    Fs[3] = np.array([
        [1.5, 0.1, 0.0],
        [0.05, 0.85, 0.0],
        [0.0, 0.0, 0.9],
    ])

    # 5. Near-incompressible biaxial
    Fs[4] = np.array([
        [1.2, 0.0, 0.0],
        [0.0, 1.15, 0.0],
        [0.0, 0.0, 1.0 / (1.2 * 1.15)],
    ])

    return Fs


def capture_material_baselines():
    """Capture PK1, tangent, and parameter derivatives for both models."""
    Fs = generate_test_F()
    nu = 0.45

    # --- Neo-Hookean ---
    nh = NeoHookean(nu=nu)
    nh_params = [1.3138]  # fitted E

    nh_psi = nh.psi_batch(Fs, nh_params)
    nh_pk1 = nh.pk1_batch(Fs, nh_params)
    nh_tangent = nh.dpk1_dF_batch(Fs, nh_params)
    nh_dpk1_dp = nh.dpk1_dp_batch(Fs, nh_params)

    np.savez(os.path.join(BASELINES_DIR, 'nh_material.npz'),
             F=Fs, params=np.array(nh_params), nu=nu,
             psi=nh_psi, pk1=nh_pk1, tangent=nh_tangent,
             dpk1_dp_0=nh_dpk1_dp[0])

    print(f"NH material baselines saved (F shape {Fs.shape})")

    # --- Mooney-Rivlin ---
    mr = MooneyRivlin(nu=nu)
    mr_params = [0.0001, 0.2322, 0.1228]  # fitted params

    mr_psi = mr.psi_batch(Fs, mr_params)
    mr_pk1 = mr.pk1_batch(Fs, mr_params)
    mr_tangent = mr.dpk1_dF_batch(Fs, mr_params)
    mr_dpk1_dp = mr.dpk1_dp_batch(Fs, mr_params)

    np.savez(os.path.join(BASELINES_DIR, 'mr_material.npz'),
             F=Fs, params=np.array(mr_params), nu=nu,
             psi=mr_psi, pk1=mr_pk1, tangent=mr_tangent,
             dpk1_dp_0=mr_dpk1_dp[0],
             dpk1_dp_1=mr_dpk1_dp[1],
             dpk1_dp_2=mr_dpk1_dp[2])

    print(f"MR material baselines saved (F shape {Fs.shape})")


def capture_fem_baselines():
    """Capture FEM force vector and deformation gradients for a known state."""
    mesh = HexMesh(dims=(80.0, 20.0, 2.0), nelems=(8, 4, 1), bond_len=10.0)
    nh = NeoHookean(nu=0.45)
    engine = FEMEngine(mesh, nh)

    # Create a known displacement: 5mm stretch at moving end
    u = np.zeros(mesh.n_dof)
    u[mesh.moving_dofs_x] = 5.0

    params = [1.3138]

    # Deformation gradients
    F_all = engine._all_F(u)

    # Internal force
    f_int = engine.global_force(u, params)

    # Force + stiffness
    f_int2, K = engine.global_force_and_stiffness(u, params)

    # Parameter derivative
    dfint_dp = engine.global_force_param_deriv(u, params)

    # Stiffness diagonal (for preconditioner comparison)
    K_dense = K.toarray()
    K_diag = np.diag(K_dense)

    np.savez(os.path.join(BASELINES_DIR, 'fem_engine.npz'),
             mesh_nelems=np.array([8, 4, 1]),
             u=u, params=np.array(params),
             F_all=F_all,
             f_int=f_int,
             dfint_dp=dfint_dp,
             K_diag=K_diag,
             n_nodes=mesh.n_nodes, n_elems=mesh.n_elems, n_dof=mesh.n_dof)

    print(f"FEM baselines saved (mesh {mesh.n_elems} elems, {mesh.n_nodes} nodes)")

    # Also capture a Newton solve result for small displacement
    u_eq, f_react, conv = engine.solve_equilibrium_disp(
        params, applied_disp=5.0, tol=1e-4, max_iter=30, n_load_steps=5)

    np.savez(os.path.join(BASELINES_DIR, 'newton_solve.npz'),
             applied_disp=5.0, params=np.array(params),
             u_eq=u_eq, f_react=np.array(f_react), converged=conv,
             mesh_nelems=np.array([8, 4, 1]))

    print(f"Newton solve baseline saved (d=5mm, f_react={f_react:.4f}, conv={conv})")


def capture_fitting_baselines():
    """Save the known fitting results from the cluster run."""
    # These are from the fit_10265734.out output (20 samples, 32x8x2 mesh)
    np.savez(os.path.join(BASELINES_DIR, 'fit_results.npz'),
             nh_E=1.313816,
             nh_rmse=0.4581,
             mr_C10=0.0001,
             mr_C01=0.232158,
             mr_C11=0.122790,
             mr_rmse=0.0687,
             n_samples=20,
             mesh_res=np.array([32, 8, 2]),
             nu=0.45)

    print("Fitting result baselines saved (from cluster run)")


if __name__ == '__main__':
    print("Capturing baselines from NumPy implementation...\n")
    capture_material_baselines()
    capture_fem_baselines()
    capture_fitting_baselines()
    print("\nAll baselines captured.")
