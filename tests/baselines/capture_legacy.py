#!/usr/bin/env python3
"""Capture reference outputs from the legacy hex-FEM engine.

This script imports ``diff_mat_char.fem_engine``, which only exists at the
``legacy-hex-fem`` tag. It is kept next to its outputs as the record of how they
were produced; to regenerate them, check out that tag and run it there:

    git worktree add ../dmc-legacy legacy-hex-fem
    PYTHONPATH=../dmc-legacy/src python tests/baselines/capture_legacy.py

Outputs (written beside this file):

    legacy_materials.npz   psi and PK1 of each legacy material at fixed F
    legacy_forward.npz     displacement-controlled force-displacement curves
                           on a ladder of hex meshes, at fixed parameters
    legacy_manifest.json   parameters, mesh ladder, timings, convergence flags

The curves are the acceptance target for the tet-based diff-vbd forward solve:
same specimen (80 x 20 x 2 mm, 10 mm bonded at each end), same parameters, same
prescribed grip displacements, compare reaction force.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

from diff_mat_char.fem_engine import FEMEngine, HexMesh
from diff_mat_char.fitting import forward_solve, load_data
from diff_mat_char.materials import MooneyRivlin, NeoHookean

# fitting.py switches x64 off at import; the reference should be float64.
jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "examples" / "disp_smoothed.csv"

NU = 0.45
DIMS = (80.0, 20.0, 2.0)
BOND_LEN = 10.0
N_SAMPLES = 20

# Fitted values from the legacy cluster run (20 samples, 32x8x2 Q1, nu=0.45).
MODELS = {
    "nh": (NeoHookean, [1.313816]),
    "mr": (MooneyRivlin, [0.0001, 0.232158, 0.122790]),
}

# (label, nelems, order). Q2 is the closest thing to a locking-free reference.
MESHES = [
    ("q1_8x4x1", (8, 4, 1), 1),
    ("q1_16x4x1", (16, 4, 1), 1),
    ("q1_32x8x2", (32, 8, 2), 1),
    ("q1_64x16x2", (64, 16, 2), 1),
    ("q2_16x4x1", (16, 4, 1), 2),
]


def test_deformation_gradients():
    f = np.zeros((5, 3, 3))
    f[0] = np.eye(3)
    f[1] = np.diag([1.05, 1.05**-0.5, 1.05**-0.5])
    f[2] = np.diag([1.30, 1.30**-0.5, 1.30**-0.5])
    f[3] = [[1.5, 0.1, 0.0], [0.05, 0.85, 0.0], [0.0, 0.0, 0.9]]
    f[4] = np.diag([1.2, 1.15, 1.0 / (1.2 * 1.15)])
    return f


def capture_materials():
    f = jnp.asarray(test_deformation_gradients())
    out = {"F": np.asarray(f), "nu": NU}
    for name, (cls, params) in MODELS.items():
        material = cls(nu=NU)
        p = jnp.asarray(params)
        out[f"{name}_params"] = np.asarray(p)
        out[f"{name}_psi"] = np.asarray(material.psi_batch(f, p))
        out[f"{name}_pk1"] = np.asarray(material.pk1_batch(f, p))
    np.savez(HERE / "legacy_materials.npz", **out)
    print("materials saved", flush=True)


def capture_forward():
    d_bar, f_bar, _, _ = load_data(DATA, n_samples=N_SAMPLES)
    out = {"d_bar": d_bar, "f_bar": f_bar}
    manifest = {
        "legacy_tag": "legacy-hex-fem",
        "nu": NU,
        "dims_mm": DIMS,
        "bond_len_mm": BOND_LEN,
        "n_samples": N_SAMPLES,
        "data": "examples/disp_smoothed.csv",
        "precision": "float64",
        "jax": jax.__version__,
        "models": {name: params for name, (_, params) in MODELS.items()},
        "curves": {},
    }
    for label, nelems, order in MESHES:
        mesh = HexMesh(dims=DIMS, nelems=nelems, bond_len=BOND_LEN, order=order)
        for name, (cls, params) in MODELS.items():
            engine = FEMEngine(mesh, cls(nu=NU))
            start = time.perf_counter()
            _, f_sim, converged = forward_solve(
                engine, jnp.asarray(params), d_bar, f_bar, tol=1e-6, max_iter=50
            )
            elapsed = time.perf_counter() - start
            key = f"{name}_{label}"
            out[f"f_sim_{key}"] = np.asarray(f_sim)
            rmse = float(np.sqrt(np.mean((np.asarray(f_sim) - f_bar) ** 2)))
            manifest["curves"][key] = {
                "nelems": nelems,
                "order": order,
                "n_dof": int(mesh.n_dof),
                "converged": bool(converged),
                "rmse_vs_data_N": rmse,
                "f_at_max_disp_N": float(f_sim[np.argmax(d_bar)]),
                "seconds": round(elapsed, 1),
            }
            print(key, manifest["curves"][key], flush=True)
            np.savez(HERE / "legacy_forward.npz", **out)
            (HERE / "legacy_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    if not hasattr(sys.modules["diff_mat_char.fem_engine"], "HexMesh"):
        raise SystemExit("run this against the legacy-hex-fem tag")
    capture_materials()
    capture_forward()
