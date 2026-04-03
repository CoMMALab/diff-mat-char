#!/usr/bin/env python3
"""Phase 3 — Symbolic Distillation of the trained ICNN.

Distils a NeuralMaterial (JAX/Flax ICNN) into a compact symbolic
Generalized Rivlin-Saunders polynomial using PySR (symbolic regression).

The resulting expression is compatible with NVIDIA Warp CUDA kernels.

Usage
-----
    python distill_model.py --fit-data fit_data.json \
        --n-samples 50000 --pysr-niterations 100

See ``python distill_model.py --help`` for all options.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
#  JAX (import early so we can set backend before materials import)
# ---------------------------------------------------------------------------
import jax
import jax.numpy as jnp

# ---------------------------------------------------------------------------
#  Local imports
# ---------------------------------------------------------------------------
from diff_mat_char.materials import NeuralMaterial


# ======================================================================
#  1. Load trained ICNN from fit-data JSON
# ======================================================================

def load_icnn(fit_path: str, model_key: str = 'nn',
              nn_hidden_fallback: tuple[int, ...] | None = None,
              nn_seed_fallback: int = 42,
              nu_fallback: float = 0.45) -> tuple:
    """Reconstruct a NeuralMaterial and load trained params.

    Reads metadata from the JSON file and weights from the companion
    ``.npz`` (same stem).  Falls back to the legacy all-in-JSON format
    if no ``.npz`` is found.

    Parameters
    ----------
    fit_path : path to the fit_data JSON produced by fit_parameters.py
    model_key : key in the JSON ``models`` dict (default ``'nn'``)
    nn_hidden_fallback : hidden layer sizes if not stored in JSON
    nn_seed_fallback : PRNG seed if not stored in JSON
    nu_fallback : Poisson ratio if not stored in JSON

    Returns
    -------
    material : NeuralMaterial  (architecture + offset initialised)
    params   : jnp.ndarray     (flat trained weights)
    meta     : dict            (raw JSON entry for the model)
    """
    fit_path = Path(fit_path)
    npz_path = fit_path.with_suffix('.npz')

    with open(fit_path) as f:
        raw = json.load(f)

    if model_key not in raw['models']:
        available = list(raw['models'].keys())
        raise KeyError(
            f"Model key '{model_key}' not found in {fit_path}. "
            f"Available: {available}")

    meta = raw['models'][model_key]

    # --- Load params: prefer .npz, fall back to JSON ---
    if npz_path.exists():
        npz = np.load(npz_path, allow_pickle=False)
        params_array = npz[f'{model_key}/params']
        npz.close()
        print(f"Loaded params from {npz_path.name}")
    elif 'params' in meta:
        params_array = np.array(meta['params'])
        print(f"Loaded params from JSON (legacy format)")
    else:
        raise FileNotFoundError(
            f"No .npz companion at {npz_path} and no 'params' in JSON. "
            f"Cannot load weights.")

    # --- Resolve architecture config ---
    hidden_sizes = tuple(meta.get('hidden_sizes', nn_hidden_fallback or [16, 16]))
    seed = meta.get('nn_seed', nn_seed_fallback)
    nu = meta.get('nu', nu_fallback)

    print(f"Loading ICNN from {fit_path}  (model_key='{model_key}')")
    print(f"  hidden_sizes = {hidden_sizes}")
    print(f"  nu           = {nu}")
    print(f"  seed         = {seed}")
    print(f"  n_params     = {len(params_array)}")

    # --- Rebuild the material (this also sets _unravel and _psi_offset) ---
    material = NeuralMaterial(
        hidden_sizes=hidden_sizes, mu_init=0.5, nu=nu,
        seed=seed, n_calib_steps=0)  # skip calibration; we overwrite params

    # Recompute _psi_offset with the *trained* weights
    params = jnp.array(params_array)
    variables = material._unravel(params)
    material._psi_offset = float(
        material.model.apply(variables, jnp.zeros(material.N_INV)))

    # --- Sanity check: psi(I) should be ~0 ---
    F_eye = jnp.eye(3)[None]  # (1, 3, 3)
    psi_ref = float(material.psi_batch(F_eye, params)[0])
    print(f"  psi(I)       = {psi_ref:.2e}  (should be ~0)")
    if abs(psi_ref) > 1e-4:
        print("  WARNING: psi(I) is not near zero. "
              "Check hidden_sizes / seed match the training run.")

    return material, params, meta


# ======================================================================
#  2. The Sampler — "Manifold Walker"
# ======================================================================

def _stretches_to_Xy(lam1, lam2, lam3):
    """Convert principal stretches to feature matrix X and diagonal F.

    Uses **isochoric** invariants (I1_bar, I2_bar) so the deviatoric
    features are decoupled from volumetric changes.

    Returns
    -------
    X : (n, 2) — [I1b - 3, I2b - 3]   (isochoric invariants)
    F : (n, 3, 3) — diagonal deformation gradients
    J : (n,) — determinant of F
    """
    l1sq, l2sq, l3sq = lam1**2, lam2**2, lam3**2
    I1 = l1sq + l2sq + l3sq
    I2 = l1sq * l2sq + l2sq * l3sq + l3sq * l1sq
    J = lam1 * lam2 * lam3
    Jc = np.maximum(J, 1e-30)

    # Isochoric invariants
    I1b = Jc ** (-2.0 / 3.0) * I1
    I2b = Jc ** (-4.0 / 3.0) * I2

    X = np.column_stack([I1b - 3.0, I2b - 3.0])

    n = len(lam1)
    F = np.zeros((n, 3, 3), dtype=np.float64)
    F[:, 0, 0] = lam1
    F[:, 1, 1] = lam2
    F[:, 2, 2] = lam3
    return X, F, J


def generate_distillation_data(
    material: NeuralMaterial,
    params: jnp.ndarray,
    n_samples: int = 50_000,
    seed: int = 0,
    compressibility_noise: float = 0.02,
    lam_max: float = 4.0,
    D1: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate (X, y) distillation data by sampling principal stretches.

    Uses the **deviatoric / volumetric split** matching the ICNN's
    internal structure:

    - Features  X = [I1b - 3, I2b - 3]   (isochoric invariants only)
    - Targets   y = psi_ICNN(F) - D1*(J-1)^2    (deviatoric residual)

    The volumetric term D1*(J-1)^2 is subtracted so PySR only needs to
    learn the deviatoric (shape-change) part. D1 is later added back
    analytically in the DistilledMaterial class.

    The dataset is a mixture of four sampling strategies:

    1. **Random biaxial** (45%) — lambda_1, lambda_2 ~ LogUniform(1, lam_max),
       lambda_3 = 1/(lambda_1 lambda_2) + small noise.
    2. **Uniaxial tension/compression** (20%) — lambda_1 varies,
       lambda_2 = lambda_3 = 1/sqrt(lambda_1) + noise.
    3. **Equibiaxial tension** (15%) — lambda_1 = lambda_2 varies,
       lambda_3 = 1/lambda_1^2 + noise.
    4. **Pure shear** (20%) — lambda_1 varies, lambda_2 = 1/lambda_1,
       lambda_3 = 1 + noise.

    (No separate volumetric mode needed — the volumetric term is handled
    analytically.)

    Parameters
    ----------
    material : NeuralMaterial
    params : jnp.ndarray
    n_samples : int
    seed : int
    compressibility_noise : float
    lam_max : float
    D1 : float or None
        Volumetric penalty coefficient.  If None, computed from nu via
        the MR-equivalent formula D1 = 2*mu*(1+nu) / (3*(1-2*nu))
        with mu estimated from the ICNN's initial slope.

    Returns
    -------
    X : (n_samples, 2)  — isochoric features
    y : (n_samples,)    — deviatoric energy (volumetric subtracted)
    D1 : float          — volumetric coefficient used
    """
    rng = np.random.default_rng(seed)

    # Allocate budget per mode (no volumetric mode needed — handled analytically)
    n_biax  = int(n_samples * 0.45)
    n_uniax = int(n_samples * 0.20)
    n_equi  = int(n_samples * 0.15)
    n_shear = n_samples - n_biax - n_uniax - n_equi

    log_lo, log_hi = np.log(1.0), np.log(lam_max)

    # Helper: add compressibility noise to lambda_3
    def _noise(lam3_exact, n, scale=compressibility_noise):
        return np.clip(
            lam3_exact * (1.0 + scale * rng.standard_normal(n)),
            0.01, None)

    # ---- Mode 1: Random biaxial ----
    lam1_b = np.exp(rng.uniform(log_lo, log_hi, n_biax))
    lam2_b = np.exp(rng.uniform(log_lo, log_hi, n_biax))
    lam3_b = _noise(1.0 / (lam1_b * lam2_b), n_biax)

    # ---- Mode 2: Uniaxial tension / compression ----
    lam1_u = np.exp(rng.uniform(log_lo, log_hi, n_uniax))
    lam23_u = 1.0 / np.sqrt(lam1_u)
    lam2_u = _noise(lam23_u, n_uniax)
    lam3_u = _noise(lam23_u, n_uniax)

    # ---- Mode 3: Equibiaxial tension ----
    lam12_e = np.exp(rng.uniform(log_lo, log_hi, n_equi))
    lam1_e = lam12_e
    lam2_e = _noise(lam12_e, n_equi)
    lam3_e = _noise(1.0 / (lam12_e**2), n_equi)

    # ---- Mode 4: Pure shear ----
    lam1_s = np.exp(rng.uniform(log_lo, log_hi, n_shear))
    lam2_s = _noise(1.0 / lam1_s, n_shear)
    lam3_s = _noise(np.ones(n_shear), n_shear)

    # ---- Concatenate all modes ----
    lam1 = np.concatenate([lam1_b, lam1_u, lam1_e, lam1_s])
    lam2 = np.concatenate([lam2_b, lam2_u, lam2_e, lam2_s])
    lam3 = np.concatenate([lam3_b, lam3_u, lam3_e, lam3_s])

    # Shuffle so train/test splits are stratified
    idx = rng.permutation(len(lam1))
    lam1, lam2, lam3 = lam1[idx], lam2[idx], lam3[idx]

    X, F, J = _stretches_to_Xy(lam1, lam2, lam3)

    # --- Compute D1 (volumetric penalty coefficient) ---
    if D1 is None:
        # Extract D1 directly from the ICNN's gradient w.r.t. the
        # volumetric input feature (J-1)^2 at the reference config.
        # This is exact for the ICNN (no approximation).
        variables = material._unravel(params)
        def _psi_of_y(y):
            return material.model.apply(variables, y) - material._psi_offset
        grad_ref = jax.grad(_psi_of_y)(jnp.zeros(material.N_INV))
        D1 = float(grad_ref[2])  # dψ/d((J-1)^2) = effective D1
        print(f"  D1 = {D1:.6f}  (from ICNN dψ/d((J-1)²) at reference)")

    # --- Query the ICNN ---
    n_total = len(lam1)
    print(f"Querying ICNN on {n_total} samples "
          f"(biax={n_biax}, uniax={n_uniax}, equi={n_equi}, "
          f"shear={n_shear}) ... ", end='', flush=True)
    t0 = time.time()
    psi_full = np.asarray(material.psi_batch(jnp.array(F), params))
    dt = time.time() - t0
    print(f"{dt:.1f}s")

    # Subtract volumetric contribution to get deviatoric target
    psi_vol = D1 * (J - 1.0) ** 2
    y = psi_full - psi_vol

    # Basic stats
    print(f"  I1b-3 range:  [{X[:,0].min():.3f}, {X[:,0].max():.3f}]")
    print(f"  I2b-3 range:  [{X[:,1].min():.3f}, {X[:,1].max():.3f}]")
    print(f"  psi_full:     [{psi_full.min():.4f}, {psi_full.max():.4f}]")
    print(f"  psi_vol:      [{psi_vol.min():.6f}, {psi_vol.max():.6f}]")
    print(f"  psi_dev (y):  [{y.min():.4f}, {y.max():.4f}]")
    print(f"  D1 = {D1:.6f}")

    # Also return stretches for stress matching
    stretches = np.column_stack([lam1, lam2, lam3])
    return X, y, D1, F, stretches


# ======================================================================
#  2b. ICNN gradient computation
# ======================================================================

def compute_icnn_gradients(material, params, X):
    """Compute dψ_dev/dI1b and dψ_dev/dI2b from the ICNN.

    Uses JAX AD on the ICNN's internal ``model.apply(variables, y)``
    function, where y = (I1b-3, I2b-3, (J-1)^2).

    For the deviatoric part we set y[2] = (J-1)^2 = 0 (incompressible).

    Parameters
    ----------
    material : NeuralMaterial
    params   : flat JAX array (n_params,)
    X        : (n, 2) array of [I1b-3, I2b-3] features

    Returns
    -------
    g1 : (n,) dψ_dev/d(I1b-3)  (= dψ_dev/dI1b)
    g2 : (n,) dψ_dev/d(I2b-3)  (= dψ_dev/dI2b)
    """
    variables = material._unravel(params)
    psi_offset = material._psi_offset

    def psi_of_y(y_2d):
        """ψ_dev from 2-dim isochoric features (no volumetric)."""
        y_3d = jnp.array([y_2d[0], y_2d[1], 0.0])
        return material.model.apply(variables, y_3d) - psi_offset

    grad_fn = jax.grad(psi_of_y)
    grad_batch = jax.vmap(grad_fn)

    X_jax = jnp.asarray(X)
    grads = np.asarray(grad_batch(X_jax))  # (n, 2)

    g1 = grads[:, 0]
    g2 = grads[:, 1]

    print(f"  ICNN gradients computed on {len(X)} samples:")
    print(f"    dψ/dI1b range: [{g1.min():.6f}, {g1.max():.6f}]")
    print(f"    dψ/dI2b range: [{g2.min():.6f}, {g2.max():.6f}]")

    return g1, g2


# ======================================================================
#  2c. Constrained convex polynomial fitting
# ======================================================================

def fit_convex_polynomial(X, y, g1=None, g2=None,
                          max_degree=4, lambda_grad=1.0):
    """Fit a provably-convex polynomial via gradient-augmented NNLS.

    Uses a basis of individually convex functions with non-negative
    coefficients, so the result is automatically convex and monotonically
    non-decreasing on the positive orthant (I1b >= 0, I2b >= 0).

    No post-hoc convexifier is needed.

    Basis functions (all convex on I1b >= 0, I2b >= 0):
      - Degree 1: I1b, I2b
      - Degree 2: I1b², I2b², (I1b+I2b)²
      - Degree 3: I1b³, I2b³, (I1b+I2b)³     [optional]
      - Degree 4: I1b⁴, I2b⁴, (I1b+I2b)⁴     [optional]
      - Constant:  1  (free sign)

    The gradient loss ensures that the polynomial's derivatives match the
    ICNN's derivatives, which is critical for force accuracy.

    Parameters
    ----------
    X  : (n, 2) training features [I1b-3, I2b-3]
    y  : (n,)   training targets (psi_dev)
    g1 : (n,)   ICNN gradient dψ/dI1b (optional)
    g2 : (n,)   ICNN gradient dψ/dI2b (optional)
    max_degree : int (2, 3, or 4)
    lambda_grad : float, weight for gradient loss

    Returns
    -------
    expr_str : str (sympy-compatible expression)
    coeffs : dict mapping basis name -> coefficient
    stats : dict with R², gradient RMSE, etc.
    """
    from scipy.optimize import lsq_linear
    import sympy as sp

    n = len(y)
    I1b_vals, I2b_vals = X[:, 0], X[:, 1]
    S = I1b_vals + I2b_vals

    # --- Build energy basis Φ ---
    # Index 0 = constant (free sign), rest = non-negative coefficients
    basis_energy = [np.ones(n)]    # constant
    basis_names  = ['1']

    basis_energy.append(I1b_vals);   basis_names.append('I1b')
    basis_energy.append(I2b_vals);   basis_names.append('I2b')
    basis_energy.append(I1b_vals**2); basis_names.append('I1b**2')
    basis_energy.append(I2b_vals**2); basis_names.append('I2b**2')
    basis_energy.append(S**2);        basis_names.append('(I1b+I2b)**2')

    if max_degree >= 3:
        basis_energy.append(I1b_vals**3); basis_names.append('I1b**3')
        basis_energy.append(I2b_vals**3); basis_names.append('I2b**3')
        basis_energy.append(S**3);        basis_names.append('(I1b+I2b)**3')

    if max_degree >= 4:
        basis_energy.append(I1b_vals**4); basis_names.append('I1b**4')
        basis_energy.append(I2b_vals**4); basis_names.append('I2b**4')
        basis_energy.append(S**4);        basis_names.append('(I1b+I2b)**4')

    Phi_energy = np.column_stack(basis_energy)
    m = Phi_energy.shape[1]

    # --- Build gradient bases Φ₁ (∂/∂I1b) and Φ₂ (∂/∂I2b) ---
    def _deriv(name, wrt):
        """Analytical derivative of basis function w.r.t. wrt ('I1b' or 'I2b')."""
        if name == '1':
            return np.zeros(n)
        elif name == 'I1b':
            return np.ones(n) if wrt == 'I1b' else np.zeros(n)
        elif name == 'I2b':
            return np.zeros(n) if wrt == 'I1b' else np.ones(n)
        elif name == 'I1b**2':
            return 2*I1b_vals if wrt == 'I1b' else np.zeros(n)
        elif name == 'I2b**2':
            return np.zeros(n) if wrt == 'I1b' else 2*I2b_vals
        elif name == '(I1b+I2b)**2':
            return 2*S  # same for both
        elif name == 'I1b**3':
            return 3*I1b_vals**2 if wrt == 'I1b' else np.zeros(n)
        elif name == 'I2b**3':
            return np.zeros(n) if wrt == 'I1b' else 3*I2b_vals**2
        elif name == '(I1b+I2b)**3':
            return 3*S**2  # same for both
        elif name == 'I1b**4':
            return 4*I1b_vals**3 if wrt == 'I1b' else np.zeros(n)
        elif name == 'I2b**4':
            return np.zeros(n) if wrt == 'I1b' else 4*I2b_vals**3
        elif name == '(I1b+I2b)**4':
            return 4*S**3  # same for both
        return np.zeros(n)

    Phi_g1 = np.column_stack([_deriv(nm, 'I1b') for nm in basis_names])
    Phi_g2 = np.column_stack([_deriv(nm, 'I2b') for nm in basis_names])

    # --- Assemble augmented system ---
    if g1 is not None and g2 is not None and lambda_grad > 0:
        w = np.sqrt(lambda_grad)
        Phi_aug = np.vstack([Phi_energy, w * Phi_g1, w * Phi_g2])
        y_aug   = np.concatenate([y, w * g1, w * g2])
        print(f"  Augmented system: {Phi_aug.shape[0]} rows "
              f"({n} energy + {2*n} gradient), {m} params")
    else:
        Phi_aug = Phi_energy
        y_aug   = y
        print(f"  Energy-only system: {n} rows, {m} params")

    # --- Bounds: constant is free, rest >= 0 ---
    lower = np.zeros(m)
    lower[0] = -np.inf
    upper = np.full(m, np.inf)

    # --- Solve ---
    result = lsq_linear(Phi_aug, y_aug, bounds=(lower, upper),
                         method='bvls', max_iter=10_000)
    c = result.x

    # --- Stats ---
    y_pred = Phi_energy @ c
    ss_res = np.sum((y_pred - y)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1.0 - ss_res / ss_tot
    rmse_psi = np.sqrt(ss_res / n)

    stats = {'r2': r2, 'rmse_psi': rmse_psi}

    if g1 is not None:
        g1_pred = Phi_g1 @ c
        g2_pred = Phi_g2 @ c
        stats['rmse_g1'] = float(np.sqrt(np.mean((g1_pred - g1)**2)))
        stats['rmse_g2'] = float(np.sqrt(np.mean((g2_pred - g2)**2)))

    # --- Build SymPy expression ---
    I1b_s, I2b_s = sp.symbols('I1b I2b')
    sym_map = {
        '1':              sp.Integer(1),
        'I1b':            I1b_s,
        'I2b':            I2b_s,
        'I1b**2':         I1b_s**2,
        'I2b**2':         I2b_s**2,
        '(I1b+I2b)**2':   (I1b_s + I2b_s)**2,
        'I1b**3':         I1b_s**3,
        'I2b**3':         I2b_s**3,
        '(I1b+I2b)**3':   (I1b_s + I2b_s)**3,
        'I1b**4':         I1b_s**4,
        'I2b**4':         I2b_s**4,
        '(I1b+I2b)**4':   (I1b_s + I2b_s)**4,
    }

    expr = sum(sp.Float(c[i]) * sym_map[basis_names[i]]
               for i in range(m) if abs(c[i]) > 1e-12)
    expr = sp.expand(expr)
    expr_str = str(expr)

    coeffs_dict = {nm: float(c[i]) for i, nm in enumerate(basis_names)
                   if abs(c[i]) > 1e-12}

    # Print summary
    print(f"\nConvex polynomial fit (degree {max_degree}):")
    print(f"  R²(energy) = {r2:.8f}")
    print(f"  RMSE(ψ_dev) = {rmse_psi:.6f}")
    if 'rmse_g1' in stats:
        print(f"  RMSE(dψ/dI1b) = {stats['rmse_g1']:.6f}")
        print(f"  RMSE(dψ/dI2b) = {stats['rmse_g2']:.6f}")
    print(f"  Non-zero coefficients: {len(coeffs_dict)}")
    for nm, cv in sorted(coeffs_dict.items(), key=lambda x: -abs(x[1])):
        print(f"    {nm:20s}  {cv:+.8f}")

    return expr_str, coeffs_dict, stats


def _invariant_jacobians(lam1, lam2, lam3):
    """Compute dI1bar/dlam_i, dI2bar/dlam_i for diagonal F.

    Parameters
    ----------
    lam1, lam2, lam3 : (n,) arrays of principal stretches

    Returns
    -------
    dI1b_dlam : (n, 3)  dI1bar/d(lambda_i)
    dI2b_dlam : (n, 3)  dI2bar/d(lambda_i)
    """
    J = lam1 * lam2 * lam3
    lams = np.column_stack([lam1, lam2, lam3])  # (n, 3)

    I1 = lam1**2 + lam2**2 + lam3**2
    I2 = (lam1*lam2)**2 + (lam2*lam3)**2 + (lam3*lam1)**2

    Jm23 = J**(-2.0/3.0)
    Jm43 = J**(-4.0/3.0)

    dI1b = np.zeros_like(lams)
    dI2b = np.zeros_like(lams)

    for i in range(3):
        li = lams[:, i]
        # dI1bar/dlam_i = J^(-2/3) * [2*lam_i - (2/3)*I1/lam_i]
        dI1b[:, i] = Jm23 * (2*li - (2.0/3.0) * I1 / li)
        # dI2bar/dlam_i = J^(-4/3) * [2*lam_i*(I1 - lam_i^2) - (4/3)*I2/lam_i]
        dI2b[:, i] = Jm43 * (2*li*(I1 - li**2) - (4.0/3.0) * I2 / li)

    return dI1b, dI2b


def fit_stress_polynomial(X, y, g1, g2, stretches,
                          max_degree=4, lambda_stress=1.0,
                          lambda_energy=0.01, convex_margin=0.01):
    """Fit polynomial by matching ICNN **stress** (not just energy).

    Uses the chain rule PK1_dev = (dψ/dI1b)(dI1bar/dF) + (dψ/dI2b)(dI2bar/dF)
    to weight gradient errors by the invariant Jacobian. This ensures that
    the polynomial matches the ICNN's stress-strain response, not just
    the energy landscape.

    Parameters
    ----------
    X  : (n, 2) features [I1b-3, I2b-3]
    y  : (n,) energy targets
    g1, g2 : (n,) ICNN gradients dψ/dI1b, dψ/dI2b
    stretches : (n, 3) principal stretches [λ1, λ2, λ3]
    max_degree : int
    lambda_stress : float  weight for stress matching loss
    lambda_energy : float  weight for energy matching loss
    convex_margin : float  minimum Hessian eigenvalue

    Returns
    -------
    expr_str, coeffs_dict, stats
    """
    from scipy.optimize import minimize
    import sympy as sp

    n = len(y)
    I1b_v, I2b_v = X[:, 0], X[:, 1]
    lam1, lam2, lam3 = stretches[:, 0], stretches[:, 1], stretches[:, 2]

    # --- Invariant Jacobians ---
    dI1b_dlam, dI2b_dlam = _invariant_jacobians(lam1, lam2, lam3)

    # --- Build full monomial basis ---
    monomials = []
    for total_deg in range(max_degree + 1):
        for a in range(total_deg + 1):
            b = total_deg - a
            monomials.append((a, b))
    m = len(monomials)
    names = [f'I1b^{a}*I2b^{b}' if a > 0 and b > 0
             else f'I1b^{a}' if a > 0 and b == 0
             else f'I2b^{b}' if a == 0 and b > 0
             else '1'
             for a, b in monomials]

    # Energy basis
    def eval_basis(x1, x2):
        return np.column_stack([x1**a * x2**b for a, b in monomials])

    def eval_grad(x1, x2, wrt):
        cols = []
        for a, b in monomials:
            if wrt == 0:
                cols.append(a * x1**(max(a-1, 0)) * x2**b
                            if a > 0 else np.zeros(len(x1)))
            else:
                cols.append(x1**a * b * x2**(max(b-1, 0))
                            if b > 0 else np.zeros(len(x1)))
        return np.column_stack(cols)

    Phi_energy = eval_basis(I1b_v, I2b_v)   # (n, m)
    Phi_g1 = eval_grad(I1b_v, I2b_v, 0)     # (n, m)
    Phi_g2 = eval_grad(I1b_v, I2b_v, 1)     # (n, m)

    # --- Build stress design matrix ---
    # PK1_dev(lambda_i) = (dψ/dI1b)(dI1bar/dlam_i) + (dψ/dI2b)(dI2bar/dlam_i)
    # Polynomial: PK1_poly_i = Φ_g1 @ c * dI1b_dlam_i + Φ_g2 @ c * dI2b_dlam_i
    # Target:     PK1_icnn_i = g1 * dI1b_dlam_i + g2 * dI2b_dlam_i

    A_stress_rows = []
    b_stress_rows = []
    for i in range(3):
        # Weighted gradient design matrices
        w1 = dI1b_dlam[:, i:i+1]  # (n, 1)
        w2 = dI2b_dlam[:, i:i+1]  # (n, 1)
        A_i = Phi_g1 * w1 + Phi_g2 * w2  # (n, m)
        b_i = g1 * dI1b_dlam[:, i] + g2 * dI2b_dlam[:, i]  # (n,)
        A_stress_rows.append(A_i)
        b_stress_rows.append(b_i)

    A_stress = np.vstack(A_stress_rows)   # (3n, m)
    b_stress = np.concatenate(b_stress_rows)  # (3n,)

    # --- Augmented system: energy + stress ---
    we = np.sqrt(lambda_energy)
    ws = np.sqrt(lambda_stress)
    Phi_aug = np.vstack([we * Phi_energy, ws * A_stress])
    y_aug = np.concatenate([we * y, ws * b_stress])

    print(f"  Stress-matched polynomial (degree {max_degree}):")
    print(f"    {m} monomials, λ_energy={lambda_energy}, "
          f"λ_stress={lambda_stress}")
    print(f"    Augmented: {Phi_aug.shape[0]} rows "
          f"({n} energy + {3*n} stress)")

    # --- Warm-start: unconstrained OLS ---
    c0, _, _, _ = np.linalg.lstsq(Phi_aug, y_aug, rcond=None)
    y_pred0 = Phi_energy @ c0
    r2_init = 1.0 - np.sum((y_pred0 - y)**2) / np.sum((y - y.mean())**2)
    print(f"    Unconstrained R²(energy) = {r2_init:.8f}")

    # --- Convexity grid ---
    ngrid = 30
    grid_1 = np.linspace(I1b_v.min(), I1b_v.max(), ngrid)
    grid_2 = np.linspace(I2b_v.min(), I2b_v.max(), ngrid)
    gx, gy = np.meshgrid(grid_1, grid_2)
    gx_flat, gy_flat = gx.ravel(), gy.ravel()
    n_grid = len(gx_flat)

    def hessian_coeffs_at(x1, x2):
        H11 = np.zeros(m); H12 = np.zeros(m); H22 = np.zeros(m)
        for k, (a, b) in enumerate(monomials):
            if a >= 2:
                H11[k] = a*(a-1)*x1**(a-2)*x2**b
            if a >= 1 and b >= 1:
                H12[k] = a*b*x1**(a-1)*x2**(b-1)
            if b >= 2:
                H22[k] = x1**a*b*(b-1)*x2**(b-2)
        return H11, H12, H22

    H11_grid = np.zeros((n_grid, m))
    H12_grid = np.zeros((n_grid, m))
    H22_grid = np.zeros((n_grid, m))
    for j in range(n_grid):
        H11_grid[j], H12_grid[j], H22_grid[j] = hessian_coeffs_at(
            gx_flat[j], gy_flat[j])

    # Monotonicity at reference
    g1_ref_c = np.zeros(m)
    g2_ref_c = np.zeros(m)
    for k, (a, b) in enumerate(monomials):
        if a == 1 and b == 0:
            g1_ref_c[k] = 1.0
        if a == 0 and b == 1:
            g2_ref_c[k] = 1.0

    # --- Constraints ---
    constraints = []
    constraints.append({'type': 'ineq', 'fun': lambda c: g1_ref_c @ c,
                        'jac': lambda c: g1_ref_c})
    constraints.append({'type': 'ineq', 'fun': lambda c: g2_ref_c @ c,
                        'jac': lambda c: g2_ref_c})

    for j in range(n_grid):
        h11_c, h12_c, h22_c = H11_grid[j], H12_grid[j], H22_grid[j]
        def _min_eig(c, h11=h11_c, h12=h12_c, h22=h22_c):
            v11, v12, v22 = h11 @ c, h12 @ c, h22 @ c
            tr = v11 + v22
            disc = np.sqrt(max((v11 - v22)**2 + 4*v12**2, 0))
            return 0.5 * (tr - disc) - convex_margin
        constraints.append({'type': 'ineq', 'fun': _min_eig})

    def objective(c):
        r = Phi_aug @ c - y_aug
        return 0.5 * np.sum(r**2) / len(y_aug)

    def gradient_obj(c):
        r = Phi_aug @ c - y_aug
        return Phi_aug.T @ r / len(y_aug)

    print(f"    Running SLSQP ({n_grid + 2} constraints) ...")
    result = minimize(objective, c0, jac=gradient_obj,
                      constraints=constraints, method='SLSQP',
                      options={'maxiter': 2000, 'ftol': 1e-15})
    c = result.x
    print(f"    SLSQP: {result.message} (nit={result.nit})")

    # --- Stats ---
    y_pred = Phi_energy @ c
    ss_res = np.sum((y_pred - y)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1.0 - ss_res / ss_tot
    rmse_psi = np.sqrt(ss_res / n)

    # Stress RMSE
    pk1_pred = A_stress @ c
    pk1_target = b_stress
    rmse_stress = float(np.sqrt(np.mean((pk1_pred - pk1_target)**2)))

    # Gradient RMSE (unweighted)
    g1_pred = Phi_g1 @ c
    g2_pred = Phi_g2 @ c

    stats = {
        'r2': r2, 'rmse_psi': rmse_psi,
        'rmse_stress': rmse_stress,
        'rmse_g1': float(np.sqrt(np.mean((g1_pred - g1)**2))),
        'rmse_g2': float(np.sqrt(np.mean((g2_pred - g2)**2))),
    }

    # --- Build SymPy expression ---
    I1b_s, I2b_s = sp.symbols('I1b I2b')
    expr = sum(sp.Float(c[k]) * I1b_s**a * I2b_s**b
               for k, (a, b) in enumerate(monomials) if abs(c[k]) > 1e-12)
    expr = sp.expand(expr)
    expr_str = str(expr)

    coeffs_dict = {names[k]: float(c[k]) for k in range(m)
                   if abs(c[k]) > 1e-12}

    print(f"\nStress-matched convex polynomial (degree {max_degree}):")
    print(f"  R²(energy) = {r2:.8f}")
    print(f"  RMSE(ψ_dev) = {rmse_psi:.6f}")
    print(f"  RMSE(stress) = {rmse_stress:.6f}")
    print(f"  RMSE(dψ/dI1b) = {stats['rmse_g1']:.6f}")
    print(f"  RMSE(dψ/dI2b) = {stats['rmse_g2']:.6f}")
    print(f"  Non-zero coefficients: {len(coeffs_dict)}")
    for nm, cv in sorted(coeffs_dict.items(), key=lambda x: -abs(x[1])):
        print(f"    {nm:20s}  {cv:+.8f}")

    return expr_str, coeffs_dict, stats


def fit_general_convex_polynomial(X, y, g1=None, g2=None,
                                  max_degree=4, lambda_grad=10.0,
                                  convex_margin=0.0):
    """Fit an unconstrained polynomial, then project to the convex cone.

    Unlike ``fit_convex_polynomial`` (non-negative basis), this uses the
    FULL monomial basis {I1b^a * I2b^b : a+b <= degree}, giving far more
    representational power.  Convexity + monotonicity are enforced as
    pointwise constraints via sequential least-squares programming (SLSQP).

    Parameters
    ----------
    X  : (n, 2)  training features [I1b-3, I2b-3]
    y  : (n,)    training targets (psi_dev)
    g1 : (n,)    ICNN gradient dψ/dI1b (optional)
    g2 : (n,)    ICNN gradient dψ/dI2b (optional)
    max_degree : int  max polynomial degree
    lambda_grad : float  gradient loss weight
    convex_margin : float  target min Hessian eigenvalue

    Returns
    -------
    expr_str, coeffs_dict, stats  (same format as fit_convex_polynomial)
    """
    from scipy.optimize import minimize
    import sympy as sp

    n = len(y)
    I1b_v, I2b_v = X[:, 0], X[:, 1]

    # --- Build full monomial basis ---
    monomials = []   # list of (a, b) exponent pairs
    for total_deg in range(max_degree + 1):
        for a in range(total_deg + 1):
            b = total_deg - a
            monomials.append((a, b))

    m = len(monomials)
    names = [f'I1b^{a}*I2b^{b}' if a > 0 and b > 0
             else f'I1b^{a}' if a > 0 and b == 0
             else f'I2b^{b}' if a == 0 and b > 0
             else '1'
             for a, b in monomials]

    def eval_basis(x1, x2):
        """Evaluate all monomials at points (x1, x2)."""
        return np.column_stack([x1**a * x2**b for a, b in monomials])

    def eval_grad_basis(x1, x2, wrt):
        """Evaluate d(monomial)/d(wrt) at points."""
        cols = []
        for a, b in monomials:
            if wrt == 0:  # d/dI1b
                if a == 0:
                    cols.append(np.zeros(len(x1)))
                else:
                    cols.append(a * x1**(a-1) * x2**b)
            else:         # d/dI2b
                if b == 0:
                    cols.append(np.zeros(len(x1)))
                else:
                    cols.append(x1**a * b * x2**(b-1))
        return np.column_stack(cols)

    Phi = eval_basis(I1b_v, I2b_v)

    # --- Unconstrained OLS warm-start ---
    if g1 is not None and lambda_grad > 0:
        Phi_g1 = eval_grad_basis(I1b_v, I2b_v, 0)
        Phi_g2 = eval_grad_basis(I1b_v, I2b_v, 1)
        w = np.sqrt(lambda_grad)
        Phi_aug = np.vstack([Phi, w * Phi_g1, w * Phi_g2])
        y_aug = np.concatenate([y, w * g1, w * g2])
    else:
        Phi_aug = Phi
        y_aug = y
        Phi_g1 = eval_grad_basis(I1b_v, I2b_v, 0)
        Phi_g2 = eval_grad_basis(I1b_v, I2b_v, 1)

    # Warm-start: unconstrained least-squares
    c0, _, _, _ = np.linalg.lstsq(Phi_aug, y_aug, rcond=None)
    print(f"  Full polynomial basis: {m} monomials (degree {max_degree})")
    y_pred0 = Phi @ c0
    r2_init = 1.0 - np.sum((y_pred0 - y)**2) / np.sum((y - y.mean())**2)
    print(f"  Unconstrained R²(energy) = {r2_init:.8f}")

    # --- Convexity constraint grid ---
    # Evaluate Hessian on a coarse grid (not all 50k points)
    ngrid = 30
    grid_1 = np.linspace(I1b_v.min(), I1b_v.max(), ngrid)
    grid_2 = np.linspace(I2b_v.min(), I2b_v.max(), ngrid)
    gx, gy = np.meshgrid(grid_1, grid_2)
    gx_flat, gy_flat = gx.ravel(), gy.ravel()
    n_grid = len(gx_flat)

    # For each grid point, build Hessian entries as linear functions of c
    def hessian_coeffs_at(x1, x2):
        """Returns (H11_c, H12_c, H22_c) each of shape (m,).

        Hessian entry = dot(H_c, coefficients).
        """
        H11 = np.zeros(m)
        H12 = np.zeros(m)
        H22 = np.zeros(m)
        for k, (a, b) in enumerate(monomials):
            if a >= 2:
                H11[k] = a * (a - 1) * x1**(a-2) * x2**b
            if a >= 1 and b >= 1:
                H12[k] = a * b * x1**(a-1) * x2**(b-1)
            if b >= 2:
                H22[k] = x1**a * b * (b - 1) * x2**(b-2)
        return H11, H12, H22

    H11_grid = np.zeros((n_grid, m))
    H12_grid = np.zeros((n_grid, m))
    H22_grid = np.zeros((n_grid, m))
    for j in range(n_grid):
        H11_grid[j], H12_grid[j], H22_grid[j] = hessian_coeffs_at(
            gx_flat[j], gy_flat[j])

    # --- Gradient at reference (0, 0) as linear function of c ---
    g1_ref_c = np.zeros(m)  # d/dI1b at (0,0) = coefficient of I1b^1*I2b^0
    g2_ref_c = np.zeros(m)  # d/dI2b at (0,0) = coefficient of I1b^0*I2b^1
    for k, (a, b) in enumerate(monomials):
        if a == 1 and b == 0:
            g1_ref_c[k] = 1.0
        if a == 0 and b == 1:
            g2_ref_c[k] = 1.0

    # --- Objective: augmented least-squares ---
    def objective(c):
        r = Phi_aug @ c - y_aug
        return 0.5 * np.sum(r**2) / len(y_aug)

    def gradient(c):
        r = Phi_aug @ c - y_aug
        return Phi_aug.T @ r / len(y_aug)

    # --- Constraints ---
    constraints = []

    # Monotonicity at reference
    constraints.append({
        'type': 'ineq',
        'fun': lambda c: g1_ref_c @ c,
        'jac': lambda c: g1_ref_c,
    })
    constraints.append({
        'type': 'ineq',
        'fun': lambda c: g2_ref_c @ c,
        'jac': lambda c: g2_ref_c,
    })

    # Convexity: min eigenvalue of Hessian >= convex_margin at each grid pt
    # For 2x2 PSD: H11 >= 0, H22 >= 0, H11*H22 - H12^2 >= 0
    # Use the minimum eigenvalue directly:
    # λ_min = 0.5*(H11+H22) - 0.5*sqrt((H11-H22)^2 + 4*H12^2) >= margin
    for j in range(n_grid):
        h11_c = H11_grid[j]
        h12_c = H12_grid[j]
        h22_c = H22_grid[j]

        def _min_eig(c, h11=h11_c, h12=h12_c, h22=h22_c):
            v11 = h11 @ c
            v12 = h12 @ c
            v22 = h22 @ c
            tr = v11 + v22
            disc = np.sqrt(max((v11 - v22)**2 + 4*v12**2, 0))
            return 0.5 * (tr - disc) - convex_margin

        constraints.append({'type': 'ineq', 'fun': _min_eig})

    print(f"  Constraints: 2 monotonicity + {n_grid} convexity = "
          f"{n_grid + 2} total")
    print(f"  Running SLSQP ...")

    result = minimize(objective, c0, jac=gradient,
                      constraints=constraints,
                      method='SLSQP',
                      options={'maxiter': 2000, 'ftol': 1e-15,
                               'disp': False})
    c = result.x
    print(f"  SLSQP: {result.message} (nit={result.nit})")

    # --- Stats ---
    y_pred = Phi @ c
    ss_res = np.sum((y_pred - y)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1.0 - ss_res / ss_tot
    rmse_psi = np.sqrt(ss_res / n)

    stats = {'r2': r2, 'rmse_psi': rmse_psi}
    if g1 is not None:
        g1_pred = Phi_g1 @ c
        g2_pred = Phi_g2 @ c
        stats['rmse_g1'] = float(np.sqrt(np.mean((g1_pred - g1)**2)))
        stats['rmse_g2'] = float(np.sqrt(np.mean((g2_pred - g2)**2)))

    # --- Build SymPy expression ---
    I1b_s, I2b_s = sp.symbols('I1b I2b')
    expr = sum(sp.Float(c[k]) * I1b_s**a * I2b_s**b
               for k, (a, b) in enumerate(monomials) if abs(c[k]) > 1e-12)
    expr = sp.expand(expr)
    expr_str = str(expr)

    coeffs_dict = {names[k]: float(c[k])
                   for k in range(m) if abs(c[k]) > 1e-12}

    print(f"\nGeneral convex polynomial (degree {max_degree}):")
    print(f"  R²(energy) = {r2:.8f}")
    print(f"  RMSE(ψ_dev) = {rmse_psi:.6f}")
    if 'rmse_g1' in stats:
        print(f"  RMSE(dψ/dI1b) = {stats['rmse_g1']:.6f}")
        print(f"  RMSE(dψ/dI2b) = {stats['rmse_g2']:.6f}")
    print(f"  Non-zero coefficients: {len(coeffs_dict)}")
    for nm, cv in sorted(coeffs_dict.items(), key=lambda x: -abs(x[1])):
        print(f"    {nm:20s}  {cv:+.8f}")

    return expr_str, coeffs_dict, stats


# ======================================================================
#  3. PySR Symbolic Regression
# ======================================================================

def fit_symbolic(X_train: np.ndarray, y_train: np.ndarray,
                 maxsize: int = 25,
                 niterations: int = 100,
                 parsimony: float = 0.01,
                 populations: int = 30,
                 ncycles: int = 300,
                 deterministic: bool = True,
                 turbo: bool = False,
                 random_state: int = 0):
    """Run PySR with physics-constrained polynomial operators.

    Returns the fitted PySRRegressor.
    """
    from pysr import PySRRegressor

    kwargs = dict(
        binary_operators=["+", "*", "-"],
        unary_operators=[],
        maxsize=maxsize,
        niterations=niterations,
        populations=populations,
        ncycles_per_iteration=ncycles,
        parsimony=parsimony,
        # Limit nesting depth of * to keep polynomial degree <= ~4
        constraints={"*": (4, 4)},
        nested_constraints={"*": {"*": 2}},
        elementwise_loss="L2DistLoss()",
        turbo=turbo,
    )

    if deterministic:
        kwargs['parallelism'] = 'serial'
        kwargs['random_state'] = random_state
    else:
        kwargs['parallelism'] = 'multithreading'

    sr = PySRRegressor(**kwargs)

    print(f"\nStarting PySR symbolic regression ...")
    print(f"  maxsize={maxsize}, niterations={niterations}, "
          f"parsimony={parsimony}")
    print(f"  populations={populations}, ncycles={ncycles}")
    print(f"  deterministic={deterministic}, turbo={turbo}")
    t0 = time.time()
    sr.fit(X_train, y_train,
           variable_names=["I1b", "I2b"])
    dt = time.time() - t0
    print(f"PySR finished in {dt:.1f}s")

    return sr


# ======================================================================
#  4. Validation & Pareto-front selection
# ======================================================================

def select_best_model(sr, X_test: np.ndarray, y_test: np.ndarray,
                      r2_tolerance: float = 0.01):
    """Evaluate all Pareto-front equations on held-out data.

    Returns (best_idx, summary_table).

    Selection rule: pick the *simplest* model whose test R^2 is within
    ``r2_tolerance`` of the overall best R^2.
    """
    equations = sr.equations_
    if isinstance(equations, list):
        # Multi-output case — not expected here, but handle gracefully
        equations = equations[0]

    n = len(equations)
    complexities = []
    losses = []
    r2_tests = []

    ss_tot = np.sum((y_test - y_test.mean()) ** 2)

    for i in range(n):
        row = equations.iloc[i]
        complexity = int(row['complexity'])
        loss = float(row['loss'])

        # Predict on test set using the i-th equation
        y_pred = sr.predict(X_test, index=i)
        ss_res = np.sum((y_test - y_pred) ** 2)
        r2 = 1.0 - ss_res / ss_tot

        complexities.append(complexity)
        losses.append(loss)
        r2_tests.append(r2)

    complexities = np.array(complexities)
    losses = np.array(losses)
    r2_tests = np.array(r2_tests)

    # --- Selection: simplest model within tolerance of best R^2 ---
    best_r2 = r2_tests.max()
    threshold = best_r2 - r2_tolerance
    eligible = np.where(r2_tests >= threshold)[0]
    # Among eligible, pick the one with lowest complexity
    best_idx = eligible[np.argmin(complexities[eligible])]

    # --- Print summary table ---
    print(f"\n{'='*72}")
    print(f"  Pareto Front — {n} equations")
    print(f"{'='*72}")
    print(f"  {'Idx':>3s}  {'Cmplx':>5s}  {'Train Loss':>12s}  "
          f"{'Test R^2':>10s}  {'Selected':>8s}")
    print(f"  {'-'*3}  {'-'*5}  {'-'*12}  {'-'*10}  {'-'*8}")
    for i in range(n):
        marker = " <===" if i == best_idx else ""
        print(f"  {i:3d}  {complexities[i]:5d}  {losses[i]:12.6f}  "
              f"{r2_tests[i]:10.6f}  {marker}")
    print(f"{'='*72}")
    print(f"  Best R^2 on test set: {best_r2:.6f}")
    print(f"  Selected equation idx={best_idx} "
          f"(complexity={complexities[best_idx]}, "
          f"R^2={r2_tests[best_idx]:.6f})")

    return int(best_idx), {
        'complexities': complexities,
        'losses': losses,
        'r2_tests': r2_tests,
        'best_idx': int(best_idx),
    }


# ======================================================================
#  4b. Convexity enforcement
# ======================================================================

def check_convexity(expr_sympy, X_samples):
    """Check if a symbolic expression is convex over sample points.

    Computes the 2x2 Hessian of expr w.r.t. (I1b, I2b) and finds the
    minimum eigenvalue over all sample points.  A non-negative minimum
    eigenvalue means the expression is convex (PSD Hessian) everywhere
    in the sampled domain.

    Parameters
    ----------
    expr_sympy : sympy expression in I1b, I2b
    X_samples : (n, 2) array of [I1b-3, I2b-3] feature values

    Returns
    -------
    is_convex : bool
    min_eig : float  (minimum Hessian eigenvalue over all samples)
    """
    import sympy as sp

    I1b, I2b = sp.symbols('I1b I2b')

    # Symbolic Hessian (2x2)
    H11 = sp.diff(expr_sympy, I1b, 2)
    H12 = sp.diff(expr_sympy, I1b, I2b)
    H22 = sp.diff(expr_sympy, I2b, 2)

    h11_fn = sp.lambdify((I1b, I2b), H11, 'numpy')
    h12_fn = sp.lambdify((I1b, I2b), H12, 'numpy')
    h22_fn = sp.lambdify((I1b, I2b), H22, 'numpy')

    n = len(X_samples)
    x1, x2 = X_samples[:, 0], X_samples[:, 1]

    def _eval(fn):
        v = np.asarray(fn(x1, x2), dtype=float)
        if v.ndim == 0:
            v = np.full(n, float(v))
        return v

    h11 = _eval(h11_fn)
    h12 = _eval(h12_fn)
    h22 = _eval(h22_fn)

    # Min eigenvalue of 2x2 symmetric matrix:
    #   lambda_min = (tr - sqrt(disc)) / 2
    trace = h11 + h22
    diff_sq = ((h11 - h22) / 2.0) ** 2 + h12 ** 2
    disc = np.sqrt(np.maximum(diff_sq, 0.0))
    min_eig_arr = trace / 2.0 - disc

    min_eig_val = float(np.min(min_eig_arr))
    return min_eig_val >= 0.0, min_eig_val


def convexify_expression(expr_sympy, X_samples, margin=0.001):
    """Add minimal regularisation to make a symbolic expression convex.

    If the Hessian of ``expr_sympy`` has a negative eigenvalue somewhere
    over ``X_samples``, this function adds ``eps * (I1b**2 + I2b**2)``
    where eps is chosen so the regularised Hessian has minimum
    eigenvalue >= ``margin`` everywhere.

    Parameters
    ----------
    expr_sympy : sympy expression in I1b, I2b
    X_samples : (n, 2) sample features
    margin : float
        Target minimum eigenvalue after regularisation.

    Returns
    -------
    expr_convex : sympy expression  (modified, or original if already convex)
    eps : float  (regularisation coefficient, 0 if already convex)
    min_eig_original : float  (pre-regularisation minimum eigenvalue)
    """
    import sympy as sp

    is_convex, min_eig = check_convexity(expr_sympy, X_samples)

    if is_convex and min_eig >= margin:
        return expr_sympy, 0.0, min_eig

    I1b, I2b = sp.symbols('I1b I2b')

    # Adding eps*(I1b^2 + I2b^2) shifts both diagonal Hessian entries
    # by +2*eps, so the minimum eigenvalue increases by at least 2*eps.
    eps = max(0.0, (-min_eig + margin) / 2.0)
    expr_convex = expr_sympy + eps * (I1b**2 + I2b**2)

    # Verify
    is_ok, new_min = check_convexity(expr_convex, X_samples)
    if not is_ok:
        # Increase eps with extra safety margin
        eps *= 2.0
        expr_convex = expr_sympy + eps * (I1b**2 + I2b**2)

    return expr_convex, float(eps), min_eig


def check_monotonicity_at_ref(expr_sympy):
    """Check if energy is non-decreasing at the reference configuration.

    For a physically valid hyperelastic material, the deviatoric energy
    must satisfy dψ/dI1b >= 0 and dψ/dI2b >= 0 at (I1b, I2b) = (0, 0),
    i.e. the reference configuration (F = I) must be a local minimum of
    psi_dev.  Violation of this condition (Baker-Ericksen-like inequality)
    means the material *prefers* to deform rather than stay undeformed,
    which causes the Newton solver to push the solution in the wrong
    direction.

    Returns
    -------
    is_monotonic : bool
    grad_I1b : float  (dψ/dI1b at reference)
    grad_I2b : float  (dψ/dI2b at reference)
    """
    import sympy as sp
    I1b, I2b = sp.symbols('I1b I2b')
    g1 = float(sp.diff(expr_sympy, I1b).subs([(I1b, 0), (I2b, 0)]))
    g2 = float(sp.diff(expr_sympy, I2b).subs([(I1b, 0), (I2b, 0)]))
    return g1 >= -1e-12 and g2 >= -1e-12, g1, g2


def check_all_constraints(expr_sympy, X_samples, margin=0.001):
    """Combined convexity + monotonicity check.

    Returns
    -------
    ok : bool  (True if convex AND monotonic)
    info : dict with keys 'convex', 'min_eig', 'monotonic', 'grad'
    """
    is_cvx, min_eig = check_convexity(expr_sympy, X_samples)
    is_mono, g1, g2 = check_monotonicity_at_ref(expr_sympy)
    return (is_cvx or min_eig >= -margin) and is_mono, {
        'convex': is_cvx, 'min_eig': min_eig,
        'monotonic': is_mono, 'grad': (g1, g2),
    }


# ======================================================================
#  5. Warp Code Generator
# ======================================================================

def generate_warp_code(sr, idx: int, r2: float, D1: float,
                       expr_override=None, eps_convex: float = 0.0) -> str:
    """Convert the selected PySR expression to a Warp-compatible snippet.

    The snippet includes both the deviatoric polynomial (from PySR) and
    the analytical volumetric penalty D1*(J-1)^2.

    Steps:
      1. Get SymPy expression (in I1b, I2b)
      2. Substitute variable names for Warp invariant expressions
      3. Convert integer literals to floats
      4. Append volumetric penalty

    Parameters
    ----------
    expr_override : sympy expression, optional
        If provided, use this instead of fetching from ``sr``.
    eps_convex : float
        Convexification epsilon (for annotation in the snippet).
    """
    import sympy as sp

    # Get the SymPy expression for the selected equation
    if expr_override is not None:
        expr = expr_override
    else:
        expr = sr.sympy(index=idx)

    # Variable substitution: PySR vars -> Warp isochoric invariant expressions
    I1b_sym, I2b_sym = sp.symbols('I1b I2b')
    I1bar, I2bar = sp.symbols('I1bar I2bar')  # Warp-side variable names

    expr_sub = expr.subs({
        I1b_sym: I1bar - 3.0,
        I2b_sym: I2bar - 3.0,
    })

    # Expand and simplify for cleaner output
    expr_sub = sp.expand(expr_sub)

    # Convert all literal numbers (Integer, Rational) to Float so the
    # string representation always has a decimal point.
    expr_sub = expr_sub.xreplace({
        n: sp.Float(n) for n in expr_sub.atoms(sp.Number)
        if not isinstance(n, sp.Float)
    })

    # Convert to Python code string
    code_str = sp.pycode(expr_sub)

    complexity = int(sr.equations_.iloc[idx]['complexity'])

    eps_line = ""
    if eps_convex > 0:
        eps_line = f"# convexified: eps = {eps_convex:.6f}\n"

    snippet = (
        f"# --- Warp Kernel Snippet (auto-generated by distill_model.py) ---\n"
        f"# R^2 = {r2:.6f},  complexity = {complexity}\n"
        f"# psi = psi_dev(I1bar, I2bar) + D1 * (J - 1)^2\n"
        f"# where I1bar = J^(-2/3) * tr(C),  I2bar = J^(-4/3) * I2\n"
        f"# D1 = {D1:.6f}\n"
        f"{eps_line}"
        f"psi_dev = {code_str}\n"
        f"psi = psi_dev + {D1:.6f} * (J - 1.0) ** 2\n"
    )
    return snippet


# ======================================================================
#  Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Phase 3: Symbolic distillation of trained ICNN '
                    'into a Rivlin-Saunders polynomial (PySR)')

    # --- Method ---
    parser.add_argument('--method', type=str, default='pysr',
                        choices=['pysr', 'convex-poly', 'general-poly',
                                 'stress-poly'],
                        help='Fitting method: "pysr" (symbolic regression), '
                             '"convex-poly" (non-neg basis NNLS), '
                             '"general-poly" (full polynomial + SLSQP), '
                             'or "stress-poly" (stress-weighted gradient '
                             'matching via invariant Jacobians)')
    parser.add_argument('--lambda-stress', type=float, default=1.0,
                        help='Stress loss weight for stress-poly '
                             '(default: 1.0)')
    parser.add_argument('--lambda-energy', type=float, default=0.01,
                        help='Energy loss weight for stress-poly '
                             '(default: 0.01)')
    parser.add_argument('--poly-degree', type=int, default=4,
                        choices=[2, 3, 4],
                        help='Max polynomial degree for convex-poly '
                             '(default: 4)')
    parser.add_argument('--lambda-grad', type=float, default=1.0,
                        help='Gradient loss weight for convex-poly '
                             '(default: 1.0)')

    # --- Data source ---
    parser.add_argument('--fit-data', type=str, required=True,
                        help='Path to fit_data JSON from fit_parameters.py')
    parser.add_argument('--model-key', type=str, default='nn',
                        help='Key in JSON models dict (default: nn)')

    # --- NeuralMaterial fallback config (if not in JSON) ---
    parser.add_argument('--nn-hidden', type=int, nargs='+', default=None,
                        help='Hidden layer sizes (fallback if not in JSON)')
    parser.add_argument('--nn-seed', type=int, default=42,
                        help='ICNN seed (fallback if not in JSON)')
    parser.add_argument('--nu', type=float, default=0.45,
                        help='Poisson ratio (fallback if not in JSON)')
    parser.add_argument('--D1', type=float, default=None,
                        help='Volumetric penalty coefficient. '
                             'If not set, estimated from ICNN + nu.')

    # --- Sampling ---
    parser.add_argument('--n-samples', type=int, default=50_000,
                        help='Number of distillation samples (default: 50000)')
    parser.add_argument('--lam-max', type=float, default=4.0,
                        help='Max principal stretch (default: 4.0)')
    parser.add_argument('--compressibility-noise', type=float, default=0.02,
                        help='Std of compressibility noise on lambda_3 '
                             '(default: 0.02)')
    parser.add_argument('--sample-seed', type=int, default=0,
                        help='RNG seed for sampling (default: 0)')

    # --- PySR config ---
    parser.add_argument('--pysr-maxsize', type=int, default=25,
                        help='Max expression size (default: 25)')
    parser.add_argument('--pysr-niterations', type=int, default=100,
                        help='PySR iterations (default: 100)')
    parser.add_argument('--pysr-parsimony', type=float, default=0.01,
                        help='Complexity penalty (default: 0.01)')
    parser.add_argument('--pysr-populations', type=int, default=30,
                        help='Number of populations (default: 30)')
    parser.add_argument('--pysr-ncycles', type=int, default=300,
                        help='Cycles per iteration (default: 300)')
    parser.add_argument('--pysr-turbo', action='store_true',
                        help='Enable turbo mode (faster, less reproducible)')
    parser.add_argument('--multithreaded', action='store_true',
                        help='Use Julia multithreading instead of serial '
                             '(faster on multi-core, non-deterministic)')

    # --- Validation ---
    parser.add_argument('--test-frac', type=float, default=0.2,
                        help='Held-out test fraction (default: 0.2)')
    parser.add_argument('--r2-tolerance', type=float, default=0.01,
                        help='R^2 tolerance for model selection '
                             '(default: 0.01)')

    # --- Convexity ---
    parser.add_argument('--no-convexify', action='store_true',
                        help='Skip automatic convexification of the '
                             'selected expression')
    parser.add_argument('--convex-margin', type=float, default=0.001,
                        help='Target minimum Hessian eigenvalue after '
                             'convexification (default: 0.001)')

    # --- Output ---
    parser.add_argument('--output', type=str, default=None,
                        help='Write Warp snippet to this file')

    args = parser.parse_args()

    # ==================================================================
    #  Step 1: Load the trained ICNN
    # ==================================================================
    material, params, meta = load_icnn(
        args.fit_data,
        model_key=args.model_key,
        nn_hidden_fallback=tuple(args.nn_hidden) if args.nn_hidden else None,
        nn_seed_fallback=args.nn_seed,
        nu_fallback=args.nu,
    )

    # ==================================================================
    #  Step 2: Generate distillation data
    # ==================================================================
    print(f"\nGenerating distillation data ({args.n_samples} samples) ...")
    X, y, D1, F_data, stretches_data = generate_distillation_data(
        material, params,
        n_samples=args.n_samples,
        seed=args.sample_seed,
        compressibility_noise=args.compressibility_noise,
        lam_max=args.lam_max,
        D1=args.D1,
    )

    # --- Train / test split ---
    n_test = max(1, int(len(y) * args.test_frac))
    n_train = len(y) - n_test
    # Shuffle then split (deterministic via sample_seed in generator)
    rng = np.random.default_rng(args.sample_seed + 1)
    idx = rng.permutation(len(y))
    X_train, X_test = X[idx[:n_train]], X[idx[n_train:]]
    y_train, y_test = y[idx[:n_train]], y[idx[n_train:]]
    print(f"  Train: {n_train},  Test: {n_test}")

    # ==================================================================
    #  Step 3: Fit model (PySR or convex-poly)
    # ==================================================================
    if args.method in ('convex-poly', 'general-poly', 'stress-poly'):
        # --- Gradient/stress-augmented constrained polynomial ---
        print(f"\nComputing ICNN gradients ...")
        g1_train, g2_train = compute_icnn_gradients(
            material, params, X_train)

        if args.method == 'convex-poly':
            print(f"\nFitting convex polynomial (degree={args.poly_degree}, "
                  f"λ_grad={args.lambda_grad}) ...")
            expr_str, coeffs, poly_stats = fit_convex_polynomial(
                X_train, y_train, g1=g1_train, g2=g2_train,
                max_degree=args.poly_degree,
                lambda_grad=args.lambda_grad)
        elif args.method == 'general-poly':
            print(f"\nFitting general convex polynomial "
                  f"(degree={args.poly_degree}, "
                  f"λ_grad={args.lambda_grad}) ...")
            expr_str, coeffs, poly_stats = fit_general_convex_polynomial(
                X_train, y_train, g1=g1_train, g2=g2_train,
                max_degree=args.poly_degree,
                lambda_grad=args.lambda_grad,
                convex_margin=args.convex_margin)
        else:  # stress-poly
            # Need stretches for the training subset
            stretches_train = stretches_data[idx[:n_train]]
            print(f"\nFitting stress-matched polynomial "
                  f"(degree={args.poly_degree}) ...")
            expr_str, coeffs, poly_stats = fit_stress_polynomial(
                X_train, y_train,
                g1=g1_train, g2=g2_train,
                stretches=stretches_train,
                max_degree=args.poly_degree,
                lambda_stress=args.lambda_stress,
                lambda_energy=args.lambda_energy,
                convex_margin=args.convex_margin)

        # --- Test-set evaluation ---
        import sympy as sp
        I1b_s, I2b_s = sp.symbols('I1b I2b')
        best_expr = sp.sympify(expr_str)
        fn = sp.lambdify((I1b_s, I2b_s), best_expr, 'numpy')
        y_pred_test = fn(X_test[:, 0], X_test[:, 1])
        ss_res = np.sum((y_pred_test - y_test) ** 2)
        ss_tot = np.sum((y_test - y_test.mean()) ** 2)
        best_r2 = float(1.0 - ss_res / ss_tot)
        print(f"\n  Test R² = {best_r2:.8f}")

        # Verify convexity & monotonicity
        is_cvx, min_eig = check_convexity(best_expr, X)
        is_mono, gref1, gref2 = check_monotonicity_at_ref(best_expr)
        print(f"  Convex: {is_cvx} (min_eig={min_eig:.6e})")
        print(f"  Monotonic at ref: {is_mono} "
              f"(dψ/dI1b={gref1:.6f}, dψ/dI2b={gref2:.6f})")

        original_expr_str = expr_str
        eps_convex = 0.0  # convexity enforced during fitting

    elif args.method == 'pysr':
        # --- PySR symbolic regression ---
        sr = fit_symbolic(
            X_train, y_train,
            maxsize=args.pysr_maxsize,
            niterations=args.pysr_niterations,
            parsimony=args.pysr_parsimony,
            populations=args.pysr_populations,
            ncycles=args.pysr_ncycles,
            turbo=args.pysr_turbo,
            deterministic=not args.multithreaded,
        )

        # ==============================================================
        #  Step 4: Validate on held-out test set & select best model
        # ==============================================================
        best_idx, summary = select_best_model(
            sr, X_test, y_test, r2_tolerance=args.r2_tolerance)

        # ==============================================================
        #  Step 4b: Convexity + monotonicity check & constrained selection
        # ==============================================================
        equations = sr.equations_
        if isinstance(equations, list):
            equations = equations[0]
        n_eq = len(equations)
        r2_tests = summary['r2_tests']

        # --- Full constraint analysis of all Pareto-front equations ---
        print(f"\nPhysics constraints (all Pareto-front equations):")
        print(f"  {'Idx':>3s}  {'c':>3s}  {'R²':>8s}  {'Convex':>6s}  "
              f"{'min_eig':>10s}  {'Mono':>4s}  {'dψ/dI1':>8s}  {'dψ/dI2':>8s}")
        print(f"  {'---':>3s}  {'---':>3s}  {'--------':>8s}  {'------':>6s}  "
              f"{'----------':>10s}  {'----':>4s}  {'--------':>8s}  {'--------':>8s}")

        constraint_info = []
        for i in range(n_eq):
            expr_i = sr.sympy(index=i)
            is_cvx, min_eig = check_convexity(expr_i, X)
            is_mono, g1_ci, g2_ci = check_monotonicity_at_ref(expr_i)
            c_i = int(equations.iloc[i]['complexity'])

            can_convexify = True

            constraint_info.append({
                'convex': is_cvx, 'min_eig': min_eig,
                'monotonic': is_mono, 'grad': (g1_ci, g2_ci),
                'viable': (is_cvx or can_convexify) and is_mono,
            })

            cvx_tag = "Y" if is_cvx else "N"
            mono_tag = "Y" if is_mono else "N"
            marker = " *" if i == best_idx else ""
            print(f"  [{i:>1d}]  {c_i:>3d}  {r2_tests[i]:>8.5f}  {cvx_tag:>6s}  "
                  f"{min_eig:>10.4e}  {mono_tag:>4s}  {g1_ci:>8.4f}  "
                  f"{g2_ci:>8.4f}{marker}")

        # --- Re-select best model with physics constraints ---
        r2_threshold = r2_tests.max() - args.r2_tolerance
        viable_mask = np.array([c['viable'] for c in constraint_info])
        eligible_mask = r2_tests >= r2_threshold

        both = eligible_mask & viable_mask
        if both.any():
            candidates = np.where(both)[0]
        elif viable_mask.any():
            candidates = np.where(viable_mask)[0]
            print(f"\n  WARNING: No viable model within R² tolerance "
                  f"({r2_threshold:.5f}).")
            print(f"  Relaxing to best viable model.")
        else:
            candidates = np.array([best_idx])
            print(f"\n  WARNING: No model satisfies convexity + monotonicity.")
            print(f"  Falling back to original R²-based selection.")

        complexities = np.array([int(equations.iloc[i]['complexity'])
                                 for i in candidates])
        best_idx = int(candidates[np.argmin(complexities)])
        best_r2 = r2_tests[best_idx]
        best_expr = sr.sympy(index=best_idx)
        original_expr_str = str(best_expr)
        eps_convex = 0.0

        ci = constraint_info[best_idx]
        c_sel = int(equations.iloc[best_idx]['complexity'])
        print(f"\n  => Selected idx={best_idx} (c={c_sel}, "
              f"R²={best_r2:.6f})")
        print(f"     convex={ci['convex']}, monotonic={ci['monotonic']}, "
              f"grad=({ci['grad'][0]:.4f}, {ci['grad'][1]:.4f})")

        # --- Convexify if needed ---
        if not args.no_convexify:
            best_expr, eps_convex, min_eig_orig = convexify_expression(
                best_expr, X, margin=args.convex_margin)
            if eps_convex > 0:
                print(f"\n  Convexified:")
                print(f"    original min eigenvalue = {min_eig_orig:.6e}")
                print(f"    added eps*(I1b^2 + I2b^2) with eps = "
                      f"{eps_convex:.6f}")
                is_ok, new_min = check_convexity(best_expr, X)
                print(f"    new min eigenvalue = {new_min:.6e}  "
                      f"({'OK' if is_ok else 'STILL NOT CONVEX'})")
            else:
                print(f"\n  Already convex (min eig = {min_eig_orig:.6e})")
        else:
            print(f"\n  Convexification skipped (--no-convexify)")

        # --- Generate Warp snippet for PySR ---
        snippet = generate_warp_code(
            sr, best_idx, best_r2, D1=D1,
            expr_override=best_expr, eps_convex=eps_convex)
        print(f"\n{snippet}")

        if args.output:
            out_path = Path(args.output)
            out_path.write_text(snippet)
            print(f"Warp snippet written to: {out_path}")

    # ==================================================================
    #  Step 6: Write distilled model config JSON  (shared by both methods)
    # ==================================================================
    import sympy as sp
    config = {
        'expression': str(best_expr),
        'original_expression': original_expr_str,
        'D1': D1,
        'nu': args.nu,
        'r2_test': float(best_r2),
        'epsilon': eps_convex,
        'convexified': eps_convex > 0,
        'method': args.method,
    }
    config_path = (Path(args.output).with_suffix('.json') if args.output
                   else Path(__file__).parent / 'distilled_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"\nDistilled config saved: {config_path}")

    # --- Print final expression ---
    print(f"\nFinal expression (SymPy):")
    print(f"  ψ_dev = {str(best_expr)}")
    if eps_convex > 0:
        print(f"  (includes convexifier eps={eps_convex:.6f})")
    print(f"  ψ = ψ_dev + {D1:.6f}*(J-1)^2")
    print(f"\nDone.")


if __name__ == '__main__':
    main()
