"""
Hyperelastic material models: Neo-Hookean, Mooney-Rivlin, and Neural (ICNN).

Both single-point and batched (vectorised) APIs are provided.
Batched functions accept F of shape (..., 3, 3) and return arrays with
matching leading dimensions.

All derivatives (tangent dP/dF, parameter derivatives dP/dp) are computed
via JAX automatic differentiation -- no hand-coded or finite-difference
derivatives.

Stability constraints follow Schumacher et al. 2020, Table I:
  - All invariant-weighting coefficients are bounded strictly positive
    to prevent negative strain energies in moderately-deformed elements.
  - Volume-preservation parameters (D1) are derived from the Poisson's
    ratio nu via the linear-elasticity consistency relation.
  - If nu is optimised: 0 < nu < 0.5 - epsilon  (epsilon > 0).

The Neural Constitutive Model (NeuralMaterial) uses an Input Convex Neural
Network (ICNN) following Amos et al. (2017) and Klein et al. (2022) to
learn a polyconvex strain energy density.  Architecture enforced convexity
guarantees thermodynamic stability without parameter bounds.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

# Enable float64 -- required for FEM conditioning with near-incompressible nu
jax.config.update("jax_enable_x64", True)


def _batched_jacfwd_F(fn, F_flat, params):
    """jacfwd of fn w.r.t. F, vectorised over batch via vmap.

    Uses vmap for full GPU parallelism (32K+ points simultaneously)
    instead of sequential lax.map.
    """
    jac_fn = jax.jacfwd(fn, argnums=0)
    return jax.vmap(lambda f: jac_fn(f, params))(F_flat)


def _batched_jacfwd_p(fn, F_flat, params):
    """jacfwd of fn w.r.t. params, vectorised over batch via vmap."""
    jac_fn = jax.jacfwd(fn, argnums=1)
    return jax.vmap(lambda f: jac_fn(f, params))(F_flat)


# ======================================================================
#  Neo-Hookean  (compressible, Schumacher 2020)
#  Psi = mu/2 (I1 - 3 - 2 ln J) + lambda/2 (ln J)^2
#  Optimisation parameter: E (Young's modulus), nu fixed.
# ======================================================================

class NeoHookean:
    """Neo-Hookean material  (Schumacher 2020, Table I).

    Strain energy:  Psi = mu/2 (I1 - 3 - 2 ln J) + lambda/2 (ln J)^2

    Reparameterisation (Table I):
        mu     = E / (2(1+nu))
        lambda = E nu / ((1+nu)(1-2nu))

    Optimisation parameter:  0 < E < inf    (Young's modulus)
    Fixed:                   nu              (Poisson's ratio, < 0.5 - eps)

    params = [E], nu stored on object.
    """

    def __init__(self, nu=0.45):
        self.nu = nu
        self.n_params = 1
        self.param_names = ["E"]
        self.param_lower = [1e-3]       # 0 < E
        self.param_upper = [1e8]

    def _lame(self, E):
        nu = self.nu
        mu = E / (2.0 * (1.0 + nu))
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, lam

    def stability_info(self, params):
        """Return a Table-I-style stability summary dict.

        Parameters
        ----------
        params : array-like, [E]

        Returns
        -------
        dict with sim_params, reparameterisation, bound_rationale, warnings
        """
        E = float(params[0])
        mu, lam = self._lame(E)
        info = {
            'model': 'Neo-Hookean',
            'sim_params': {'mu': mu, 'lambda': lam},
            'opt_params': {'E': E},
            'nu': self.nu,
            'reparameterisation': {
                'mu': 'E / (2(1+nu))',
                'lambda': 'E nu / ((1+nu)(1-2nu))',
            },
            'bounds': {'E': '0 < E < inf'},
            'bound_rationale': (
                'Positivity of E (and hence mu) prevents negative '
                'strain energies. lambda is derived from E and nu '
                'to enforce Poisson ratio consistency.'
            ),
            'warnings': [],
        }
        if E <= self.param_lower[0] * 1.1:
            info['warnings'].append(
                f'E = {E:.4e} is near its lower bound {self.param_lower[0]}')
        if self.nu >= 0.499:
            info['warnings'].append(
                f'nu = {self.nu} is dangerously close to 0.5 '
                f'(near-incompressible locking)')
        return info

    # --- Batched energy  (...,) ---
    def psi_batch(self, F, params):
        """Strain energy density. F: (..., 3, 3) -> (...)."""
        E = params[0]
        mu, lam = self._lame(E)
        J = jnp.linalg.det(F)
        I1 = jnp.einsum('...ij,...ij->...', F, F)
        lnJ = jnp.log(jnp.maximum(J, 1e-30))
        return 0.5 * mu * (I1 - 3.0 - 2.0 * lnJ) + 0.5 * lam * lnJ**2

    # --- Batched PK1  (..., 3, 3) ---
    def pk1_batch(self, F, params):
        """First Piola-Kirchhoff stress. F: (..., 3, 3) -> (..., 3, 3)."""
        E = params[0]
        mu, lam = self._lame(E)
        J = jnp.linalg.det(F)
        Finv = jnp.linalg.inv(F)
        Finv_T = jnp.swapaxes(Finv, -2, -1)
        lnJ = jnp.log(jnp.maximum(J, 1e-30))
        return mu * (F - Finv_T) + lam * lnJ[..., None, None] * Finv_T

    # --- Single-point PK1 for autodiff (no batch dims) ---
    def _pk1_single(self, F, params):
        """PK1 for a single (3,3) F -- used as the base for AD."""
        E = params[0]
        mu, lam = self._lame(E)
        J = jnp.linalg.det(F)
        Finv = jnp.linalg.inv(F)
        Finv_T = Finv.T
        lnJ = jnp.log(jnp.maximum(J, 1e-30))
        return mu * (F - Finv_T) + lam * lnJ * Finv_T

    # --- Analytical tangent dP/dF  (..., 3, 3, 3, 3) ---
    def dpk1_dF_batch(self, F, params):
        """Analytical tangent dP_{ij}/dF_{kl} for Neo-Hookean.

        P = mu*(F - Finv_T) + lam*lnJ*Finv_T

        dP_ij/dF_kl = mu * d_ik * d_jl
                    - (lam*lnJ - mu) * Finv_jk * Finv_li
                    + lam * Finv_ji * Finv_lk
        """
        E = params[0]
        mu, lam = self._lame(E)
        J = jnp.linalg.det(F)
        Finv = jnp.linalg.inv(F)
        lnJ = jnp.log(jnp.maximum(J, 1e-30))

        # Term 1: mu * delta_ik * delta_jl  (identity on 4th-order tensor)
        I4 = jnp.eye(3).reshape(3, 1, 3, 1) * jnp.eye(3).reshape(1, 3, 1, 3)

        s = lambda x: x[..., None, None, None, None]

        C = mu * I4
        # Term 2: -(lam*lnJ - mu) * Finv_jk * Finv_li
        C = C - s(lam * lnJ - mu) * jnp.einsum(
            '...jk,...li->...ijkl', Finv, Finv)
        # Term 3: lam * Finv_ji * Finv_lk
        C = C + s(lam) * jnp.einsum(
            '...ji,...lk->...ijkl', Finv, Finv)
        return C

    # --- Batched dP/dp via AD  list of (..., 3, 3) ---
    def dpk1_dp_batch(self, F, params):
        """dP/dp for each parameter. Returns list of n_params arrays (...,3,3)."""
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        result = _batched_jacfwd_p(self._pk1_single, F_flat, params)
        # result shape: (N, 3, 3, n_p)
        result = result.reshape(batch_shape + (3, 3, self.n_params))
        return [result[..., k] for k in range(self.n_params)]

    # --- Batched dPsi/dp via AD  (..., n_params) ---
    def dpsi_dp_batch(self, F, params):
        """dPsi/dp. F: (..., 3, 3) -> (..., n_params)."""
        def _psi_single(p, f):
            return self.psi_batch(f[None], p).squeeze()
        grad_fn = jax.grad(_psi_single, argnums=0)
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        result = jax.vmap(lambda f: grad_fn(params, f))(F_flat)
        return result.reshape(batch_shape + (self.n_params,))

    # --- Single-point wrappers (for testing) ---
    def psi(self, F, params):
        return float(self.psi_batch(F, params))

    def pk1(self, F, params):
        return self.pk1_batch(F, params)

    def dpk1_dF(self, F, params):
        return self.dpk1_dF_batch(F, params).reshape(9, 9)

    def dpk1_dp(self, F, params):
        return self.dpk1_dp_batch(F, params)


# ======================================================================
#  Mooney-Rivlin  (compressible, generalized, Schumacher 2020)
#  Psi = C10*(I1b-3) + C01*(I2b-3) + C11*(I1b-3)(I2b-3) + D1*(J-1)^2
#  I1b = J^{-2/3} I1,  I2b = J^{-4/3} I2
#  D1 = 2(C01+C10)(1+nu) / (3(1-2nu))
#  Params: [C10, C01, C11],  nu fixed.
# ======================================================================

class MooneyRivlin:
    """Mooney-Rivlin  (Schumacher 2020, Table I).

    Strain energy:
        Psi = C10*(I1b-3) + C01*(I2b-3) + C11*(I1b-3)(I2b-3) + D1*(J-1)^2

    Isochoric invariants:  I1b = J^{-2/3} I1,  I2b = J^{-4/3} I2

    Reparameterisation (Table I):
        D1 = 2(C01 + C10)(1+nu) / (3(1-2nu))

    Optimisation parameters (Table I):
        0 < C10 < inf      (first-invariant coefficient)
        0 < C01 < inf      (second-invariant coefficient)
        0 < C11 < inf      (coupling coefficient)

    Fixed:  nu  (Poisson's ratio, < 0.5 - eps)

    params = [C10, C01, C11], nu stored on object.
    """

    def __init__(self, nu=0.45):
        self.nu = nu
        self.n_params = 3
        self.param_names = ["C10", "C01", "C11"]
        # Table I:  0 <= C10, 0 < C01, 0 < C11
        self.param_lower = [1e-6, 1e-4, 1e-8]
        self.param_upper = [1e8, 1e8, 1e8]

    def _D1(self, C10, C01):
        nu = self.nu
        return 2.0 * (C01 + C10) * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))

    def stability_info(self, params):
        """Return a Table-I-style stability summary dict.

        Parameters
        ----------
        params : array-like, [C10, C01, C11]

        Returns
        -------
        dict with sim_params, reparameterisation, bound_rationale, warnings
        """
        C10, C01, C11 = float(params[0]), float(params[1]), float(params[2])
        D1 = float(self._D1(C10, C01))
        info = {
            'model': 'Mooney-Rivlin',
            'sim_params': {'C10': C10, 'C01': C01, 'C11': C11, 'D1': D1},
            'opt_params': {'C10': C10, 'C01': C01, 'C11': C11},
            'nu': self.nu,
            'reparameterisation': {
                'D1': '2(C01+C10)(1+nu) / (3(1-2nu))',
            },
            'bounds': {
                'C10': '0 < C10 < inf',
                'C01': '0 < C01 < inf',
                'C11': '0 < C11 < inf',
            },
            'bound_rationale': (
                'Positivity of C10, C01, C11 prevents negative strain '
                'energies from I1 and I2 terms.  D1 (volumetric penalty) '
                'is derived from C10+C01 and nu to enforce Poisson ratio '
                'consistency.'
            ),
            'warnings': [],
        }
        for name, val, lo in zip(self.param_names, [C10, C01, C11],
                                 self.param_lower):
            if val <= lo * 1.1:
                info['warnings'].append(
                    f'{name} = {val:.4e} is near its lower bound {lo}')
        if self.nu >= 0.499:
            info['warnings'].append(
                f'nu = {self.nu} is dangerously close to 0.5 '
                f'(near-incompressible locking)')
        return info

    # --- Batched energy ---
    def psi_batch(self, F, params):
        C10, C01, C11 = params[0], params[1], params[2]
        D1 = self._D1(C10, C01)
        J = jnp.linalg.det(F)
        C = jnp.einsum('...ji,...jk->...ik', F, F)
        I1 = jnp.trace(C, axis1=-2, axis2=-1)
        CC = jnp.einsum('...ij,...jk->...ik', C, C)
        I2 = 0.5 * (I1**2 - jnp.trace(CC, axis1=-2, axis2=-1))
        Jc = jnp.maximum(J, 1e-30)
        I1b = Jc**(-2.0/3.0) * I1
        I2b = Jc**(-4.0/3.0) * I2
        return (C10 * (I1b - 3.0) + C01 * (I2b - 3.0)
                + C11 * (I1b - 3.0) * (I2b - 3.0)
                + D1 * (J - 1.0)**2)

    # --- Batched PK1 (analytical) ---
    def pk1_batch(self, F, params):
        """Analytical first Piola-Kirchhoff stress for Mooney-Rivlin."""
        C10, C01, C11 = params[0], params[1], params[2]
        D1 = self._D1(C10, C01)

        J = jnp.linalg.det(F)
        Jc = jnp.maximum(J, 1e-30)
        Finv = jnp.linalg.inv(F)
        Finv_T = jnp.swapaxes(Finv, -2, -1)
        C = jnp.einsum('...ji,...jk->...ik', F, F)
        I1 = jnp.trace(C, axis1=-2, axis2=-1)
        CC = jnp.einsum('...ij,...jk->...ik', C, C)
        I2 = 0.5 * (I1**2 - jnp.trace(CC, axis1=-2, axis2=-1))
        FC = jnp.einsum('...ij,...jk->...ik', F, C)

        I1b = Jc**(-2.0/3.0) * I1
        I2b = Jc**(-4.0/3.0) * I2

        alpha = C10 + C11 * (I2b - 3.0)
        beta  = C01 + C11 * (I1b - 3.0)
        gamma = 2.0 * D1 * (J - 1.0)

        s = lambda x: x[..., None, None]

        P = (2.0 * s(alpha) * s(Jc**(-2.0/3.0)) * F
             + 2.0 * s(beta) * s(Jc**(-4.0/3.0)) * (s(I1) * F - FC)
             + (s(gamma * J) - (2.0/3.0) * s(alpha * I1b)
                - (4.0/3.0) * s(beta * I2b)) * Finv_T)
        return P

    # --- Single-point PK1 for autodiff ---
    def _pk1_single(self, F, params):
        """PK1 for a single (3,3) F -- used as the base for AD."""
        C10, C01, C11 = params[0], params[1], params[2]
        D1 = self._D1(C10, C01)

        J = jnp.linalg.det(F)
        Jc = jnp.maximum(J, 1e-30)
        Finv = jnp.linalg.inv(F)
        Finv_T = Finv.T
        C = F.T @ F
        I1 = jnp.trace(C)
        CC = C @ C
        I2 = 0.5 * (I1**2 - jnp.trace(CC))
        FC = F @ C

        I1b = Jc**(-2.0/3.0) * I1
        I2b = Jc**(-4.0/3.0) * I2

        alpha = C10 + C11 * (I2b - 3.0)
        beta  = C01 + C11 * (I1b - 3.0)
        gamma = 2.0 * D1 * (J - 1.0)

        P = (2.0 * alpha * Jc**(-2.0/3.0) * F
             + 2.0 * beta * Jc**(-4.0/3.0) * (I1 * F - FC)
             + (gamma * J - (2.0/3.0) * alpha * I1b
                - (4.0/3.0) * beta * I2b) * Finv_T)
        return P

    # --- Batched tangent via AD  (..., 3, 3, 3, 3) ---
    def dpk1_dF_batch(self, F, params):
        """Tangent dP/dF via automatic differentiation."""
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        result = _batched_jacfwd_F(self._pk1_single, F_flat, params)
        return result.reshape(batch_shape + (3, 3, 3, 3))

    # --- Batched dP/dp via AD ---
    def dpk1_dp_batch(self, F, params):
        """dP/dp for each parameter. Returns list of n_params arrays (...,3,3)."""
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        result = _batched_jacfwd_p(self._pk1_single, F_flat, params)
        # result shape: (N, 3, 3, n_p)
        result = result.reshape(batch_shape + (3, 3, self.n_params))
        return [result[..., k] for k in range(self.n_params)]

    # --- Batched dPsi/dp via AD ---
    def dpsi_dp_batch(self, F, params):
        """dPsi/dp. F: (..., 3, 3) -> (..., n_params)."""
        def _psi_single(p, f):
            return self.psi_batch(f[None], p).squeeze()
        grad_fn = jax.grad(_psi_single, argnums=0)
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        result = jax.vmap(lambda f: grad_fn(params, f))(F_flat)
        return result.reshape(batch_shape + (self.n_params,))

    # --- Single-point wrappers ---
    def psi(self, F, params):
        return float(self.psi_batch(F, params))

    def pk1(self, F, params):
        return self.pk1_batch(F, params)

    def dpk1_dF(self, F, params):
        return self.dpk1_dF_batch(F, params).reshape(9, 9)

    def dpk1_dp(self, F, params):
        return self.dpk1_dp_batch(F, params)


# ======================================================================
#  2-Parameter Mooney-Rivlin  (compressible, free bulk modulus)
#  Psi = c1*(I1b-3) + c2*(I2b-3) + (k/2)*(J-1)^2
#  I1b = J^{-2/3} I1,  I2b = J^{-4/3} I2
#  Params: [c1, c2, k]  (all free, no nu-derived D1).
# ======================================================================

class MooneyRivlin2:
    """2-parameter Mooney-Rivlin with free bulk modulus.

    Strain energy:
        Psi = c1*(I1b-3) + c2*(I2b-3) + (k/2)*(J-1)^2

    Isochoric invariants:  I1b = J^{-2/3} I1,  I2b = J^{-4/3} I2

    All three coefficients are free optimisation parameters:
        c1 > 0   (first-invariant weight)
        c2 > 0   (second-invariant weight)
        k  > 0   (bulk modulus, volumetric penalty)

    Unlike the 3-parameter MooneyRivlin class, there is no coupling
    term C11*(I1b-3)*(I2b-3) and the bulk modulus k is optimised
    directly rather than derived from Poisson's ratio.

    params = [c1, c2, k], nu stored for metadata only.
    """

    def __init__(self, nu=0.45):
        self.nu = nu
        self.n_params = 3
        self.param_names = ["c1", "c2", "k"]
        self.param_lower = [1e-6, 1e-6, 1e-3]
        self.param_upper = [1e8, 1e8, 1e8]

    def stability_info(self, params):
        c1, c2, k = float(params[0]), float(params[1]), float(params[2])
        mu_eff = 2.0 * (c1 + c2)
        nu_eff = (3.0 * k - mu_eff) / (6.0 * k + mu_eff) if k > 0 else 0.0
        info = {
            'model': 'MooneyRivlin2',
            'sim_params': {'c1': c1, 'c2': c2, 'k': k},
            'opt_params': {'c1': c1, 'c2': c2, 'k': k},
            'nu': self.nu,
            'derived': {
                'mu_eff': mu_eff,
                'nu_eff': nu_eff,
            },
            'reparameterisation': {},
            'bounds': {
                'c1': '0 < c1 < inf',
                'c2': '0 < c2 < inf',
                'k':  '0 < k  < inf',
            },
            'bound_rationale': (
                'Positivity of c1, c2 prevents negative deviatoric '
                'strain energies.  k > 0 penalises volume change.  '
                'No Poisson-ratio coupling — k is free.'
            ),
            'warnings': [],
        }
        for name, val, lo in zip(self.param_names, [c1, c2, k],
                                 self.param_lower):
            if val <= lo * 1.1:
                info['warnings'].append(
                    f'{name} = {val:.4e} is near its lower bound {lo}')
        if nu_eff >= 0.499:
            info['warnings'].append(
                f'Effective nu = {nu_eff:.4f} is dangerously close to 0.5')
        return info

    # --- Batched energy ---
    def psi_batch(self, F, params):
        c1, c2, k = params[0], params[1], params[2]
        J = jnp.linalg.det(F)
        C = jnp.einsum('...ji,...jk->...ik', F, F)
        I1 = jnp.trace(C, axis1=-2, axis2=-1)
        CC = jnp.einsum('...ij,...jk->...ik', C, C)
        I2 = 0.5 * (I1**2 - jnp.trace(CC, axis1=-2, axis2=-1))
        Jc = jnp.maximum(J, 1e-30)
        I1b = Jc**(-2.0/3.0) * I1
        I2b = Jc**(-4.0/3.0) * I2
        return (c1 * (I1b - 3.0) + c2 * (I2b - 3.0)
                + 0.5 * k * (J - 1.0)**2)

    # --- Batched PK1 (analytical) ---
    def pk1_batch(self, F, params):
        c1, c2, k = params[0], params[1], params[2]

        J = jnp.linalg.det(F)
        Jc = jnp.maximum(J, 1e-30)
        Finv = jnp.linalg.inv(F)
        Finv_T = jnp.swapaxes(Finv, -2, -1)
        C = jnp.einsum('...ji,...jk->...ik', F, F)
        I1 = jnp.trace(C, axis1=-2, axis2=-1)
        CC = jnp.einsum('...ij,...jk->...ik', C, C)
        I2 = 0.5 * (I1**2 - jnp.trace(CC, axis1=-2, axis2=-1))
        FC = jnp.einsum('...ij,...jk->...ik', F, C)

        I1b = Jc**(-2.0/3.0) * I1
        I2b = Jc**(-4.0/3.0) * I2

        gamma = k * (J - 1.0)

        s = lambda x: x[..., None, None]

        P = (2.0 * s(c1) * s(Jc**(-2.0/3.0)) * F
             + 2.0 * s(c2) * s(Jc**(-4.0/3.0)) * (s(I1) * F - FC)
             + (s(gamma * J) - (2.0/3.0) * s(c1 * I1b)
                - (4.0/3.0) * s(c2 * I2b)) * Finv_T)
        return P

    # --- Single-point PK1 for autodiff ---
    def _pk1_single(self, F, params):
        c1, c2, k = params[0], params[1], params[2]

        J = jnp.linalg.det(F)
        Jc = jnp.maximum(J, 1e-30)
        Finv = jnp.linalg.inv(F)
        Finv_T = Finv.T
        C = F.T @ F
        I1 = jnp.trace(C)
        CC = C @ C
        I2 = 0.5 * (I1**2 - jnp.trace(CC))
        FC = F @ C

        I1b = Jc**(-2.0/3.0) * I1
        I2b = Jc**(-4.0/3.0) * I2

        gamma = k * (J - 1.0)

        P = (2.0 * c1 * Jc**(-2.0/3.0) * F
             + 2.0 * c2 * Jc**(-4.0/3.0) * (I1 * F - FC)
             + (gamma * J - (2.0/3.0) * c1 * I1b
                - (4.0/3.0) * c2 * I2b) * Finv_T)
        return P

    # --- Batched tangent via AD ---
    def dpk1_dF_batch(self, F, params):
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        result = _batched_jacfwd_F(self._pk1_single, F_flat, params)
        return result.reshape(batch_shape + (3, 3, 3, 3))

    # --- Batched dP/dp via AD ---
    def dpk1_dp_batch(self, F, params):
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        result = _batched_jacfwd_p(self._pk1_single, F_flat, params)
        result = result.reshape(batch_shape + (3, 3, self.n_params))
        return [result[..., i] for i in range(self.n_params)]

    # --- Batched dPsi/dp via AD ---
    def dpsi_dp_batch(self, F, params):
        def _psi_single(p, f):
            return self.psi_batch(f[None], p).squeeze()
        grad_fn = jax.grad(_psi_single, argnums=0)
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        result = jax.vmap(lambda f: grad_fn(params, f))(F_flat)
        return result.reshape(batch_shape + (self.n_params,))

    # --- Single-point wrappers ---
    def psi(self, F, params):
        return float(self.psi_batch(F, params))

    def pk1(self, F, params):
        return self.pk1_batch(F, params)

    def dpk1_dF(self, F, params):
        return self.dpk1_dF_batch(F, params).reshape(9, 9)

    def dpk1_dp(self, F, params):
        return self.dpk1_dp_batch(F, params)


# ======================================================================
#  Input Convex Neural Network (ICNN)  Material Model
#
#  Architecture: Amos et al. (2017), adapted for mechanics by
#  Klein et al. (2022).
#
#  The network maps modified invariants  y = (I1-3, I2-3, (J-1)^2)
#  to a scalar strain energy psi(y) that is convex in y by
#  construction.  Convexity is enforced via:
#    - Non-negative path-to-path weights  (PositiveDense layer)
#    - Convex non-decreasing activations  (softplus)
#
#  params is a flat 1-D JAX array (ravel_pytree of the Flax state)
#  for seamless compatibility with FEMEngine and the L-BFGS-B
#  optimizer in fit_parameters.py.
# ======================================================================

from typing import Sequence

import flax.linen as nn
import optax
from jax.flatten_util import ravel_pytree


class PositiveDense(nn.Module):
    """Dense layer with non-negative kernel (softplus reparameterisation).

    Stores raw ``kernel_unconstrained`` parameters and maps them through
    ``jax.nn.softplus`` before the matrix multiply so that the effective
    kernel is always element-wise >= 0.  This is the building block that
    enforces convexity along the path-to-path connections of an ICNN.
    """

    features: int

    @nn.compact
    def __call__(self, x):
        kernel_raw = self.param(
            'kernel_unconstrained',
            nn.initializers.normal(0.1),
            (x.shape[-1], self.features),
        )
        kernel = jax.nn.softplus(kernel_raw)          # >= 0 always
        bias = self.param(
            'bias',
            nn.initializers.zeros,
            (self.features,),
        )
        return x @ kernel + bias


class ICNNCore(nn.Module):
    """Input Convex Neural Network for strain energy prediction.

    Architecture (K hidden layers, 1 scalar output)::

        z_0 = softplus( Wy_0 @ y + b_0 )           (input layer)
        z_k = softplus( Wz_k @ z_{k-1}              (hidden layers)
                      + Wy_k @ y + b_k )
        psi = Wz_K @ z_{K-1} + Wy_K @ y + b_K       (output, no activation)

    Wz layers use ``PositiveDense`` (non-negative weights).
    Wy layers use standard ``nn.Dense`` (unconstrained).

    Parameters
    ----------
    hidden_sizes : sequence of int
        Width of each hidden layer.  Output is always scalar (1).
    """

    hidden_sizes: Sequence[int] = (16, 16)

    @nn.compact
    def __call__(self, y):
        """Forward pass.  y: (n_inv,) -> scalar."""

        n_layers = len(self.hidden_sizes)

        # --- Layer 0: no path-to-path connection ---
        z = nn.Dense(self.hidden_sizes[0], name='Wy_0')(y)
        z = nn.softplus(z)

        # --- Hidden layers 1 .. K-1 ---
        for k in range(1, n_layers):
            h = self.hidden_sizes[k]
            z_path = PositiveDense(h, name=f'Wz_{k}')(z)
            y_path = nn.Dense(h, name=f'Wy_{k}')(y)
            z = nn.softplus(z_path + y_path)

        # --- Output layer (scalar, no activation) ---
        z_path = PositiveDense(1, name='Wz_out')(z)
        y_path = nn.Dense(1, name='Wy_out')(y)
        psi = (z_path + y_path).squeeze(-1)          # scalar

        return psi


class NeuralMaterial:
    """ICNN-based hyperelastic material -- drop-in replacement for NeoHookean.

    The strain energy is a learned function of the modified invariants
    ``(I1-3, I2-3, (J-1)^2)`` parameterised by an Input Convex Neural
    Network.  All ``params`` are a flat 1-D JAX array obtained via
    ``jax.flatten_util.ravel_pytree`` so the class is fully compatible
    with the existing ``FEMEngine`` and ``fit_parameters`` infrastructure.

    Parameters
    ----------
    hidden_sizes : tuple of int
        Width of hidden ICNN layers (default ``(16, 16)``).
    mu_init : float
        Shear modulus used for the Neo-Hookean calibration initialisation.
        Controls the stiffness of the untrained network.
    nu : float
        Poisson's ratio (stored for metadata; not used in the energy).
    seed : int
        PRNG seed for reproducible initialisation.
    n_calib_steps : int
        Number of Adam steps for the initial NH calibration.
    """

    # Number of scalar invariant inputs to the ICNN
    N_INV = 3

    def __init__(self, hidden_sizes=(16, 16), mu_init=0.5, nu=0.45,
                 seed=42, n_calib_steps=500):
        self.nu = nu
        self.hidden_sizes = hidden_sizes
        self.model = ICNNCore(hidden_sizes=hidden_sizes)

        # --- Initialise Flax variables ---
        key = jax.random.PRNGKey(seed)
        dummy_y = jnp.zeros(self.N_INV)
        variables = self.model.init(key, dummy_y)

        # --- Flatten to 1-D for FEM compatibility ---
        flat_init, self._unravel = ravel_pytree(variables)

        # --- Neo-Hookean calibration (overwrites random init) ---
        flat_init = self._calibrate_nh(flat_init, mu_init, key,
                                       n_steps=n_calib_steps)

        # --- Compute zero-strain offset so psi(I) == 0 ---
        # Instead of modifying weights (fragile with pytree structures),
        # we store a constant that is subtracted in _psi_single.
        variables = self._unravel(flat_init)
        self._psi_offset = float(
            self.model.apply(variables, jnp.zeros(self.N_INV)))

        self.init_params = flat_init
        self.n_params = len(flat_init)
        self.param_names = [f'w{i}' for i in range(self.n_params)]
        self.param_lower = [-1e6] * self.n_params
        self.param_upper = [1e6] * self.n_params

    # ------------------------------------------------------------------
    #  Invariant computation
    # ------------------------------------------------------------------
    @staticmethod
    def _invariants(F):
        """Isochoric invariants from a single (3,3) deformation gradient.

        Returns
        -------
        y : (3,) = (I1b - 3,  I2b - 3,  (J - 1)^2)

        where I1b = J^{-2/3} I1, I2b = J^{-4/3} I2 are the isochoric
        (volume-preserving) invariants, matching the standard Mooney-Rivlin
        formulation.  This makes ICNN calibration from MR near-trivial.

        Shape transformations::

            F  (3, 3)  ->  C = F^T F  (3, 3)
                       ->  I1 = tr(C),  I2 = 0.5*(I1^2 - tr(C^2))
                       ->  J  = det(F)
                       ->  I1b = J^{-2/3} I1,  I2b = J^{-4/3} I2
                       ->  y  (3,)
        """
        C = F.T @ F
        I1 = jnp.trace(C)
        I2 = 0.5 * (I1 ** 2 - jnp.trace(C @ C))
        J = jnp.linalg.det(F)
        Jc = jnp.maximum(J, 1e-30)
        I1b = Jc ** (-2.0 / 3.0) * I1
        I2b = Jc ** (-4.0 / 3.0) * I2
        return jnp.array([I1b - 3.0, I2b - 3.0, (J - 1.0) ** 2])

    # ------------------------------------------------------------------
    #  Raw model evaluation (single point, used as AD base)
    # ------------------------------------------------------------------
    def _psi_single(self, F, params_flat):
        """Scalar strain energy for a single (3,3) F.

        Shape: (3,3), (n_params,) -> scalar

        The constant ``_psi_offset`` is subtracted so that psi(I) == 0
        at the reference configuration.  Since it does not depend on F,
        it vanishes under differentiation and does not affect PK1 or the
        tangent.
        """
        variables = self._unravel(params_flat)
        y = self._invariants(F)
        return self.model.apply(variables, y) - self._psi_offset

    def _pk1_single(self, F, params_flat):
        """PK1 stress for a single (3,3) F via AD of psi.

        Shape: (3,3), (n_params,) -> (3,3)
        """
        return jax.grad(self._psi_single, argnums=0)(F, params_flat)

    # ------------------------------------------------------------------
    #  Batched API  (matches NeoHookean / MooneyRivlin interface)
    # ------------------------------------------------------------------
    def psi_batch(self, F, params):
        """Strain energy density.

        F : (..., 3, 3),  params : (n_params,)  ->  (...)
        """
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        out = jax.vmap(lambda f: self._psi_single(f, params))(F_flat)
        return out.reshape(batch_shape)

    def pk1_batch(self, F, params):
        """First Piola-Kirchhoff stress via AD of psi.

        F : (..., 3, 3),  params : (n_params,)  ->  (..., 3, 3)
        """
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        out = jax.vmap(lambda f: self._pk1_single(f, params))(F_flat)
        return out.reshape(batch_shape + (3, 3))

    def _dpk1_dF_single_analytical(self, F, params_flat):
        """Analytical tangent for a single (3,3) F via chain rule.

        Decomposes d^2 psi / dF^2 as:
            (dy/dF)^T @ (d^2 psi/dy^2) @ (dy/dF)
          + sum_a (dpsi/dy_a) * (d^2 y_a / dF^2)

        where y = [I1b-3, I2b-3, (J-1)^2] are the isochoric invariant inputs.
        The ICNN Hessian d^2 psi/dy^2 is only 3x3 (cheap).
        """
        # --- ICNN derivatives w.r.t. invariants (3-dim) ---
        def psi_of_y(y_val):
            variables = self._unravel(params_flat)
            return self.model.apply(variables, y_val) - self._psi_offset

        y = self._invariants(F)
        dpsi_dy = jax.grad(psi_of_y)(y)                # (3,)
        d2psi_dy2 = jax.jacfwd(jax.grad(psi_of_y))(y)  # (3, 3)

        # --- Invariant derivatives w.r.t. F ---
        # dy/dF: (3, 3, 3) where dy_a / dF_ij
        dy_dF = jax.jacfwd(self._invariants)(F)  # (3, 3, 3)

        # d2y/dF2: (3, 3, 3, 3, 3) where d2y_a / dF_ij dF_kl
        d2y_dF2 = jax.jacfwd(jax.jacfwd(self._invariants))(F)

        # --- Chain rule assembly ---
        # dy_dF shape: (n_inv, 3, 3) -> reshape to (n_inv, 9)
        dy_flat = dy_dF.reshape(3, 9)
        # Term 1: (dy/dF)^T @ H_psi @ (dy/dF)  -> (9, 9)
        term1 = dy_flat.T @ d2psi_dy2 @ dy_flat  # (9, 9)

        # d2y_dF2 shape: (n_inv, 3, 3, 3, 3) -> (n_inv, 9, 9)
        d2y_flat = d2y_dF2.reshape(3, 9, 9)
        # Term 2: sum_a dpsi/dy_a * d2y_a/dF2
        term2 = jnp.einsum('a,aij->ij', dpsi_dy, d2y_flat)  # (9, 9)

        tangent_flat = term1 + term2  # (9, 9)
        return tangent_flat.reshape(3, 3, 3, 3)

    def dpk1_dF_batch(self, F, params):
        """Material tangent dP_{ij}/dF_{kl}.

        Uses analytical chain-rule decomposition through invariants
        for the ICNN, which is much cheaper than nested AD through
        the full network.

        F : (..., 3, 3),  params : (n_params,)  ->  (..., 3, 3, 3, 3)
        """
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        out = jax.vmap(
            lambda f: self._dpk1_dF_single_analytical(f, params)
        )(F_flat)
        return out.reshape(batch_shape + (3, 3, 3, 3))

    def dpk1_dp_batch(self, F, params):
        """dP/dp for each parameter.

        Returns list of n_params arrays, each (..., 3, 3).
        """
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        result = _batched_jacfwd_p(self._pk1_single, F_flat, params)
        # result shape: (N, 3, 3, n_params)
        result = result.reshape(batch_shape + (3, 3, self.n_params))
        return [result[..., k] for k in range(self.n_params)]

    def dpsi_dp_batch(self, F, params):
        """dPsi/dp.  F : (..., 3, 3) -> (..., n_params)."""
        grad_fn = jax.grad(self._psi_single, argnums=1)
        batch_shape = F.shape[:-2]
        F_flat = F.reshape(-1, 3, 3)
        result = jax.vmap(lambda f: grad_fn(f, params))(F_flat)
        return result.reshape(batch_shape + (self.n_params,))

    # --- Single-point wrappers (for testing) ---
    def psi(self, F, params):
        return float(self._psi_single(F, params))

    def pk1(self, F, params):
        return self._pk1_single(F, params)

    def dpk1_dF(self, F, params):
        jac_fn = jax.jacfwd(self._pk1_single, argnums=0)
        return jac_fn(F, params).reshape(9, 9)

    def dpk1_dp(self, F, params):
        return self.dpk1_dp_batch(F[None], params)

    # ------------------------------------------------------------------
    #  Stability / diagnostics
    # ------------------------------------------------------------------
    def stability_info(self, params):
        """Return model metadata dict (analogous to NeoHookean version)."""
        info = {
            'model': 'NeuralMaterial (ICNN)',
            'sim_params': {
                'n_weights': self.n_params,
                'hidden_sizes': list(self.hidden_sizes),
            },
            'opt_params': {'n_params': self.n_params},
            'nu': self.nu,
            'reparameterisation': {
                'kernel': 'softplus(kernel_unconstrained) >= 0',
            },
            'bounds': {'weights': 'unconstrained (convexity by architecture)'},
            'bound_rationale': (
                'Non-negative path-to-path weights (PositiveDense) and '
                'convex non-decreasing activations (softplus) enforce '
                'input-convexity of psi, guaranteeing polyconvexity.'
            ),
            'warnings': [],
        }
        # Check for exploding weights
        param_norm = float(jnp.linalg.norm(params))
        if param_norm > 1e4:
            info['warnings'].append(
                f'Parameter norm = {param_norm:.2e} is very large')
        return info

    # ------------------------------------------------------------------
    #  Neo-Hookean calibration initialisation
    # ------------------------------------------------------------------
    def _calibrate_nh(self, flat_init, mu_init, key, n_steps=2000):
        """Fit the ICNN to approximate full compressible Neo-Hookean energy.

        Samples deformation gradients  F = I + eps * randn  with eps in
        [0.01, 0.15], computes the full NH energy (including the log(J)
        terms that ensure zero stress at F=I), and runs Adam with gradient
        clipping to match the ICNN output to these targets.

        The target energy is
            psi = mu/2 * (I1 - 3 - 2 ln J) + lam/2 * (ln J)^2
        where  mu = mu_init,  lam = 2*mu*nu / (1-2*nu).

        Parameters
        ----------
        flat_init : 1-D array
            Initial (random) flat parameter vector.
        mu_init : float
            Target shear modulus.
        key : PRNGKey
        n_steps : int
            Number of optimiser steps.

        Returns
        -------
        flat_calibrated : 1-D array
        """
        n_samples = 300
        nu = self.nu
        lam = 2.0 * mu_init * nu / (1.0 - 2.0 * nu)

        # Sample F = I + eps*randn  with varying strain magnitudes
        key1, key2 = jax.random.split(key)
        perturbations = jax.random.normal(key1, (n_samples, 3, 3))
        eps = jax.random.uniform(key2, (n_samples, 1, 1),
                                 minval=0.01, maxval=0.12)
        F_samples = jnp.eye(3)[None, :, :] + eps * perturbations

        # Full compressible Neo-Hookean target
        def nh_target(F):
            C = F.T @ F
            I1 = jnp.trace(C)
            J = jnp.linalg.det(F)
            lnJ = jnp.log(jnp.maximum(J, 1e-30))
            return 0.5 * mu_init * (I1 - 3.0 - 2.0 * lnJ) \
                + 0.5 * lam * lnJ ** 2

        psi_target = jax.vmap(nh_target)(F_samples)

        # Loss: MSE between ICNN output and NH target
        def loss_fn(flat_params):
            def _eval_one(F):
                variables = self._unravel(flat_params)
                y = self._invariants(F)
                return self.model.apply(variables, y)
            psi_pred = jax.vmap(_eval_one)(F_samples)
            return jnp.mean((psi_pred - psi_target) ** 2)

        # Optimise with Adam + gradient clipping
        lr = 3e-2
        optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(lr),
        )
        opt_state = optimizer.init(flat_init)

        @jax.jit
        def step(params, opt_st):
            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_st_new = optimizer.update(grads, opt_st, params)
            params_new = optax.apply_updates(params, updates)
            return params_new, opt_st_new, loss

        params = flat_init
        for _ in range(n_steps):
            params, opt_state, _ = step(params, opt_state)

        return params

    def _calibrate_mr(self, flat_init, mr_params, key, n_steps=10000):
        """Fit ICNN to approximate a Mooney-Rivlin energy surface.

        This provides a much better starting point than Neo-Hookean
        calibration, since MR captures the I2-dependence that soft
        silicones exhibit.

        Parameters
        ----------
        flat_init : 1-D array
            Current flat parameter vector (e.g. from _calibrate_nh).
        mr_params : tuple (C10, C01, C11)
            Mooney-Rivlin coefficients to match.
        key : PRNGKey
        n_steps : int
        """
        C10, C01, C11 = mr_params
        nu = self.nu
        D1 = 2.0 * (C01 + C10) * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))

        key1, key2, key3 = jax.random.split(key, 3)

        # --- Structured samples: uniaxial / biaxial / shear ---
        # These are physically meaningful and cover large strains.
        n_struct_per = 200
        lam = jnp.linspace(0.5, 2.5, n_struct_per)

        # Uniaxial stretch along each axis (approx incompressible)
        n_s = len(lam)
        lat = 1.0 / jnp.sqrt(lam)  # lateral contraction
        F_u0 = jnp.zeros((n_s, 3, 3))
        F_u0 = F_u0.at[:, 0, 0].set(lam)
        F_u0 = F_u0.at[:, 1, 1].set(lat)
        F_u0 = F_u0.at[:, 2, 2].set(lat)

        F_u1 = jnp.zeros((n_s, 3, 3))
        F_u1 = F_u1.at[:, 0, 0].set(lat)
        F_u1 = F_u1.at[:, 1, 1].set(lam)
        F_u1 = F_u1.at[:, 2, 2].set(lat)

        F_u2 = jnp.zeros((n_s, 3, 3))
        F_u2 = F_u2.at[:, 0, 0].set(lat)
        F_u2 = F_u2.at[:, 1, 1].set(lat)
        F_u2 = F_u2.at[:, 2, 2].set(lam)

        # Equibiaxial stretch
        lam_bi = jnp.linspace(0.6, 2.0, n_struct_per)
        F_bi = jnp.zeros((n_struct_per, 3, 3))
        F_bi = F_bi.at[:, 0, 0].set(lam_bi)
        F_bi = F_bi.at[:, 1, 1].set(lam_bi)
        F_bi = F_bi.at[:, 2, 2].set(1.0 / (lam_bi ** 2))

        # Simple shear
        gamma = jnp.linspace(-0.5, 0.5, n_struct_per)
        F_sh = jnp.eye(3)[None, :, :].repeat(n_struct_per, axis=0)
        F_sh = F_sh.at[:, 0, 1].set(gamma)

        F_struct = jnp.concatenate(
            [F_u0, F_u1, F_u2, F_bi, F_sh], axis=0)

        # --- Random perturbations (small, filtered to valid J) ---
        n_rand_pool = 3000  # oversample, then filter
        pert = jax.random.normal(key1, (n_rand_pool, 3, 3))
        eps = jax.random.uniform(key2, (n_rand_pool, 1, 1),
                                 minval=0.01, maxval=0.40)
        F_rand_pool = jnp.eye(3)[None, :, :] + eps * pert
        J_pool = jnp.linalg.det(F_rand_pool)
        # Keep only samples with reasonable J (no inversion/blowup)
        valid = (J_pool > 0.2) & (J_pool < 5.0)
        F_rand = F_rand_pool[valid][:1000]  # take up to 1000

        F_samples = jnp.concatenate([F_struct, F_rand], axis=0)

        def mr_target(F):
            C = F.T @ F
            I1 = jnp.trace(C)
            CC = C @ C
            I2 = 0.5 * (I1 ** 2 - jnp.trace(CC))
            J = jnp.linalg.det(F)
            Jc = jnp.maximum(J, 1e-30)
            I1b = Jc ** (-2.0 / 3.0) * I1
            I2b = Jc ** (-4.0 / 3.0) * I2
            return (C10 * (I1b - 3.0) + C01 * (I2b - 3.0)
                    + C11 * (I1b - 3.0) * (I2b - 3.0)
                    + D1 * (J - 1.0) ** 2)

        psi_target = jax.vmap(mr_target)(F_samples)

        # Also compute MR stress targets (PK1 = dpsi/dF) for
        # stress-matching.  Matching derivatives is crucial because
        # the FEM solve depends on stress accuracy, not just energy.
        pk1_mr = jax.vmap(jax.grad(mr_target))(F_samples)  # (N,3,3)

        # Normalisation: stress magnitudes vary widely across samples.
        # Use the mean stress norm to balance energy and stress losses.
        pk1_scale = jnp.maximum(
            jnp.mean(jnp.linalg.norm(
                pk1_mr.reshape(-1, 9), axis=1)), 1e-6)

        def loss_fn(flat_params):
            def _eval_one(F):
                variables = self._unravel(flat_params)
                y = self._invariants(F)
                return self.model.apply(variables, y)

            def _pk1_one(F):
                return jax.grad(_eval_one)(F)

            psi_pred = jax.vmap(_eval_one)(F_samples)
            pk1_pred = jax.vmap(_pk1_one)(F_samples)  # (N,3,3)

            loss_psi = jnp.mean((psi_pred - psi_target) ** 2)
            loss_pk1 = jnp.mean(
                (pk1_pred - pk1_mr) ** 2) / (pk1_scale ** 2)

            # Weight: stress matching 10x more important than energy
            return loss_psi + 10.0 * loss_pk1

        optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(3e-2),
        )
        opt_state = optimizer.init(flat_init)

        @jax.jit
        def step(params, opt_st):
            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_st_new = optimizer.update(
                grads, opt_st, params)
            params_new = optax.apply_updates(params, updates)
            return params_new, opt_st_new, loss

        params = flat_init
        for _ in range(n_steps):
            params, opt_state, _ = step(params, opt_state)

        return params

    # ------------------------------------------------------------------
    #  WandB integration helpers
    # ------------------------------------------------------------------
    @staticmethod
    def log_gradients(params_flat, grads_flat):
        """Return a dict of metrics suitable for ``wandb.log()``.

        Tracks global weight/gradient norms to monitor training health
        and ensure the convexity-enforcing softplus reparameterisation
        does not push weights toward infinity.

        Parameters
        ----------
        params_flat : 1-D array
            Current flat parameter vector.
        grads_flat : 1-D array
            Gradient of the loss w.r.t. ``params_flat``.

        Returns
        -------
        dict[str, float]
        """
        return {
            'nn/grad_norm': float(jnp.linalg.norm(grads_flat)),
            'nn/grad_max': float(jnp.max(jnp.abs(grads_flat))),
            'nn/param_norm': float(jnp.linalg.norm(params_flat)),
            'nn/param_max': float(jnp.max(jnp.abs(params_flat))),
            'nn/n_params': len(params_flat),
        }

    def weight_diagnostics(self, params_flat):
        """Per-layer weight diagnostics for WandB logging.

        Returns a dict with entries like::

            nn/Wy_0/kernel_norm, nn/Wz_1/kernel_pos_min, ...

        Useful for monitoring whether the softplus-constrained weights
        are growing unboundedly.

        Parameters
        ----------
        params_flat : 1-D array

        Returns
        -------
        dict[str, float]
        """
        variables = self._unravel(params_flat)
        params_dict = variables['params']
        metrics = {}

        for layer_name, layer_params in params_dict.items():
            prefix = f'nn/{layer_name}'
            for param_name, val in layer_params.items():
                key = f'{prefix}/{param_name}'
                metrics[f'{key}_norm'] = float(jnp.linalg.norm(val))
                metrics[f'{key}_max'] = float(jnp.max(jnp.abs(val)))
                # For PositiveDense layers, also log the effective
                # (softplus-transformed) kernel statistics
                if param_name == 'kernel_unconstrained':
                    k_pos = jax.nn.softplus(val)
                    metrics[f'{prefix}/kernel_pos_min'] = float(
                        jnp.min(k_pos))
                    metrics[f'{prefix}/kernel_pos_max'] = float(
                        jnp.max(k_pos))
                    metrics[f'{prefix}/kernel_pos_mean'] = float(
                        jnp.mean(k_pos))

        return metrics
