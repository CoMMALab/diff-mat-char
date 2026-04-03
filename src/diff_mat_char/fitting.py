#!/usr/bin/env python3
"""
Inverse FE parameter fitting for hyperelastic materials.

Implements the methodology of Schumacher et al. (2020) "Simulation-Ready
Characterization of Soft Robotic Materials" -- an inverse finite element
approach that fits hyperelastic material parameters from uniaxial test data
by simulating the full specimen (including bonded ends) with hex elements.

Uses the Schumacher Eq. (1) formulation: jointly optimises material
parameters and per-sample forces via displacement-residual objective
with adjoint gradients.

JAX-accelerated: all material derivatives via autodiff, CG solver with
Jacobi preconditioner, GPU-native computation.  Hot-path functions are
JIT-compiled and element stiffnesses are cached between forward/adjoint
solves.

Usage:
    python fit_parameters.py                 # fit both models
    python fit_parameters.py --model nh      # Neo-Hookean only
    python fit_parameters.py --model mr      # Mooney-Rivlin only
    python fit_parameters.py --n-samples 30  # fewer samples (faster)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
import time
import numpy as np
import jax
import jax.numpy as jnp
import optax
from scipy.optimize import minimize
from pathlib import Path

jax.config.update("jax_enable_x64", False)

from diff_mat_char.fem_engine import HexMesh, FEMEngine
from diff_mat_char.materials import NeoHookean, MooneyRivlin, MooneyRivlin2, NeuralMaterial


# ======================================================================
#  Data loading
# ======================================================================

def load_data(csv_path, n_samples=30):
    """Load and subsample displacement-force data.

    Returns
    -------
    d_bar : (n_samples,) displacements in mm
    f_bar : (n_samples,) forces in N
    """
    data = np.genfromtxt(csv_path, delimiter='\t', skip_header=1)
    force_raw = data[:, 1]
    disp_raw = data[:, 2]
    disp_raw = disp_raw - disp_raw[0]

    d_max = disp_raw[-1]
    d_targets = np.linspace(0.0, d_max, n_samples + 2)[1:-1]
    indices = np.array([np.argmin(np.abs(disp_raw - dt)) for dt in d_targets])

    d_bar = disp_raw[indices]
    f_bar = force_raw[indices]
    return d_bar, f_bar, disp_raw, force_raw


# ======================================================================
#  Forward solve: sequential displacement-controlled loading path
# ======================================================================

def forward_solve(engine, params, d_bar, f_bar=None, n_load_steps_first=10,
                  tol=1e-4, max_iter=30, verbose=False):
    """Solve equilibrium at each displacement level using warm-starting.

    Returns
    -------
    u_all     : list of equilibrium displacement vectors (JAX arrays)
    f_sim     : (n_samples,) simulated reaction forces (numpy)
    converged : bool
    """
    mesh = engine.mesh
    n_samples = len(d_bar)

    if f_bar is not None:
        f_penalty = 5.0 * np.max(np.abs(f_bar)) + 50.0
    else:
        f_penalty = 200.0

    order = np.argsort(d_bar)
    d_sorted = d_bar[order]

    u_all_sorted = []
    f_sim_sorted = np.zeros(n_samples)

    u_prev = jnp.zeros(mesh.n_dof)
    all_converged = True

    for idx, d in enumerate(d_sorted):
        u_init = u_prev

        if idx == 0:
            nls = n_load_steps_first
        else:
            d_prev = d_sorted[idx - 1]
            d_jump = d - d_prev
            if d_jump > 5.0 or (d_prev > 0 and d_jump / d_prev > 0.5):
                nls = max(3, int(d_jump / 2.0))
            else:
                nls = 1

        u_eq, f_react, conv = engine.solve_equilibrium_disp(
            params, applied_disp=float(d), u_init=u_init,
            tol=tol, max_iter=max_iter, n_load_steps=nls,
            verbose=verbose)

        if not conv:
            nls_retry = max(nls * 3, 15)
            if verbose:
                print(f"  Retry sample {idx} (d={d:.2f}) with {nls_retry} load steps")
            u_eq, f_react, conv = engine.solve_equilibrium_disp(
                params, applied_disp=float(d),
                u_init=jnp.zeros(mesh.n_dof),
                tol=tol, max_iter=max_iter, n_load_steps=nls_retry,
                verbose=verbose)

        if not conv:
            if verbose:
                print(f"  WARNING: sample {idx} (d={d:.2f}) did not converge")
            all_converged = False
            f_react = f_penalty

        if not np.isfinite(f_react):
            f_react = f_penalty
            all_converged = False

        u_all_sorted.append(u_eq)
        f_sim_sorted[idx] = f_react
        if conv and bool(jnp.all(jnp.isfinite(u_eq))):
            u_prev = u_eq

    inv_order = np.argsort(order)
    u_all = [u_all_sorted[inv_order[i]] for i in range(n_samples)]
    f_sim = f_sim_sorted[inv_order]

    return u_all, f_sim, all_converged



# ======================================================================
#  Coupled forward solve  (Schumacher Eq. 1 -- forces as opt. vars.)
# ======================================================================

def forward_solve_coupled(engine, params, forces, d_bar,
                          n_load_steps_first=10, tol=1e-4, max_iter=30,
                          verbose=False, u_init_all=None,
                          lightweight=False, Ke_init_all=None):
    """Force-controlled solve at each sample using the coupled interface.

    Parameters
    ----------
    forces     : (n_samples,) applied forces (optimization variables)
    d_bar      : (n_samples,) measured displacements (for warm-start ordering)
    u_init_all : list of displacement vectors from previous eval (optional).
                 When provided, these are used as initial guesses instead of
                 chaining from the previous sample, reducing Newton iterations.
    lightweight : if True, discard Ke and LU factors after each sample to save
                  memory.  Used during Hessian FD computation.

    Returns
    -------
    u_all      : list of equilibrium displacement vectors
    d_sim      : (n_samples,) simulated interface displacements
    Ke_all_list: list of element stiffness arrays at equilibrium (for adjoint)
    converged  : bool
    """
    mesh = engine.mesh
    n_samples = len(forces)

    d_penalty = float(np.max(np.abs(d_bar))) * 2.0

    # Sort by force magnitude for warm-starting
    order = np.argsort(np.abs(np.asarray(forces)))
    forces_sorted = np.asarray(forces)[order]

    u_all_sorted = [None] * n_samples
    Ke_all_sorted = [None] * n_samples
    lu_all_sorted = [None] * n_samples
    d_sim_sorted = np.zeros(n_samples)

    # Reorder cross-eval warm-start guesses into sorted order if provided
    u_init_sorted = None
    if u_init_all is not None:
        u_init_sorted = [u_init_all[order[i]] for i in range(n_samples)]

    # Reorder Ke warm-starts for quasi-Newton tangent reuse
    Ke_init_sorted = None
    if Ke_init_all is not None:
        Ke_init_sorted = [Ke_init_all[order[i]] for i in range(n_samples)]

    all_converged = True

    # Timing accumulators across all samples
    tot_elem = 0.0
    tot_xfer = 0.0
    tot_solve = 0.0
    tot_ls = 0.0
    tot_newton = 0

    # Compute load-step counts for each sorted sample
    nls_list = [n_load_steps_first]
    for idx in range(1, n_samples):
        f_jump = abs(float(forces_sorted[idx])
                     - float(forces_sorted[idx - 1]))
        if f_jump > 2.0:
            nls_list.append(max(3, int(f_jump / 1.0)))
        else:
            nls_list.append(1)

    # Per-sample wall-clock budget: generous but finite.  Eval 0
    # (sequential, 40 samples) takes ~45 s => ~1.1 s/sample average.
    # Allow 12 s per attempt before skipping the retry.
    _SAMPLE_TIMEOUT = 12.0

    def _solve_one(idx, blas_threads):
        """Solve a single sample.  Thread-safe, fast-fail on bad params."""
        from threadpoolctl import threadpool_limits
        f_i = float(forces_sorted[idx])
        u_init = (u_init_sorted[idx] if u_init_sorted is not None
                  else jnp.zeros(mesh.n_dof))
        # With cross-eval warm starts, 1 load step usually suffices.
        # Use fewer Newton iterations (8) to fail fast on bad parameters.
        # If 8 iterations aren't enough with a warm start, the params
        # are likely bad and retrying with load steps is wasteful.
        nls = 1 if u_init_sorted is not None else nls_list[idx]
        mi = min(max_iter, 8)

        with threadpool_limits(limits=blas_threads):
            u_eq, d_sim_i, conv, Ke_last, timing, lu_last = \
                engine.solve_equilibrium_coupled(
                    params, f_applied=f_i, u_init=u_init,
                    tol=tol, max_iter=mi, n_load_steps=nls,
                    verbose=False, skip_lu_cache=lightweight)

            # Retry from zero only for high-force samples (> 5 N)
            # where the warm start might be poor even with good params.
            if not conv and abs(f_i) > 5.0:
                nls_retry = min(nls_list[idx], 5)
                u_eq, d_sim_i, conv, Ke_last, timing, lu_last = \
                    engine.solve_equilibrium_coupled(
                        params, f_applied=f_i,
                        u_init=jnp.zeros(mesh.n_dof),
                        tol=tol, max_iter=mi,
                        n_load_steps=max(nls_retry, 3),
                        verbose=False, skip_lu_cache=lightweight)

        if not conv or not np.isfinite(d_sim_i):
            d_sim_i = d_penalty
            u_eq = jnp.zeros(mesh.n_dof)
            Ke_last = None
            lu_last = None
            conv = False

        return idx, u_eq, d_sim_i, conv, Ke_last, lu_last, timing

    # Use parallel execution when warm-starts are available (evals 1+)
    # Balance #workers vs BLAS threads per worker so total ≈ #cores.
    # SuperLU factorization benefits from ~4 BLAS threads.
    n_cores = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    blas_per_worker = 4
    n_workers = min(max(1, n_cores // blas_per_worker), n_samples)

    # For GPU-bound models (NN with many params), parallel workers add
    # overhead because GPU operations serialize through one device and
    # thread contention makes each iteration ~8x slower.  Use sequential.
    gpu_bound = hasattr(engine.mat, 'n_params') and engine.mat.n_params > 10
    if u_init_sorted is not None and n_workers > 1 and not gpu_bound:
        # Parallel: all samples have independent initial guesses
        n_done = 0
        n_fail = 0
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_solve_one, idx, blas_per_worker): idx
                       for idx in range(n_samples)}
            for fut in as_completed(futures):
                idx, u_eq, d_sim_i, conv, Ke_last, lu_last, timing = \
                    fut.result()
                u_all_sorted[idx] = u_eq
                if not lightweight:
                    Ke_all_sorted[idx] = Ke_last
                    lu_all_sorted[idx] = lu_last
                d_sim_sorted[idx] = d_sim_i
                n_done += 1
                if not conv:
                    all_converged = False
                    n_fail += 1
                tot_elem += timing['elem']
                tot_xfer += timing['xfer']
                tot_solve += timing['solve']
                tot_ls += timing['ls']
                tot_newton += timing['n_newton']
        if verbose and n_fail > 0:
            print(f"    ({n_fail}/{n_samples} samples failed to converge)")
    else:
        # Sequential: chain warm-starts between samples
        u_prev = jnp.zeros(mesh.n_dof)
        # For NN models with warm starts, use fast-fail settings
        has_warm = u_init_sorted is not None
        mi = min(max_iter, 8) if (gpu_bound and has_warm) else max_iter
        consec_fail = 0
        for idx in range(n_samples):
            f_i = float(forces_sorted[idx])
            u_init = u_prev if not has_warm else u_init_sorted[idx]
            # With warm starts on NN, skip load stepping (1 step)
            nls = 1 if (gpu_bound and has_warm) else nls_list[idx]

            # Quasi-Newton: reuse Ke from previous eval if available
            reuse_Ke_i = None
            if Ke_init_sorted is not None and Ke_init_sorted[idx] is not None:
                reuse_Ke_i = Ke_init_sorted[idx]

            u_eq, d_sim_i, conv, Ke_last, timing, lu_last = \
                engine.solve_equilibrium_coupled(
                    params, f_applied=f_i, u_init=u_init,
                    tol=tol, max_iter=mi, n_load_steps=nls,
                    verbose=verbose, skip_lu_cache=lightweight,
                    reuse_Ke=reuse_Ke_i)

            if not conv:
                # For NN with warm starts: minimal retry (3 steps)
                if gpu_bound and has_warm:
                    nls_retry = 3
                else:
                    nls_retry = max(nls * 3, 15)
                if verbose and not gpu_bound:
                    print(f"  Retry sample {idx} (f={f_i:.3f}) with "
                          f"{nls_retry} load steps")
                u_eq, d_sim_i, conv, Ke_last, timing, lu_last = \
                    engine.solve_equilibrium_coupled(
                        params, f_applied=f_i,
                        u_init=jnp.zeros(mesh.n_dof),
                        tol=tol, max_iter=mi, n_load_steps=nls_retry,
                        verbose=verbose, skip_lu_cache=lightweight)

            if conv:
                consec_fail = 0
            else:
                consec_fail += 1
                # 5 consecutive failures → parameters are bad, bail out
                if gpu_bound and consec_fail >= 5:
                    if verbose:
                        print(f"    (early exit: {consec_fail} consec. "
                              f"failures at sample {idx+1}/{n_samples})")
                    # Store current sample before breaking
                    u_all_sorted[idx] = (u_eq if u_eq is not None
                                         else jnp.zeros(mesh.n_dof))
                    d_sim_sorted[idx] = (d_sim_i
                                         if np.isfinite(d_sim_i)
                                         else d_penalty)
                    for j in range(idx + 1, n_samples):
                        d_sim_sorted[j] = d_penalty
                        u_all_sorted[j] = jnp.zeros(mesh.n_dof)
                    all_converged = False
                    break

            tot_elem += timing['elem']
            tot_xfer += timing['xfer']
            tot_solve += timing['solve']
            tot_ls += timing['ls']
            tot_newton += timing['n_newton']

            if not conv or not np.isfinite(d_sim_i):
                if verbose:
                    print(f"  WARNING: sample {idx} (f={f_i:.3f}) "
                          f"did not converge (d_sim={d_sim_i:.3e})")
                d_sim_i = d_penalty
                all_converged = False
                u_eq = jnp.zeros(mesh.n_dof)
                Ke_last = None
                lu_last = None

            u_all_sorted[idx] = u_eq
            if not lightweight:
                Ke_all_sorted[idx] = Ke_last
                lu_all_sorted[idx] = lu_last
            d_sim_sorted[idx] = d_sim_i
            if conv and bool(jnp.all(jnp.isfinite(u_eq))):
                u_prev = u_eq

    inv_order = np.argsort(order)
    u_all = [u_all_sorted[inv_order[i]] for i in range(n_samples)]
    Ke_all_list = [Ke_all_sorted[inv_order[i]] for i in range(n_samples)]
    lu_all_list = [lu_all_sorted[inv_order[i]] for i in range(n_samples)]
    d_sim = d_sim_sorted[inv_order]

    # Print timing breakdown
    tot_all = tot_elem + tot_xfer + tot_solve + tot_ls
    if verbose and tot_newton > 0:
        print(f"  Timing ({n_samples} samples, {tot_newton} Newton steps, "
              f"{tot_all:.1f}s total):")
        print(f"    elem stiffness (GPU) : {tot_elem:7.1f}s "
              f"({100*tot_elem/max(tot_all,1e-9):4.1f}%) "
              f"  {1000*tot_elem/tot_newton:.0f} ms/step")
        print(f"    GPU->CPU transfer    : {tot_xfer:7.1f}s "
              f"({100*tot_xfer/max(tot_all,1e-9):4.1f}%) "
              f"  {1000*tot_xfer/tot_newton:.0f} ms/step")
        print(f"    sparse solve (CPU)   : {tot_solve:7.1f}s "
              f"({100*tot_solve/max(tot_all,1e-9):4.1f}%) "
              f"  {1000*tot_solve/tot_newton:.0f} ms/step")
        print(f"    line search          : {tot_ls:7.1f}s "
              f"({100*tot_ls/max(tot_all,1e-9):4.1f}%) "
              f"  {1000*tot_ls/tot_newton:.0f} ms/step")

    return u_all, d_sim, Ke_all_list, lu_all_list, all_converged


# ======================================================================
#  Coupled gradient (adjoint, Schumacher Eq. 3-5)
# ======================================================================

def compute_gradient_coupled(engine, params, forces, d_bar, f_bar,
                             u_all, d_sim, Ke_all_list=None,
                             lu_all_list=None, w_f=1.0):
    """Gradient of Schumacher objective w.r.t. (params, forces).

    Objective:  sum_i 0.5*(d_i - d_bar_i)^2 + w_f * 0.5*(f_i - f_bar_i)^2

    Parameters
    ----------
    Ke_all_list : list of element stiffness arrays cached from the forward
                  solve.  If provided, avoids redundant recomputation.
    lu_all_list : list of SuperLU factorization objects cached from the
                  forward solve.  When provided, adjoint solves reuse the
                  factorization (back-substitution only).

    Returns
    -------
    grad_p : (n_params,) gradient w.r.t. material parameters
    grad_f : (n_samples,) gradient w.r.t. force variables
    """
    n_p = engine.mat.n_params
    n_samples = len(d_bar)
    n_free = engine.n_free

    grad_p = jnp.zeros(n_p)
    grad_f = np.zeros(n_samples)

    # Check if all samples have cached LU factors
    all_lu_cached = (lu_all_list is not None and
                     all(lu is not None for lu in lu_all_list))

    def _adjoint_solve_one(i):
        """Pure CPU adjoint back-substitution for sample i."""
        from threadpoolctl import threadpool_limits
        disp_residual = float(d_sim[i] - d_bar[i])
        rhs = np.zeros(engine.n_coupled)
        rhs[n_free] = -disp_residual
        with threadpool_limits(limits=1):
            lam_np = lu_all_list[i].solve(rhs)
        return i, lam_np

    if all_lu_cached:
        # Parallel adjoint solves (CPU back-sub only, releases GIL)
        n_workers = min(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')),
                        n_samples)
        lam_all = [None] * n_samples
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for i, lam_np in pool.map(
                    lambda i: _adjoint_solve_one(i), range(n_samples)):
                lam_all[i] = jnp.array(lam_np)

        # Batched GPU param Jacobian computation (all samples at once)
        use_batched = (hasattr(engine, 'global_force_param_deriv_coupled_batched')
                       and n_p > 10)
        if use_batched:
            dfint_dp_list = engine.global_force_param_deriv_coupled_batched(
                u_all, params)
            for i in range(n_samples):
                force_residual = float(forces[i]) - f_bar[i]
                lam = lam_all[i]
                grad_p = grad_p + lam @ dfint_dp_list[i]
                grad_f[i] = w_f * force_residual - float(lam[n_free])
        else:
            # Sequential GPU work: param Jacobians + accumulation
            for i in range(n_samples):
                force_residual = float(forces[i]) - f_bar[i]
                lam = lam_all[i]
                dfint_dp_coupled = engine.global_force_param_deriv_coupled(
                    u_all[i], params)
                grad_p = grad_p + lam @ dfint_dp_coupled
                grad_f[i] = w_f * force_residual - float(lam[n_free])
    else:
        # Sequential fallback
        for i in range(n_samples):
            disp_residual = d_sim[i] - d_bar[i]
            force_residual = float(forces[i]) - f_bar[i]

            u = u_all[i]
            if u is None:
                u = jnp.zeros(engine.mesh.n_dof)

            lu_cached = None
            if lu_all_list is not None and lu_all_list[i] is not None:
                lu_cached = lu_all_list[i]

            Ke_all = None
            if lu_cached is None:
                if Ke_all_list is not None and Ke_all_list[i] is not None:
                    Ke_all = Ke_all_list[i]
                else:
                    _, Ke_all = engine._force_and_element_stiffnesses(
                        u, params)

            adjoint_rhs = jnp.zeros(engine.n_coupled)
            adjoint_rhs = adjoint_rhs.at[n_free].set(-disp_residual)

            lam, info = engine._direct_solve_coupled(
                Ke_all, adjoint_rhs, lu_cached=lu_cached)

            dfint_dp_coupled = engine.global_force_param_deriv_coupled(
                u, params)
            grad_p = grad_p + lam @ dfint_dp_coupled
            grad_f[i] = w_f * force_residual - float(lam[n_free])

    return grad_p, grad_f


# ======================================================================
#  Schumacher objective + gradient wrapper
# ======================================================================

class FittingProblemSchumacher:
    """Wraps the Schumacher Eq. (1) formulation for scipy.optimize.

    Optimisation variables:  y = (p_1, ..., p_np, f_1, ..., f_N)
    Objective:  g = sum_i 0.5*(d_i - d_bar_i)^2 + w_f * 0.5*(f_i - f_bar_i)^2
    """

    def __init__(self, engine, d_bar, f_bar, w_f=1.0, verbose=False,
                 wandb_run=None, eval_offset=0):
        self.engine = engine
        self.d_bar = d_bar
        self.f_bar = f_bar
        self.w_f = w_f
        self.verbose = verbose
        self.wandb_run = wandb_run  # If set, log metrics to WandB each eval
        self.n_eval = 0
        self._eval_offset = eval_offset  # For WandB step monotonicity
        self.history = []
        self.n_p = engine.mat.n_params
        self.n_samples = len(d_bar)

        self._u_cache = None
        self._d_sim_cache = None
        self._Ke_cache = None
        self._lu_cache = None
        self._y_cache = None
        self._u_prev_all = None   # Cross-eval warm-start: previous eval's u_all
        self._Ke_prev_all = None  # Cross-eval warm-start: previous eval's Ke
        self._lightweight = False  # When True, skip LU/Ke caching (saves memory)

    def _unpack(self, y):
        """Split y into (params, forces)."""
        y = np.asarray(y)
        return jnp.array(y[:self.n_p]), y[self.n_p:]

    def _solve(self, y):
        """Solve forward problem (with caching)."""
        y_list = [float(v) for v in y]
        if (self._y_cache is not None and
                np.allclose(y_list, self._y_cache, rtol=1e-12)):
            return (self._u_cache, self._d_sim_cache,
                    self._Ke_cache, self._lu_cache)

        params, forces = self._unpack(y)
        t0 = time.time()
        # Suppress per-Newton-step output for high-dimensional models
        # (NN weights); the per-eval summary line is sufficient.
        fem_verbose = self.verbose and self.n_p <= 10
        if self.verbose and not fem_verbose:
            dp = float(np.linalg.norm(
                np.array(params) - np.array(
                    self.history[-1]['params']
                    if self.history else params)))
            print(f"  Solving eval {self.n_eval} "
                  f"(|dp|={dp:.4f})...", end='', flush=True)
        u_all, d_sim, Ke_all_list, lu_all_list, conv = \
            forward_solve_coupled(
                self.engine, params, forces, self.d_bar,
                n_load_steps_first=10, tol=1e-4, max_iter=30,
                verbose=fem_verbose, u_init_all=self._u_prev_all,
                lightweight=self._lightweight,
                Ke_init_all=self._Ke_prev_all)
        t1 = time.time()

        self._u_cache = u_all
        self._d_sim_cache = d_sim
        self._Ke_cache = Ke_all_list
        self._lu_cache = lu_all_list
        self._y_cache = y_list
        self._u_prev_all = u_all   # Store for cross-eval warm-start
        self._Ke_prev_all = Ke_all_list  # For quasi-Newton tangent reuse

        if self.verbose:
            obj_d = 0.5 * np.sum((d_sim - self.d_bar)**2)
            obj_f = self.w_f * 0.5 * np.sum((forces - self.f_bar)**2)
            if not fem_verbose:
                print(f" {t1-t0:.1f}s, conv={conv}")
            print(f"  Eval {self.n_eval}: obj_d={obj_d:.4f}, "
                  f"obj_f={obj_f:.4f}, solve_time={t1-t0:.1f}s, "
                  f"conv={conv}")

        return u_all, d_sim, Ke_all_list, lu_all_list

    # Threshold above which we consider the objective "blown up" and
    # return a penalty with zero gradient so L-BFGS-B backs off.
    OBJ_PENALTY_THRESHOLD = 1e12

    def objective_and_gradient(self, y):
        y = np.asarray(y)
        params, forces = self._unpack(y)
        u_all, d_sim, Ke_all_list, lu_all_list = self._solve(y)

        # Objective
        obj_d = 0.5 * np.sum((d_sim - self.d_bar)**2)
        obj_f = self.w_f * 0.5 * np.sum((forces - self.f_bar)**2)
        obj = obj_d + obj_f

        rmse_d = np.sqrt(np.mean((d_sim - self.d_bar)**2))
        rmse_f = np.sqrt(np.mean((forces - self.f_bar)**2))

        # If the objective is unreasonably large (forward solve blew up or
        # params are very bad), return a clamped penalty with zero gradient.
        # This lets L-BFGS-B retreat along its line search quickly rather
        # than spending 5+ minutes computing an adjoint gradient that won't
        # be useful anyway.
        n_vars = self.n_p + self.n_samples
        best_obj = min((h['obj'] for h in self.history), default=1e30)
        obj_too_large = (not np.isfinite(obj)
                         or obj > self.OBJ_PENALTY_THRESHOLD
                         or (best_obj < 1e10 and obj > 20.0 * best_obj))
        if obj_too_large:
            if self.verbose:
                print(f"  ** Penalty: obj={obj:.2e} too large, "
                      f"returning {self.OBJ_PENALTY_THRESHOLD:.0e} "
                      f"with zero gradient")
            self.n_eval += 1
            self.history.append({
                'eval':       self.n_eval,
                'wall_time':  time.time(),
                'params':     np.array(params).copy(),
                'forces':     np.array(forces).copy(),
                'd_sim':      np.array(d_sim).copy(),
                'obj':        self.OBJ_PENALTY_THRESHOLD,
                'obj_d':      obj_d,
                'obj_f':      obj_f,
                'rmse_d':     rmse_d,
                'rmse_f':     rmse_f,
                'grad_norm':  float('nan'),
                'grad_p':     np.zeros(self.n_p),
                'grad_f':     np.zeros(self.n_samples),
                'converged':  False,
            })
            if self.wandb_run is not None:
                import wandb
                wandb.log({
                    'opt/eval': self.n_eval,
                    'opt/objective': float(self.OBJ_PENALTY_THRESHOLD),
                    'opt/obj_disp': obj_d,
                    'opt/obj_force': obj_f,
                    'opt/rmse_d': rmse_d,
                    'opt/rmse_f': rmse_f,
                    'opt/penalty': True,
                }, step=self.n_eval + self._eval_offset)
            return float(self.OBJ_PENALTY_THRESHOLD), np.zeros(n_vars)

        # Gradient (reuse cached LU factors + element stiffnesses)
        grad_p, grad_f = compute_gradient_coupled(
            self.engine, params, forces, self.d_bar, self.f_bar,
            u_all, d_sim, Ke_all_list, lu_all_list, self.w_f)

        grad = np.concatenate([np.array(grad_p), grad_f])

        # If gradient contains nan (e.g. adjoint failed), return zero
        if not np.all(np.isfinite(grad)):
            if self.verbose:
                print(f"  ** Gradient contains nan/inf, "
                      f"returning zero gradient")
            grad = np.zeros(n_vars)

        grad_norm = float(np.linalg.norm(grad))

        self.n_eval += 1
        self.history.append({
            'eval':       self.n_eval,
            'wall_time':  time.time(),
            'params':     np.array(params).copy(),
            'forces':     np.array(forces).copy(),
            'd_sim':      np.array(d_sim).copy(),
            'obj':        obj,
            'obj_d':      obj_d,
            'obj_f':      obj_f,
            'rmse_d':     rmse_d,
            'rmse_f':     rmse_f,
            'grad_norm':  grad_norm,
            'grad_p':     np.array(grad_p).copy(),
            'grad_f':     grad_f.copy(),
            'converged':  True,
        })
        if self.verbose:
            if self.n_p <= 10:
                pnames = self.engine.mat.param_names
                pstr = ', '.join(f'{n}={v:.6f}' for n, v in
                                 zip(pnames, np.array(params)))
                print(f"  [{self.n_eval}] {pstr} | obj={obj:.6f} "
                      f"(d:{obj_d:.4f} f:{obj_f:.4f}) | "
                      f"RMSE_d={rmse_d:.4f} mm | RMSE_f={rmse_f:.4f} N | "
                      f"|grad|={grad_norm:.4e}")
            else:
                pnorm = float(np.linalg.norm(params))
                print(f"  [{self.n_eval}] obj={obj:.6f} "
                      f"(d:{obj_d:.4f} f:{obj_f:.4f}) | "
                      f"RMSE_d={rmse_d:.4f} mm | RMSE_f={rmse_f:.4f} N | "
                      f"|grad|={grad_norm:.4e} | |w|={pnorm:.4f}")

        # --- WandB logging ---
        if self.wandb_run is not None:
            self._log_wandb(params, grad_p, forces, d_sim,
                            obj, obj_d, obj_f, rmse_d, rmse_f,
                            grad_norm)

        return float(obj), grad

    # ------------------------------------------------------------------
    #  WandB logging helper
    # ------------------------------------------------------------------
    _WANDB_PLOT_EVERY = 5   # generate plots every N evals
    _wandb_psi_fn = None    # cached JIT-compiled psi evaluator

    def _get_wandb_psi_fn(self):
        """Return a JIT-compiled function for psi over uniaxial stretches.

        Compiled once and reused, avoiding repeated JAX retracing that
        caused multi-minute stalls on the first eval.
        """
        if self._wandb_psi_fn is not None:
            return self._wandb_psi_fn

        mat = self.engine.mat
        if not hasattr(mat, '_psi_single'):
            return None

        # Build static uniaxial F array once
        lam = np.linspace(1.0, 1.5, 50)
        F_uni = np.zeros((len(lam), 3, 3))
        for i, l in enumerate(lam):
            s = 1.0 / np.sqrt(l)
            F_uni[i] = np.diag([l, s, s])
        self._wandb_lam = lam
        self._wandb_F_uni = jnp.array(F_uni)

        # Single JIT-compiled function: returns (psi_vals, P11_vals)
        @jax.jit
        def _eval_constitutive(params_flat):
            psi = jax.vmap(
                lambda f: mat._psi_single(f, params_flat)
            )(self._wandb_F_uni)
            pk1 = jax.vmap(
                lambda f: jax.grad(mat._psi_single)(f, params_flat)
            )(self._wandb_F_uni)
            return psi, pk1[:, 0, 0]

        # Warm up (compile) now so it doesn't block later
        dummy = jnp.array(np.zeros(self.n_p))
        _ = _eval_constitutive(dummy)

        self._wandb_psi_fn = _eval_constitutive
        return self._wandb_psi_fn

    def _log_wandb(self, params, grad_p, forces, d_sim,
                   obj, obj_d, obj_f, rmse_d, rmse_f, grad_norm):
        """Log scalar metrics + periodic plots to WandB."""
        import wandb

        mat = self.engine.mat
        t0 = time.time()

        # --- Scalar metrics (every eval) ---
        log_dict = {
            'opt/objective': obj,
            'opt/obj_disp': obj_d,
            'opt/obj_force': obj_f,
            'opt/rmse_d': rmse_d,
            'opt/rmse_f': rmse_f,
            'opt/grad_norm': grad_norm,
            'opt/param_norm': float(np.linalg.norm(params)),
        }
        if hasattr(mat, 'log_gradients'):
            params_jax = jnp.array(params)
            grads_jax = jnp.array(grad_p)
            log_dict.update(mat.log_gradients(params_jax, grads_jax))
        if hasattr(mat, 'weight_diagnostics'):
            params_jax = jnp.array(params)
            log_dict.update(mat.weight_diagnostics(params_jax))

        # --- Plots (every N evals) ---
        do_plots = (self.n_eval == 1 or
                    self.n_eval % self._WANDB_PLOT_EVERY == 0)
        if do_plots:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            # 1) Force-displacement curve
            fig_fd, ax_fd = plt.subplots(figsize=(7, 4))
            ax_fd.plot(self.d_bar, self.f_bar, 'ko-', ms=4, lw=1,
                       label='Experiment')
            ax_fd.plot(d_sim, forces, 'rs-', ms=4, lw=1,
                       label='Model (opt forces)')
            ax_fd.set_xlabel('Displacement [mm]')
            ax_fd.set_ylabel('Force [N]')
            ax_fd.set_title(f'Force-Displacement  (eval {self.n_eval})')
            ax_fd.legend()
            ax_fd.grid(True, alpha=0.3)
            fig_fd.tight_layout()
            log_dict['plots/force_displacement'] = wandb.Image(fig_fd)
            plt.close(fig_fd)

            # 2) Per-sample displacement residual
            residuals = np.array(d_sim) - np.array(self.d_bar)
            fig_res, ax_res = plt.subplots(figsize=(7, 3))
            colours = ['#2196F3' if r >= 0 else '#F44336'
                       for r in residuals]
            ax_res.bar(range(len(residuals)), residuals, color=colours,
                       alpha=0.8)
            ax_res.axhline(0, color='k', lw=0.5)
            ax_res.set_xlabel('Sample index')
            ax_res.set_ylabel('d_sim - d_bar [mm]')
            ax_res.set_title(f'Displacement Residuals  '
                             f'(RMSE={rmse_d:.3f} mm)')
            ax_res.grid(True, alpha=0.3, axis='y')
            fig_res.tight_layout()
            log_dict['plots/disp_residuals'] = wandb.Image(fig_res)
            plt.close(fig_res)

            # 3) Uniaxial constitutive response
            try:
                eval_fn = self._get_wandb_psi_fn()
                if eval_fn is not None:
                    params_jax = jnp.array(params)
                    psi_vals, P11 = eval_fn(params_jax)
                    psi_vals = np.array(psi_vals)
                    P11 = np.array(P11)
                    lam = self._wandb_lam

                    fig_mat, axes = plt.subplots(1, 2, figsize=(10, 4))
                    axes[0].plot(lam, psi_vals, 'b-', lw=2)
                    axes[0].set_xlabel('Stretch  λ')
                    axes[0].set_ylabel('Ψ  [energy density]')
                    axes[0].set_title('Strain Energy')
                    axes[0].grid(True, alpha=0.3)
                    axes[1].plot(lam, P11, 'r-', lw=2)
                    axes[1].set_xlabel('Stretch  λ')
                    axes[1].set_ylabel('P₁₁  [stress]')
                    axes[1].set_title('Uniaxial PK1 Stress')
                    axes[1].grid(True, alpha=0.3)
                    fig_mat.suptitle(
                        f'Constitutive Response  (eval {self.n_eval})',
                        fontsize=12)
                    fig_mat.tight_layout()
                    log_dict['plots/constitutive'] = wandb.Image(fig_mat)
                    plt.close(fig_mat)
            except Exception as e:
                if self.verbose:
                    print(f"  WandB constitutive plot warning: {e}")

        wandb.log(log_dict, step=self.n_eval + self._eval_offset)
        t_log = time.time() - t0
        if self.verbose and t_log > 3.0:
            print(f"  (wandb log: {t_log:.1f}s)", flush=True)



# ======================================================================
#  Stability info printing  (Table I)
# ======================================================================

def _print_stability_info(material, params):
    """Print Table-I-style stability summary after fitting."""
    if not hasattr(material, 'stability_info'):
        return
    info = material.stability_info(params)
    print(f"\n--- Stability (Table I) ---")
    print(f"  Model: {info['model']}")
    print(f"  Simulation parameters:")
    for k, v in info['sim_params'].items():
        if isinstance(v, (int, float)):
            print(f"    {k} = {v:.6f}")
        else:
            print(f"    {k} = {v}")
    print(f"  nu = {info['nu']}")
    print(f"  Bounds:")
    for k, v in info['bounds'].items():
        print(f"    {k}: {v}")
    if info['reparameterisation']:
        print(f"  Reparameterisation:")
        for k, v in info['reparameterisation'].items():
            print(f"    {k} = {v}")
    if info['warnings']:
        for w in info['warnings']:
            print(f"  WARNING: {w}")


# ======================================================================
#  Uncertainty Quantification  (Laplace approximation)
# ======================================================================

def _gradient_at(problem, y):
    """Evaluate the gradient at y without mutating problem state.

    Returns (obj, grad) where grad is shape (n_vars,).
    """
    import gc
    # Save state
    n_eval_bak = problem.n_eval
    hist_len_bak = len(problem.history)
    verbose_bak = problem.verbose
    y_cache_bak = problem._y_cache
    lightweight_bak = problem._lightweight

    problem.verbose = False
    problem._y_cache = None          # force fresh solve
    problem._lightweight = True      # skip LU/Ke caching to save memory
    obj, grad = problem.objective_and_gradient(y)

    # Restore state (remove the history entry we just added)
    problem.n_eval = n_eval_bak
    del problem.history[hist_len_bak:]
    problem.verbose = verbose_bak
    problem._y_cache = y_cache_bak
    problem._lightweight = lightweight_bak

    # Free any remaining caches
    problem._lu_cache = None
    problem._Ke_cache = None
    problem._u_cache = None
    problem._d_sim_cache = None
    gc.collect()

    return obj, grad


def _f_sim_at(engine, params, d_bar, f_bar):
    """Evaluate displacement-controlled f_sim for a given parameter vector.

    Returns (n_samples,) force array, or None on failure.
    """
    try:
        _, f_sim, conv = forward_solve(
            engine, jnp.array(params), d_bar, f_bar=f_bar, verbose=False)
        if conv:
            return np.asarray(f_sim)
    except Exception:
        pass
    return None


def compute_full_hessian(problem, y_opt, eps_rel=1e-5, eps_abs=1e-7,
                         verbose=True):
    """Compute the full Hessian of the objective via central finite
    differences of the analytical (adjoint) gradient.

    H_ij ≈ (grad_j(y + eps*e_i) - grad_j(y - eps*e_i)) / (2*eps)

    Additionally, for the material-parameter columns (i < n_p), compute
    the Jacobian of the displacement-controlled f_sim curve w.r.t.
    material parameters:  J_fsim[j, i] = df_sim_j / dp_i.
    This is used for uncertainty bands on the force-displacement plot.

    Parameters
    ----------
    problem : FittingProblemSchumacher  (has .objective_and_gradient)
    y_opt   : (n_vars,) optimum
    eps_rel : relative perturbation size (fraction of |y_i|)
    eps_abs : absolute perturbation floor
    verbose : print progress

    Returns
    -------
    H           : (n_vars, n_vars) symmetric Hessian matrix
    f_sim_jac   : (n_samples, n_params) Jacobian df_sim/dp, or None
    """
    y_opt = np.asarray(y_opt, dtype=np.float64)
    n = len(y_opt)
    n_p = problem.n_p
    n_s = problem.n_samples
    H = np.zeros((n, n))

    # Jacobian of f_sim w.r.t. material parameters
    f_sim_jac = np.zeros((n_s, n_p))
    jac_ok = True

    engine = problem.engine
    d_bar = problem.d_bar
    f_bar = problem.f_bar

    if verbose:
        print(f"\n{'='*60}")
        print(f"Computing full Hessian ({n}x{n}) via central FD of gradient")
        print(f"  {2*n} gradient evaluations required")
        print(f"  Also computing f_sim Jacobian ({n_s}x{n_p}) for UQ bands")
        print(f"{'='*60}")

    t0 = time.time()
    for i in range(n):
        eps_i = max(eps_rel * abs(y_opt[i]), eps_abs)

        y_plus = y_opt.copy()
        y_plus[i] += eps_i
        _, grad_plus = _gradient_at(problem, y_plus)

        y_minus = y_opt.copy()
        y_minus[i] -= eps_i
        _, grad_minus = _gradient_at(problem, y_minus)

        H[i, :] = (grad_plus - grad_minus) / (2.0 * eps_i)

        # For material param columns, also compute f_sim Jacobian
        if i < n_p:
            p_plus = y_plus[:n_p]
            p_minus = y_minus[:n_p]
            f_plus = _f_sim_at(engine, p_plus, d_bar, f_bar)
            f_minus = _f_sim_at(engine, p_minus, d_bar, f_bar)
            if f_plus is not None and f_minus is not None:
                f_sim_jac[:, i] = (f_plus - f_minus) / (2.0 * eps_i)
            else:
                jac_ok = False
                if verbose:
                    print(f"    WARNING: f_sim Jacobian col {i} failed")

        if verbose:
            elapsed = time.time() - t0
            tag = " (+ f_sim Jac)" if i < n_p else ""
            print(f"  Hessian col {i+1}/{n}  "
                  f"(eps={eps_i:.2e}, elapsed={elapsed:.0f}s){tag}")

    # Symmetrise (FD gives slightly asymmetric results)
    H = 0.5 * (H + H.T)

    if verbose:
        print(f"  Hessian computed in {time.time()-t0:.1f}s")
        eigs = np.linalg.eigvalsh(H)
        print(f"  Eigenvalue range: [{eigs[0]:.4e}, {eigs[-1]:.4e}]")
        n_neg = np.sum(eigs < 0)
        if n_neg > 0:
            print(f"  WARNING: {n_neg} negative eigenvalue(s) — "
                  f"optimum may not be a strict minimum")

    return H, (f_sim_jac if jac_ok else None)


def compute_parameter_uncertainty(H_full, n_params, param_names=None,
                                  verbose=True):
    """Extract parameter uncertainty from the full Hessian via the
    Schur complement.

    Given the joint Hessian partitioned as:

        H = [ H_pp  H_pf ]    p = material params
            [ H_fp  H_ff ]    f = force variables

    the marginal Hessian for params is:

        H_marg = H_pp - H_pf @ H_ff^{-1} @ H_fp

    and the parameter covariance is:

        Sigma_p = H_marg^{-1}

    Parameters
    ----------
    H_full    : (n_vars, n_vars) full Hessian
    n_params  : number of material parameters
    param_names : list of parameter names (for printing)

    Returns
    -------
    uq : dict with keys:
        'cov'         : (n_p, n_p) covariance matrix
        'std'         : (n_p,) standard deviations
        'ci95'        : (n_p, 2) 95% confidence intervals (lower, upper)
        'corr'        : (n_p, n_p) correlation matrix
        'H_full'      : full Hessian
        'H_marginal'  : marginal Hessian for params
    """
    n_p = n_params
    n_f = H_full.shape[0] - n_p

    H_pp = H_full[:n_p, :n_p]
    H_pf = H_full[:n_p, n_p:]
    H_fp = H_full[n_p:, :n_p]
    H_ff = H_full[n_p:, n_p:]

    # Schur complement: marginal Hessian for parameters
    try:
        H_ff_inv = np.linalg.inv(H_ff)
        H_marg = H_pp - H_pf @ H_ff_inv @ H_fp
    except np.linalg.LinAlgError:
        if verbose:
            print("  WARNING: H_ff is singular; using pseudo-inverse")
        H_ff_inv = np.linalg.pinv(H_ff)
        H_marg = H_pp - H_pf @ H_ff_inv @ H_fp

    # Covariance = inverse of marginal Hessian
    try:
        cov = np.linalg.inv(H_marg)
    except np.linalg.LinAlgError:
        if verbose:
            print("  WARNING: marginal Hessian is singular; "
                  "using pseudo-inverse for covariance")
        cov = np.linalg.pinv(H_marg)

    # Ensure positive variances (numerical noise can give tiny negatives)
    variances = np.diag(cov).copy()
    variances = np.maximum(variances, 0.0)
    std = np.sqrt(variances)

    # Correlation matrix
    with np.errstate(divide='ignore', invalid='ignore'):
        d_inv = np.where(std > 0, 1.0 / std, 0.0)
    corr = cov * np.outer(d_inv, d_inv)
    np.fill_diagonal(corr, 1.0)

    if verbose and param_names is not None:
        print(f"\n--- Uncertainty (Laplace approximation, 95% CI) ---")
        for i, name in enumerate(param_names):
            print(f"  {name} : std = {std[i]:.6f},  "
                  f"95% CI = [{-1.96*std[i]:+.6f}, {+1.96*std[i]:+.6f}]")
        print(f"\n  Correlation matrix:")
        header = "        " + "  ".join(f"{n:>10s}" for n in param_names)
        print(header)
        for i, name in enumerate(param_names):
            row = f"  {name:>6s}" + "  ".join(
                f"{corr[i,j]:10.4f}" for j in range(n_p))
            print(row)

    return {
        'cov':        cov,
        'std':        std,
        'ci95_half':  1.96 * std,
        'corr':       corr,
        'H_full':     H_full,
        'H_marginal': H_marg,
    }


# ======================================================================
#  Run fitting: Schumacher mode  (Eq. 1 -- forces as opt. vars.)
# ======================================================================

def fit_model_schumacher(material, d_bar, f_bar, mesh, x0=None,
                         w_f=1.0, maxiter=50, verbose=True,
                         compute_uq=False, wandb_run=None):
    """Fit material parameters using the Schumacher Eq. (1) objective.

    Optimises material parameters *and* per-sample forces jointly.
    Displacement residuals are the primary fitting term; force residuals
    are weighted by w_f.

    Parameters
    ----------
    compute_uq : bool
        If True, compute uncertainty quantification (Laplace approximation)
        after optimisation by evaluating the full Hessian at the optimum.

    Returns
    -------
    result : dict with 'params', 'forces', 'rmse_d', 'rmse_f', etc.
             If compute_uq=True, also includes 'uq' key.
    """
    engine = FEMEngine(mesh, material)
    print(f"Using JAX FEM engine (Schumacher mode) on {jax.devices()}")

    problem = FittingProblemSchumacher(engine, d_bar, f_bar,
                                      w_f=w_f, verbose=verbose,
                                      wandb_run=wandb_run)
    # Pre-compile the WandB constitutive plot evaluator so the JIT cost
    # is paid once at setup rather than stalling the first logged eval.
    if wandb_run is not None and hasattr(material, '_psi_single'):
        t_jit = time.time()
        problem._get_wandb_psi_fn()
        print(f"  WandB constitutive JIT compile: "
              f"{time.time() - t_jit:.1f}s")
        # Warm up matplotlib (font discovery can stall on NFS)
        t_mpl = time.time()
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        plt.close(fig)
        print(f"  Matplotlib warm-up: {time.time() - t_mpl:.1f}s")

    n_p = material.n_params
    n_s = len(d_bar)

    # Material parameter initial guess
    if x0 is None:
        if isinstance(material, NeuralMaterial):
            # Use the calibrated ICNN weights as starting point
            x0_p = list(np.asarray(material.init_params))
        elif isinstance(material, NeoHookean):
            E_est = np.max(f_bar) / (np.max(d_bar) / 60.0 * 40.0)
            x0_p = [E_est]
        else:
            E_est = np.max(f_bar) / (np.max(d_bar) / 60.0 * 40.0)
            mu_est = E_est / (2.0 * (1.0 + material.nu))
            x0_p = [mu_est * 0.35, mu_est * 0.55, mu_est * 0.15]
    else:
        x0_p = list(x0)

    # Force initial guess: measured forces
    x0_f = list(f_bar)
    y0 = np.array(x0_p + x0_f, dtype=np.float64)

    # Bounds: material bounds + unbounded forces
    mat_bounds = list(zip(material.param_lower, material.param_upper))
    force_bounds = [(None, None)] * n_s
    bounds = mat_bounds + force_bounds

    print(f"\n{'='*60}")
    print(f"Fitting {material.__class__.__name__} [Schumacher Eq. (1)]")
    if n_p <= 10:
        print(f"  (params: {material.param_names})")
        print(f"  Material guess: {x0_p}")
        print(f"  Material bounds: {mat_bounds}")
    else:
        print(f"  ({n_p} learnable weights)")
    print(f"  nu = {material.nu},  w_f = {w_f}")
    print(f"  N samples: {n_s}  ({n_p} params + {n_s} forces "
          f"= {n_p + n_s} opt. vars.)")
    print(f"{'='*60}")

    t_start = time.time()
    result = minimize(
        problem.objective_and_gradient,
        y0,
        method='L-BFGS-B',
        jac=True,
        bounds=bounds,
        options={
            'maxiter': maxiter,
            'ftol': 1e-8,
            'gtol': 1e-6,
        },
    )
    t_total = time.time() - t_start

    opt_params = result.x[:n_p]
    opt_forces = result.x[n_p:]

    # Final evaluation for d_sim
    u_all, d_sim, _, _ = problem._solve(result.x)

    rmse_d = np.sqrt(np.mean((d_sim - d_bar)**2))
    rmse_f = np.sqrt(np.mean((opt_forces - f_bar)**2))

    # Also do a displacement-controlled eval to get f_sim for plotting
    jax_params = jnp.array(opt_params)
    _, f_sim_dirichlet, _ = forward_solve(
        engine, jax_params, d_bar, f_bar=f_bar, verbose=False)

    print(f"\n--- Result (Schumacher) ---")
    if n_p <= 10:
        pnames = material.param_names
        for n, v in zip(pnames, opt_params):
            print(f"  {n} = {v:.6f}")
    else:
        print(f"  {n_p} params, |w| = {np.linalg.norm(opt_params):.6f}")
    print(f"  RMSE_d = {rmse_d:.4f} mm")
    print(f"  RMSE_f = {rmse_f:.4f} N")
    print(f"  RMSE_f_sim = "
          f"{np.sqrt(np.mean((f_sim_dirichlet - f_bar)**2)):.4f} N")
    print(f"  max |f_opt - f_bar| = {np.max(np.abs(opt_forces - f_bar)):.4f} N")
    print(f"  Iterations: {result.nit}")
    print(f"  Total time: {t_total:.1f}s")
    print(f"  Success: {result.success}")
    if not result.success:
        print(f"  Message: {result.message}")

    _print_stability_info(material, opt_params)

    # --- Uncertainty Quantification (Laplace approximation) ---
    uq = None
    if compute_uq and result.success:
        H, f_sim_jac = compute_full_hessian(
            problem, result.x, verbose=verbose)
        uq = compute_parameter_uncertainty(
            H, n_p, param_names=material.param_names, verbose=verbose)
        uq['f_sim_jac'] = f_sim_jac  # (n_samples, n_params) or None

        # Print results with the fitted values
        if verbose:
            print(f"\n--- Parameters with uncertainty ---")
            for i, name in enumerate(material.param_names):
                ci = uq['ci95_half'][i]
                print(f"  {name} = {opt_params[i]:.6f} "
                      f"+/- {ci:.6f}  (95% CI)")
    elif compute_uq and not result.success:
        print("\n  Skipping UQ: optimisation did not converge.")

    t_total_with_uq = time.time() - t_start

    return {
        'params': opt_params,
        'forces': opt_forces,
        'd_sim': d_sim,
        'f_sim': f_sim_dirichlet,
        'rmse': np.sqrt(np.mean((f_sim_dirichlet - f_bar)**2)),
        'rmse_d': rmse_d,
        'rmse_f': rmse_f,
        'd_bar': d_bar,
        'f_bar': f_bar,
        'history': problem.history,
        'model_name': material.__class__.__name__,
        'param_names': material.param_names,
        'nu': material.nu,
        'w_f': w_f,
        'total_time': t_total,
        'total_time_with_uq': t_total_with_uq,
        'scipy_result': result,
        'mode': 'schumacher',
        'uq': uq,
    }


# Backward-compatible alias
fit_model = fit_model_schumacher



# ======================================================================
#  Adam-based fitting for NeuralMaterial (first-order, no line search)
# ======================================================================

def fit_model_adam(material, d_bar, f_bar, mesh, x0=None,
                   w_f=1.0, maxiter=200, verbose=True,
                   wandb_run=None, lr=1e-3, lr_schedule='cosine',
                   grad_clip=1.0, warmup_steps=5,
                   eval_offset=0):
    """Fit NeuralMaterial using Adam optimizer (no line search).

    Unlike L-BFGS-B, Adam takes exactly one gradient step per evaluation,
    avoiding wasted penalty evaluations from line search overshoot.  The
    force variables are updated jointly via Adam (same flat vector).

    Parameters
    ----------
    lr : float
        Peak learning rate for material parameters.
    lr_schedule : str
        'cosine' for warm-up + cosine decay, 'constant' for fixed lr.
    grad_clip : float
        Global gradient norm clip.
    warmup_steps : int
        Number of linear warm-up steps before peak lr.
    """
    engine = FEMEngine(mesh, material)
    print(f"Using JAX FEM engine (Adam mode) on {jax.devices()}")

    problem = FittingProblemSchumacher(engine, d_bar, f_bar,
                                      w_f=w_f, verbose=verbose,
                                      wandb_run=wandb_run,
                                      eval_offset=eval_offset)

    # Pre-compile WandB constitutive evaluator
    if wandb_run is not None and hasattr(material, '_psi_single'):
        t_jit = time.time()
        problem._get_wandb_psi_fn()
        print(f"  WandB constitutive JIT compile: "
              f"{time.time() - t_jit:.1f}s")
        t_mpl = time.time()
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        plt.close(fig)
        print(f"  Matplotlib warm-up: {time.time() - t_mpl:.1f}s")

    n_p = material.n_params
    n_s = len(d_bar)

    # Initial guess
    if x0 is None:
        if isinstance(material, NeuralMaterial):
            x0_p = list(np.asarray(material.init_params))
        else:
            E_est = np.max(f_bar) / (np.max(d_bar) / 60.0 * 40.0)
            x0_p = [E_est]
    else:
        x0_p = list(x0)

    x0_f = list(f_bar)
    y = np.array(x0_p + x0_f, dtype=np.float64)

    # Bounds for clipping (material params only)
    p_lo = np.array(material.param_lower)
    p_up = np.array(material.param_upper)

    # Build Optax optimizer with lr schedule
    def _make_schedule(peak_lr, schedule_name, n_steps):
        """Create an optax schedule from name and peak lr."""
        if schedule_name == 'cosine':
            return optax.warmup_cosine_decay_schedule(
                init_value=peak_lr * 0.01,
                peak_value=peak_lr,
                warmup_steps=warmup_steps,
                decay_steps=n_steps,
                end_value=peak_lr * 0.01,
            )
        elif schedule_name == 'trapezoidal':
            # Warmup -> constant (70%) -> linear decay (30%)
            const_end = max(warmup_steps + 1,
                            int(n_steps * 0.7))
            decay_len = max(1, n_steps - const_end)
            return optax.join_schedules([
                optax.linear_schedule(
                    peak_lr * 0.01, peak_lr, warmup_steps),
                optax.constant_schedule(peak_lr),
                optax.linear_schedule(
                    peak_lr, peak_lr * 0.05, decay_len),
            ], [warmup_steps, const_end])
        elif schedule_name == 'trapezoidal_short':
            # Warmup -> constant (30%) -> linear decay (70%)
            # Starts decaying much earlier than 'trapezoidal',
            # reducing oscillation on noisy FEM gradients while
            # still allowing a brief exploration phase at peak lr.
            const_end = max(warmup_steps + 1,
                            int(n_steps * 0.3))
            decay_len = max(1, n_steps - const_end)
            return optax.join_schedules([
                optax.linear_schedule(
                    peak_lr * 0.01, peak_lr, warmup_steps),
                optax.constant_schedule(peak_lr),
                optax.linear_schedule(
                    peak_lr, peak_lr * 0.01, decay_len),
            ], [warmup_steps, const_end])
        elif schedule_name == 'exponential':
            # Warmup then smooth exponential decay.
            # Decays to ~1% of peak over the remaining steps,
            # giving a gentle continuous reduction with no
            # abrupt transitions.  Good default for noisy
            # inverse-FE landscapes.
            return optax.join_schedules([
                optax.linear_schedule(
                    peak_lr * 0.01, peak_lr, warmup_steps),
                optax.exponential_decay(
                    init_value=peak_lr,
                    transition_steps=max(1, n_steps - warmup_steps),
                    decay_rate=0.01,   # final lr ≈ 1% of peak
                    staircase=False),
            ], [warmup_steps])
        elif schedule_name == 'one_cycle':
            # 1-cycle policy (Smith & Topin 2018):
            # Linear warmup to peak over 30% of training, then
            # cosine anneal to a very low lr.  Spends most time
            # at moderate-to-low lr, which reduces oscillation
            # while the long warmup lets Adam build good momentum
            # estimates before committing to large steps.
            rise_steps = max(warmup_steps,
                             int(n_steps * 0.3))
            fall_steps = max(1, n_steps - rise_steps)
            return optax.join_schedules([
                optax.linear_schedule(
                    peak_lr * 0.01, peak_lr, rise_steps),
                optax.cosine_decay_schedule(
                    init_value=peak_lr,
                    decay_steps=fall_steps,
                    alpha=0.005),       # final lr ≈ 0.5% of peak
            ], [rise_steps])
        elif schedule_name == 'trapezoidal_short':
            # Warmup -> constant (30%) -> linear decay (70%)
            # Starts decaying much earlier than 'trapezoidal',
            # reducing oscillation on noisy FEM gradients while
            # still allowing a brief exploration phase at peak lr.
            const_end = max(warmup_steps + 1,
                            int(n_steps * 0.3))
            decay_len = max(1, n_steps - const_end)
            return optax.join_schedules([
                optax.linear_schedule(
                    peak_lr * 0.01, peak_lr, warmup_steps),
                optax.constant_schedule(peak_lr),
                optax.linear_schedule(
                    peak_lr, peak_lr * 0.01, decay_len),
            ], [warmup_steps, const_end])
        elif schedule_name == 'exponential':
            # Warmup then smooth exponential decay.
            # Decays to ~1% of peak over the remaining steps,
            # giving a gentle continuous reduction with no
            # abrupt transitions.  Good default for noisy
            # inverse-FE landscapes.
            return optax.join_schedules([
                optax.linear_schedule(
                    peak_lr * 0.01, peak_lr, warmup_steps),
                optax.exponential_decay(
                    init_value=peak_lr,
                    transition_steps=max(1, n_steps - warmup_steps),
                    decay_rate=0.01,   # final lr ~ 1% of peak
                    staircase=False),
            ], [warmup_steps])
        elif schedule_name == 'one_cycle':
            # 1-cycle policy (Smith & Topin 2018):
            # Linear warmup to peak over 30% of training, then
            # cosine anneal to a very low lr.  Spends most time
            # at moderate-to-low lr, which reduces oscillation
            # while the long warmup lets Adam build good momentum
            # estimates before committing to large steps.
            rise_steps = max(warmup_steps,
                             int(n_steps * 0.3))
            fall_steps = max(1, n_steps - rise_steps)
            return optax.join_schedules([
                optax.linear_schedule(
                    peak_lr * 0.01, peak_lr, rise_steps),
                optax.cosine_decay_schedule(
                    init_value=peak_lr,
                    decay_steps=fall_steps,
                    alpha=0.005),       # final lr ~ 0.5% of peak
            ], [rise_steps])
        elif schedule_name == 'cosine_restarts':
            # SGDR: 3 cycles with decreasing peaks
            cycle_len = max(10, n_steps // 3)
            remainder = n_steps - 2 * cycle_len
            return optax.sgdr_schedule([
                {'init_value': peak_lr * 0.01,
                 'peak_value': peak_lr,
                 'decay_steps': cycle_len,
                 'end_value': peak_lr * 0.01,
                 'warmup_steps': warmup_steps},
                {'init_value': peak_lr * 0.01,
                 'peak_value': peak_lr * 0.7,
                 'decay_steps': cycle_len,
                 'end_value': peak_lr * 0.01,
                 'warmup_steps': max(1, warmup_steps // 2)},
                {'init_value': peak_lr * 0.01,
                 'peak_value': peak_lr * 0.5,
                 'decay_steps': remainder,
                 'end_value': peak_lr * 0.01,
                 'warmup_steps': max(1, warmup_steps // 2)},
            ])
        else:  # constant
            return peak_lr

    schedule_fn = _make_schedule(lr, lr_schedule, maxiter)

    optimizer = optax.chain(
        optax.clip_by_global_norm(grad_clip),
        optax.adam(schedule_fn),
    )
    opt_state = optimizer.init(y)

    print(f"\n{'='*60}")
    print(f"Fitting {material.__class__.__name__} [Adam optimizer]")
    if n_p <= 10:
        print(f"  (params: {material.param_names})")
    else:
        print(f"  ({n_p} learnable weights)")
    print(f"  nu = {material.nu},  w_f = {w_f}")
    print(f"  N samples: {n_s}  ({n_p} params + {n_s} forces "
          f"= {n_p + n_s} opt. vars.)")
    print(f"  lr = {lr},  schedule = {lr_schedule},  "
          f"clip = {grad_clip},  warmup = {warmup_steps}")
    print(f"  maxiter = {maxiter}")
    print(f"{'='*60}")

    t_start = time.time()
    best_obj = float('inf')
    best_y = y.copy()
    best_step = 0
    n_reverts = 0
    current_lr_scale = 1.0

    for step in range(maxiter):
        obj, grad = problem.objective_and_gradient(y)

        # Track best
        if obj < best_obj and obj < problem.OBJ_PENALTY_THRESHOLD:
            best_obj = obj
            best_y = y.copy()
            best_step = step
            n_reverts = 0

        # Revert if penalty or significant deterioration (>3x best)
        revert = False
        if np.all(grad == 0):
            revert = True
            reason = "penalty (zero gradient)"
        elif best_obj < 1e10 and obj > 3.0 * best_obj:
            revert = True
            reason = (f"obj={obj:.1f} > 3x best "
                      f"({best_obj:.1f})")
        if revert:
            n_reverts += 1
            # Halve learning rate after every 2 reverts
            if n_reverts % 2 == 0:
                current_lr_scale *= 0.5
                new_sched = _make_schedule(
                    lr * current_lr_scale, lr_schedule, maxiter)
                optimizer = optax.chain(
                    optax.clip_by_global_norm(grad_clip),
                    optax.adam(new_sched),
                )
                if verbose:
                    print(f"  [Adam step {step}] Reverting "
                          f"(lr -> {lr*current_lr_scale:.1e})"
                          f": {reason}")
            else:
                if verbose:
                    print(f"  [Adam step {step}] Reverting: "
                          f"{reason}")
            y = best_y.copy()
            opt_state = optimizer.init(y)
            # Reset revert counter on improvement
            continue

        # Optax update (negate gradient because optax minimises)
        updates, opt_state = optimizer.update(grad, opt_state, y)
        y = np.array(optax.apply_updates(y, updates),
                     dtype=np.float64)

        # Clip material parameters to bounds
        y[:n_p] = np.clip(y[:n_p], p_lo, p_up)

        # Early stopping
        if step - best_step > 20:
            if verbose:
                print(f"  Early stopping at step {step} "
                      f"(best at step {best_step})")
            break

    t_total = time.time() - t_start

    # Use the best parameters found
    y = best_y
    opt_params = y[:n_p]
    opt_forces = y[n_p:]

    # Final evaluation for d_sim
    u_all, d_sim, _, _ = problem._solve(y)
    rmse_d = np.sqrt(np.mean((d_sim - d_bar)**2))
    rmse_f = np.sqrt(np.mean((opt_forces - f_bar)**2))

    # Displacement-controlled eval for f_sim
    jax_params = jnp.array(opt_params)
    _, f_sim_dirichlet, _ = forward_solve(
        engine, jax_params, d_bar, f_bar=f_bar, verbose=False)

    print(f"\n--- Result (Adam, {step+1} steps) ---")
    if n_p <= 10:
        for n, v in zip(material.param_names, opt_params):
            print(f"  {n} = {v:.6f}")
    else:
        print(f"  {n_p} params, |w| = {np.linalg.norm(opt_params):.6f}")
    print(f"  RMSE_d = {rmse_d:.4f} mm")
    print(f"  RMSE_f = {rmse_f:.4f} N")
    print(f"  RMSE_f_sim = "
          f"{np.sqrt(np.mean((f_sim_dirichlet - f_bar)**2)):.4f} N")
    print(f"  Best objective: {best_obj:.6f} at step {best_step}")
    print(f"  Total time: {t_total:.1f}s")

    _print_stability_info(material, opt_params)

    return {
        'params': opt_params,
        'forces': opt_forces,
        'd_sim': d_sim,
        'f_sim': f_sim_dirichlet,
        'rmse': np.sqrt(np.mean((f_sim_dirichlet - f_bar)**2)),
        'rmse_d': rmse_d,
        'rmse_f': rmse_f,
        'd_bar': d_bar,
        'f_bar': f_bar,
        'history': problem.history,
        'model_name': material.__class__.__name__,
        'param_names': material.param_names,
        'nu': material.nu,
        'w_f': w_f,
        'total_time': t_total,
        'total_time_with_uq': t_total,
        'scipy_result': None,
        'mode': 'adam',
    }


# ======================================================================
#  Coarse-to-fine mesh schedule (wraps fit_model_adam)
# ======================================================================

def fit_model_coarse_to_fine(material, d_bar, f_bar, dims, bond_len,
                              mesh_order, mesh_schedule=None,
                              w_f=1.0, maxiter=200, verbose=True,
                              wandb_run=None, lr=1e-3,
                              lr_schedule='cosine',
                              grad_clip=1.0, warmup_steps=5):
    """Multi-resolution fitting: coarse then fine mesh.

    ICNN weights are mesh-independent so they transfer directly.
    """
    if mesh_schedule is None:
        n_coarse = max(int(maxiter * 0.2), 10)
        n_med = max(int(maxiter * 0.2), 10)
        n_fine = maxiter - n_coarse - n_med
        mesh_schedule = [
            ((16, 4, 1), n_coarse),
            ((24, 6, 2), n_med),
            ((32, 8, 2), n_fine),
        ]

    all_history = []
    best_params = (np.asarray(material.init_params)
                   if isinstance(material, NeuralMaterial)
                   else None)
    t_start = time.time()
    result = None
    total_evals = 0  # cumulative eval count for WandB

    for stage_idx, (res, n_steps) in enumerate(mesh_schedule):
        mesh = HexMesh(dims=dims, nelems=tuple(res),
                       bond_len=bond_len, order=mesh_order)
        if verbose:
            print(f"\n--- Stage {stage_idx+1}/"
                  f"{len(mesh_schedule)}: mesh {res} ---")
            print(f"  {mesh.n_nodes} nodes, "
                  f"{mesh.n_elems} elems, "
                  f"{mesh.n_dof} DoFs, {n_steps} steps")

        x0 = (list(np.asarray(best_params))
               if best_params is not None else None)
        result = fit_model_adam(
            material, d_bar, f_bar, mesh, x0=x0,
            w_f=w_f, maxiter=n_steps, verbose=verbose,
            wandb_run=wandb_run, lr=lr,
            lr_schedule=lr_schedule,
            grad_clip=grad_clip, warmup_steps=warmup_steps,
            eval_offset=total_evals)
        best_params = result['params']
        total_evals += len(result['history'])
        all_history.extend(result['history'])

    t_total = time.time() - t_start
    result['history'] = all_history
    result['total_time'] = t_total
    result['total_time_with_uq'] = t_total
    result['mode'] = 'coarse_to_fine'
    return result


# ======================================================================
#  Data I/O
# ======================================================================

def _safe_float(v):
    """Convert a value to a JSON-safe float (nan/inf → null)."""
    v = float(v)
    if not np.isfinite(v):
        return None
    return v


def save_fit_data(results, d_full, f_full, path='fit_data.json'):
    """Save fitting results to a JSON (metadata) + NPZ (arrays) pair.

    Heavy numerical arrays (params, history trajectories, UQ matrices)
    are stored in a companion ``.npz`` file for bit-exact round-tripping,
    compact size, and fast I/O.  The JSON keeps only scalars, short
    lists, and human-readable metadata so it stays easy to inspect.

    Companion file convention::

        fit_data_20260210_163355.json   (metadata)
        fit_data_20260210_163355.npz    (arrays, same stem)

    Parameters
    ----------
    results : dict  {model_key: result_dict}
    d_full  : full experimental displacement array
    f_full  : full experimental force array
    path    : output file path (default: fit_data.json)
    """
    path = Path(path)
    npz_path = path.with_suffix('.npz')

    # ---- Accumulate arrays for the .npz file ----
    arrays = {
        'd_full': np.asarray(d_full),
        'f_full': np.asarray(f_full),
    }

    out = {
        'models': {},
    }

    for key, res in results.items():
        # --- Per-evaluation history (scalars in JSON, arrays in NPZ) ---
        history_out = []
        hist_params, hist_forces, hist_dsim = [], [], []
        hist_grad_p, hist_grad_f = [], []
        for h in res.get('history', []):
            history_out.append({
                'eval':      int(h['eval']),
                'wall_time': _safe_float(h['wall_time']),
                'obj':       _safe_float(h['obj']),
                'obj_d':     _safe_float(h['obj_d']),
                'obj_f':     _safe_float(h['obj_f']),
                'rmse_d':    _safe_float(h['rmse_d']),
                'rmse_f':    _safe_float(h['rmse_f']),
                'grad_norm': _safe_float(h['grad_norm']),
                'converged': bool(h['converged']),
            })
            hist_params.append(np.asarray(h['params']))
            hist_forces.append(np.asarray(h['forces']))
            hist_dsim.append(np.asarray(h['d_sim']))
            hist_grad_p.append(np.asarray(h['grad_p']))
            hist_grad_f.append(np.asarray(h['grad_f']))

        # Stack history arrays (may be empty for models with no history)
        if hist_params:
            arrays[f'{key}/hist_params'] = np.stack(hist_params)
            arrays[f'{key}/hist_forces'] = np.stack(hist_forces)
            arrays[f'{key}/hist_dsim']   = np.stack(hist_dsim)
            arrays[f'{key}/hist_grad_p'] = np.stack(hist_grad_p)
            arrays[f'{key}/hist_grad_f'] = np.stack(hist_grad_f)

        # --- Final params and simulation arrays -> NPZ ---
        arrays[f'{key}/params'] = np.asarray(res['params'])
        arrays[f'{key}/d_bar']  = np.asarray(res['d_bar'])
        arrays[f'{key}/f_bar']  = np.asarray(res['f_bar'])
        if res.get('f_sim') is not None:
            arrays[f'{key}/f_sim'] = np.asarray(res['f_sim'])
        if res.get('d_sim') is not None:
            arrays[f'{key}/d_sim'] = np.asarray(res['d_sim'])
        if res.get('forces') is not None:
            arrays[f'{key}/forces'] = np.asarray(res['forces'])

        # --- Scipy optimisation result (scalar metadata) ---
        scipy_res = res.get('scipy_result')
        opt_info = None
        if scipy_res is not None:
            opt_info = {
                'success':  bool(scipy_res.success),
                'message':  str(scipy_res.message),
                'nit':      int(scipy_res.nit),
                'nfev':     int(scipy_res.nfev),
                'fun':      _safe_float(scipy_res.fun),
            }

        out['models'][key] = {
            'param_names': list(res['param_names']),
            'model_name':  res['model_name'],
            'nu':          float(res['nu']),
            'rmse':        float(res.get('rmse', 0.0)),
            'rmse_d':      float(res['rmse_d']) if 'rmse_d' in res else None,
            'rmse_f':      float(res['rmse_f']) if 'rmse_f' in res else None,
            'total_time':  float(res.get('total_time', 0.0)),
            'w_f':         float(res.get('w_f', 1.0)),
            'mode':        res.get('mode', 'schumacher'),
            'history':     history_out,
            'optimizer':   opt_info,
            'uq':          None,
        }

        # Persist NeuralMaterial architecture metadata (if present)
        if 'hidden_sizes' in res:
            out['models'][key]['hidden_sizes'] = res['hidden_sizes']
        if 'nn_seed' in res:
            out['models'][key]['nn_seed'] = res['nn_seed']

        # Serialise UQ (scalars in JSON, matrices in NPZ)
        uq = res.get('uq')
        if uq is not None:
            uq_out = {
                'std':       np.asarray(uq['std']).tolist(),
                'ci95_half': np.asarray(uq['ci95_half']).tolist(),
            }
            arrays[f'{key}/uq_cov']       = np.asarray(uq['cov'])
            arrays[f'{key}/uq_corr']      = np.asarray(uq['corr'])
            arrays[f'{key}/uq_H_marginal'] = np.asarray(uq['H_marginal'])
            arrays[f'{key}/uq_H_full']    = np.asarray(uq['H_full'])
            if uq.get('f_sim_jac') is not None:
                arrays[f'{key}/uq_f_sim_jac'] = np.asarray(uq['f_sim_jac'])
                uq_out['has_f_sim_jac'] = True
            else:
                uq_out['has_f_sim_jac'] = False
            out['models'][key]['uq'] = uq_out

    # ---- Write files ----
    np.savez_compressed(npz_path, **arrays)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    npz_mb = npz_path.stat().st_size / 1e6
    json_kb = path.stat().st_size / 1e3
    print(f"\nFit data saved: {path}  ({json_kb:.0f} KB)")
    print(f"  Arrays:  {npz_path}  ({npz_mb:.2f} MB)")


# ======================================================================
#  Main
# ======================================================================

def main():
    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')

    parser = argparse.ArgumentParser(
        description='Inverse FE parameter fitting for hyperelastic materials')
    parser.add_argument('--data', type=str, default='disp_smoothed.csv',
                        help='Path to displacement-force CSV')
    parser.add_argument('--model', type=str, default='both',
                        choices=['nh', 'mr', 'mr2', 'both', 'nn'],
                        help='Material model to fit')
    parser.add_argument('--n-samples', type=int, default=30,
                        help='Number of displacement-force samples')
    parser.add_argument('--nu', type=float, default=0.49,
                        help="Poisson's ratio (fixed)")
    parser.add_argument('--maxiter', type=int, default=50,
                        help='Maximum optimiser iterations')
    parser.add_argument('--optimizer', type=str, default='lbfgsb',
                        choices=['lbfgsb', 'adam'],
                        help='Optimiser: lbfgsb (default) or adam '
                             '(recommended for nn model)')
    parser.add_argument('--adam-lr', type=float, default=1e-3,
                        help='Adam peak learning rate (default: 1e-3)')
    parser.add_argument('--adam-lr-schedule', type=str, default='trapezoidal',
                        choices=['cosine', 'trapezoidal',
                                 'trapezoidal_short', 'exponential',
                                 'one_cycle', 'cosine_restarts',
                                 'constant'],
                        help='Adam LR schedule (default: trapezoidal)')
    parser.add_argument('--adam-grad-clip', type=float, default=1.0,
                        help='Adam global gradient norm clip (default: 1.0)')
    parser.add_argument('--adam-warmup', type=int, default=5,
                        help='Adam LR warm-up steps (default: 5)')
    parser.add_argument('--coarse-to-fine', action='store_true',
                        help='Use coarse-to-fine mesh schedule with Adam '
                             '(16x4x1 -> 24x6x2 -> target mesh)')
    parser.add_argument('--mesh-res', type=int, nargs=3,
                        default=[32, 8, 2],
                        help='Mesh resolution (nx ny nz)')
    parser.add_argument('--mesh-order', type=int, default=1,
                        choices=[1, 2],
                        help='Element order: 1=Q1 (8-node), '
                             '2=Q2 (27-node, Schumacher default)')
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--wf', type=float, default=1.0,
                        help='Force-objective weight w_f')
    parser.add_argument('--mullins-label', type=str, default='conditioned',
                        help='Mullins protocol label for output '
                             '(e.g. conditioned, first_pull)')
    parser.add_argument('--fit-nu', action='store_true',
                        help='Include Poisson ratio as an optimisation '
                             'variable with bounds (eps, 0.5-eps)')
    parser.add_argument('--uq', action='store_true',
                        help='Compute uncertainty quantification via '
                             'Laplace approximation (Hessian at optimum). '
                             'Adds ~2N extra gradient evaluations.')
    # --- Neural material (nn) options ---
    parser.add_argument('--nn-hidden', type=int, nargs='+', default=[16, 16],
                        help='Hidden layer sizes for ICNN (default: 16 16)')
    parser.add_argument('--nn-mu-init', type=float, default=0.5,
                        help='Initial shear modulus for Neo-Hookean '
                             'calibration of ICNN (default: 0.5)')
    parser.add_argument('--nn-calib-steps', type=int, default=2000,
                        help='Number of Adam steps for ICNN calibration '
                             '(default: 2000)')
    parser.add_argument('--nn-seed', type=int, default=42,
                        help='Random seed for ICNN initialisation')
    parser.add_argument('--nn-pretrain', type=str, default='nh',
                        choices=['nh', 'mr'],
                        help='Pre-training target: nh (Neo-Hookean, '
                             'default) or mr (fit MR first, then '
                             'calibrate ICNN to match MR)')
    # --- WandB logging ---
    parser.add_argument('--wandb', action='store_true',
                        help='Enable Weights & Biases logging '
                             '(requires wandb to be installed and logged in)')
    parser.add_argument('--wandb-project', type=str,
                        default='fi-iros-26',
                        help='WandB project name (default: fi-iros-26)')
    parser.add_argument('--wandb-entity', type=str, default=None,
                        help='WandB entity/team (default: personal account)')
    parser.add_argument('--wandb-name', type=str, default=None,
                        help='WandB run name (default: auto-generated)')
    args = parser.parse_args()

    if args.fit_nu:
        print("WARNING: --fit-nu is not yet fully implemented. "
              "Poisson ratio will be fixed at the specified value. "
              "To fit nu, manually add it to the optimisation variables "
              "and recompute D1/lambda at each evaluation.")
        # Future: integrate nu into the parameter vector.  For now, the
        # infrastructure (bounds checking, stability_info) is in place.

    # Log JAX devices
    print(f"JAX devices: {jax.devices()}")
    print(f"Mullins protocol: {args.mullins_label}")

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = Path(__file__).parent / data_path

    d_bar, f_bar, d_full, f_full = load_data(
        data_path, n_samples=args.n_samples)
    print(f"Loaded {len(d_bar)} samples from {data_path.name}")
    print(f"  Displacement range: {d_bar[0]:.2f} -- {d_bar[-1]:.2f} mm")
    print(f"  Force range: {f_bar[0]:.4f} -- {f_bar[-1]:.4f} N")

    mesh = HexMesh(dims=(80.0, 20.0, 2.0),
                   nelems=tuple(args.mesh_res),
                   bond_len=10.0,
                   order=args.mesh_order)
    print(f"Mesh: {mesh.n_nodes} nodes, {mesh.n_elems} elements, "
          f"{mesh.n_dof} DoFs (Q{args.mesh_order})")

    results = {}

    if args.model in ('nh', 'both'):
        mat_nh = NeoHookean(nu=args.nu)
        results['nh'] = fit_model_schumacher(
            mat_nh, d_bar, f_bar, mesh,
            w_f=args.wf, maxiter=args.maxiter,
            verbose=not args.quiet,
            compute_uq=args.uq)

    if args.model in ('mr', 'both'):
        mat_mr = MooneyRivlin(nu=args.nu)
        mr_x0 = None
        if 'nh' in results:
            E_nh = results['nh']['params'][0]
            mu_nh = E_nh / (2.0 * (1.0 + args.nu))
            # Seed: split shear modulus between C10 and C01, and give
            # C11 a small but nonzero starting value so the optimizer
            # can explore the (I1-3)(I2-3) coupling term from the start.
            mr_x0 = [mu_nh * 0.1, mu_nh * 0.5, mu_nh * 0.2]
            print(f"\nUsing NH result (E={E_nh:.4f}, mu={mu_nh:.4f}) "
                  f"to seed MR: {mr_x0}")
        results['mr'] = fit_model_schumacher(
            mat_mr, d_bar, f_bar, mesh,
            x0=mr_x0, w_f=args.wf, maxiter=args.maxiter,
            verbose=not args.quiet,
            compute_uq=args.uq)

    if args.model == 'mr2':
        mat_mr2 = MooneyRivlin2(nu=args.nu)
        mr2_x0 = None
        if 'nh' in results:
            E_nh = results['nh']['params'][0]
            mu_nh = E_nh / (2.0 * (1.0 + args.nu))
            k_est = 2.0 * mu_nh * (1.0 + args.nu) / (3.0 * (1.0 - 2.0 * args.nu))
            mr2_x0 = [mu_nh * 0.4, mu_nh * 0.6, k_est]
            print(f"\nUsing NH result (E={E_nh:.4f}, mu={mu_nh:.4f}) "
                  f"to seed MR2: {mr2_x0}")
        else:
            E_est = np.max(f_bar) / (np.max(d_bar) / 60.0 * 40.0)
            mu_est = E_est / (2.0 * (1.0 + args.nu))
            k_est = 2.0 * mu_est * (1.0 + args.nu) / (3.0 * (1.0 - 2.0 * args.nu))
            mr2_x0 = [mu_est * 0.4, mu_est * 0.6, k_est]
        results['mr2'] = fit_model_schumacher(
            mat_mr2, d_bar, f_bar, mesh,
            x0=mr2_x0, w_f=args.wf, maxiter=args.maxiter,
            verbose=not args.quiet,
            compute_uq=args.uq)

    if args.model == 'nn':
        print(f"\nInitialising NeuralMaterial (ICNN)...")
        print(f"  hidden_sizes = {tuple(args.nn_hidden)}")
        print(f"  mu_init      = {args.nn_mu_init}")
        print(f"  calib_steps  = {args.nn_calib_steps}")
        print(f"  seed         = {args.nn_seed}")
        mat_nn = NeuralMaterial(
            hidden_sizes=tuple(args.nn_hidden),
            mu_init=args.nn_mu_init,
            nu=args.nu,
            seed=args.nn_seed,
            n_calib_steps=args.nn_calib_steps)
        print(f"  n_params     = {mat_nn.n_params}")
        print(f"  pretrain     = {args.nn_pretrain}")

        # --- MR pre-training: fit MR first, then recalibrate ICNN ---
        if args.nn_pretrain == 'mr':
            print(f"\n  MR pre-training: fitting Mooney-Rivlin first...")
            mat_mr_quick = MooneyRivlin(nu=args.nu)
            mr_mesh = HexMesh(dims=(80.0, 20.0, 2.0),
                              nelems=(16, 4, 1), bond_len=10.0,
                              order=args.mesh_order)
            t_mr = time.time()
            mr_result = fit_model_schumacher(
                mat_mr_quick, d_bar, f_bar, mr_mesh,
                w_f=args.wf, maxiter=30, verbose=False)
            mr_params = tuple(mr_result['params'])
            print(f"  MR fit ({time.time()-t_mr:.1f}s): "
                  f"C10={mr_params[0]:.4f}, "
                  f"C01={mr_params[1]:.4f}, "
                  f"C11={mr_params[2]:.4f}")
            print(f"  Recalibrating ICNN to match MR energy...")
            t_cal = time.time()
            key = jax.random.PRNGKey(args.nn_seed + 1)
            new_params = mat_nn._calibrate_mr(
                mat_nn.init_params, mr_params, key, n_steps=3000)
            mat_nn.init_params = new_params
            # Update psi_offset for new params
            F_I = jnp.eye(3)
            variables = mat_nn._unravel(new_params)
            y_I = mat_nn._invariants(F_I)
            mat_nn._psi_offset = float(
                mat_nn.model.apply(variables, y_I))
            print(f"  MR recalibration done ({time.time()-t_cal:.1f}s)")

        # --- WandB initialisation ---
        wb_run = None
        if args.wandb:
            import wandb
            wb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_name or f"nn_{run_timestamp}",
                config={
                    'model': 'nn',
                    'hidden_sizes': list(args.nn_hidden),
                    'mu_init': args.nn_mu_init,
                    'nu': args.nu,
                    'nn_seed': args.nn_seed,
                    'nn_calib_steps': args.nn_calib_steps,
                    'n_params': mat_nn.n_params,
                    'n_samples': args.n_samples,
                    'mesh_res': list(args.mesh_res),
                    'mesh_order': args.mesh_order,
                    'maxiter': args.maxiter,
                    'wf': args.wf,
                },
            )
            print(f"  WandB run: {wb_run.url}")

        # Add optimizer info to WandB config
        if wb_run is not None:
            wb_run.config.update({
                'optimizer': args.optimizer,
                'adam_lr': args.adam_lr,
                'adam_lr_schedule': args.adam_lr_schedule,
                'adam_grad_clip': args.adam_grad_clip,
                'adam_warmup': args.adam_warmup,
            })

        if wb_run is not None:
            wb_run.config.update({
                'coarse_to_fine': args.coarse_to_fine,
            })

        if args.coarse_to_fine and args.optimizer == 'adam':
            results['nn'] = fit_model_coarse_to_fine(
                mat_nn, d_bar, f_bar,
                dims=(80.0, 20.0, 2.0), bond_len=10.0,
                mesh_order=args.mesh_order,
                w_f=args.wf, maxiter=args.maxiter,
                verbose=not args.quiet,
                wandb_run=wb_run,
                lr=args.adam_lr,
                lr_schedule=args.adam_lr_schedule,
                grad_clip=args.adam_grad_clip,
                warmup_steps=args.adam_warmup)
        elif args.optimizer == 'adam':
            results['nn'] = fit_model_adam(
                mat_nn, d_bar, f_bar, mesh,
                w_f=args.wf, maxiter=args.maxiter,
                verbose=not args.quiet,
                wandb_run=wb_run,
                lr=args.adam_lr,
                lr_schedule=args.adam_lr_schedule,
                grad_clip=args.adam_grad_clip,
                warmup_steps=args.adam_warmup)
        else:
            results['nn'] = fit_model_schumacher(
                mat_nn, d_bar, f_bar, mesh,
                w_f=args.wf, maxiter=args.maxiter,
                verbose=not args.quiet,
                compute_uq=args.uq,
                wandb_run=wb_run)

        # Persist architecture metadata so distill_model.py can
        # reconstruct the NeuralMaterial without CLI flags.
        results['nn']['hidden_sizes'] = list(args.nn_hidden)
        results['nn']['nn_seed'] = args.nn_seed

        # Log final summary to WandB
        if wb_run is not None:
            import wandb
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            res = results['nn']
            summary = {
                'final/rmse_d': res['rmse_d'],
                'final/rmse_f': res['rmse_f'],
                'final/rmse_f_sim': res['rmse'],
                'final/total_time': res['total_time'],
            }
            if res.get('scipy_result') is not None:
                summary['final/objective'] = float(
                    res['scipy_result'].fun)
                summary['final/n_iterations'] = res['scipy_result'].nit
                summary['final/n_evals'] = res['scipy_result'].nfev
                summary['final/success'] = res['scipy_result'].success
            else:
                # Adam mode: use history
                best = min(res['history'], key=lambda h: h['obj'])
                summary['final/objective'] = best['obj']
                summary['final/n_evals'] = len(res['history'])
            wandb.summary.update(summary)

            # Final force-displacement plot with full experimental curve
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(d_full, f_full, 'k-', lw=1, alpha=0.4,
                    label='Experiment (full)')
            ax.plot(d_bar, f_bar, 'ko', ms=5, label='Experiment (samples)')
            if res.get('f_sim') is not None:
                ax.plot(d_bar, res['f_sim'], 'r^-', ms=5, lw=1.5,
                        label=f'ICNN fit (RMSE={res["rmse"]:.3f} N)')
            ax.set_xlabel('Displacement [mm]')
            ax.set_ylabel('Force [N]')
            ax.set_title('Final Fit: ICNN Neural Material')
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            wandb.log({'final/force_displacement': wandb.Image(fig)})
            plt.close(fig)

            # Final convergence history plot
            history = res.get('history', [])
            if history:
                evals = [h['eval'] for h in history]
                objs = [h['obj'] for h in history]
                rmses = [h['rmse_d'] for h in history]
                fig2, axes = plt.subplots(1, 2, figsize=(10, 4))
                axes[0].semilogy(evals, objs, 'b.-')
                axes[0].set_xlabel('Eval')
                axes[0].set_ylabel('Objective')
                axes[0].set_title('Objective Convergence')
                axes[0].grid(True, alpha=0.3)
                axes[1].plot(evals, rmses, 'r.-')
                axes[1].set_xlabel('Eval')
                axes[1].set_ylabel('RMSE_d [mm]')
                axes[1].set_title('Displacement RMSE')
                axes[1].grid(True, alpha=0.3)
                fig2.tight_layout()
                wandb.log({'final/convergence': wandb.Image(fig2)})
                plt.close(fig2)

            wandb.finish()
            print(f"  WandB run finished.")

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"SUMMARY  (Mullins: {args.mullins_label})")
    print(f"{'='*60}")
    for key, res in results.items():
        print(f"\n  {res['model_name']}:")
        uq = res.get('uq')
        n_res_p = len(res['params'])
        if n_res_p <= 10:
            for i, (n, v) in enumerate(
                    zip(res['param_names'], res['params'])):
                if uq is not None:
                    ci = uq['ci95_half'][i]
                    print(f"    {n} = {v:.6f} +/- {ci:.6f}")
                else:
                    print(f"    {n} = {v:.6f}")
        else:
            print(f"    {n_res_p} params, "
                  f"|w| = {np.linalg.norm(res['params']):.6f}")
        print(f"    RMSE = {res['rmse']:.4f} N")
        if 'rmse_d' in res:
            print(f"    RMSE_d = {res['rmse_d']:.4f} mm")
        print(f"    Time = {res['total_time']:.1f}s")
        if uq is not None:
            print(f"    Time (incl. UQ) = "
                  f"{res.get('total_time_with_uq', res['total_time']):.1f}s")

    # Save data for offline plotting (timestamped + latest symlink)
    data_dir = Path(__file__).parent
    data_path = data_dir / f'fit_data_{run_timestamp}.json'
    save_fit_data(results, d_full, f_full, path=data_path)

    # Also write stable symlinks so plot_results.py works by default
    latest_path = data_dir / 'fit_data.json'
    latest_path.unlink(missing_ok=True)
    latest_path.symlink_to(data_path.name)

    latest_npz = data_dir / 'fit_data.npz'
    latest_npz.unlink(missing_ok=True)
    latest_npz.symlink_to(data_path.with_suffix('.npz').name)

    print(f"To generate plots, run:  python plot_results.py")

    return results


if __name__ == '__main__':
    main()
