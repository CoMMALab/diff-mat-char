"""
FEM engine for inverse characterisation (Schumacher et al. 2020).

Structured hexahedral mesh, trilinear (8-node) or quadratic (27-node)
elements.  Element-level computations vectorised with JAX einsum on GPU.
Linear solves use scipy sparse direct solver (SuperLU) on CPU.

Public API
----------
  HexMesh        -- structured hex mesh with node-set identification
  FEMEngine      -- energy / force / stiffness / Newton solver
"""

import time as _time
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg as jax_cg
import scipy.sparse as sp
from scipy.sparse.linalg import splu, LinearOperator
from scipy.sparse.linalg import cg as scipy_cg
from functools import partial

jax.config.update("jax_enable_x64", True)


# ======================================================================
#  Hex mesh generation  (NumPy -- runs once at startup)
# ======================================================================

class HexMesh:
    """Structured hexahedral mesh for a rectangular cuboid specimen.

    Parameters
    ----------
    dims     : (Lx, Ly, Lz) physical dimensions in mm
    nelems   : (nx, ny, nz) number of elements along each axis
    bond_len : bonding length at each end (mm), along x-axis
    order    : 1 for Q1 (8-node, 2x2x2 quad),
               2 for Q2 (27-node, 4x4x4 quad)
    """

    def __init__(self, dims=(80.0, 20.0, 2.0),
                 nelems=(32, 8, 2), bond_len=10.0, order=1):
        Lx, Ly, Lz = dims
        nx, ny, nz = nelems
        self.order = order

        if order == 1:
            self._init_q1(Lx, Ly, Lz, nx, ny, nz)
        elif order == 2:
            self._init_q2(Lx, Ly, Lz, nx, ny, nz)
        else:
            raise ValueError(f"order must be 1 or 2, got {order}")

        self.nodes_per_elem = self.elems_np.shape[1]
        self.dofs_per_elem = 3 * self.nodes_per_elem

        # Node sets
        tol = 1e-10
        self.fixed_nodes = np.where(self.X_np[:, 0] <= bond_len + tol)[0]
        self.moving_nodes = np.where(
            self.X_np[:, 0] >= Lx - bond_len - tol)[0]
        self.free_nodes = np.setdiff1d(
            np.arange(self.n_nodes),
            np.union1d(self.fixed_nodes, self.moving_nodes))

        # DoF sets (NumPy -- for indexing)
        self.fixed_dofs = np.sort(np.concatenate(
            [3 * self.fixed_nodes + d for d in range(3)]))
        self.moving_dofs_x = 3 * self.moving_nodes
        self.moving_dofs_yz = np.sort(np.concatenate([
            3 * self.moving_nodes + 1, 3 * self.moving_nodes + 2]))
        self.zero_dofs = np.sort(np.concatenate([
            self.fixed_dofs, self.moving_dofs_yz]))

        all_constrained = np.union1d(self.zero_dofs, self.moving_dofs_x)
        self.free_dofs = np.setdiff1d(np.arange(self.n_dof), all_constrained)

        # Pre-compute reference geometry data
        self._precompute()

        # Convert static arrays to JAX for use in JIT-compiled functions
        self.X = jnp.array(self.X_np)
        self.elems = jnp.array(self.elems_np)
        self.elem_dofs = jnp.array(self.elem_dofs_np)

    # ------------------------------------------------------------------
    #  Q1 (8-node) initialisation
    # ------------------------------------------------------------------
    def _init_q1(self, Lx, Ly, Lz, nx, ny, nz):
        """Set up nodes and connectivity for trilinear hex elements."""
        xs = np.linspace(0.0, Lx, nx + 1)
        ys = np.linspace(0.0, Ly, ny + 1)
        zs = np.linspace(0.0, Lz, nz + 1)
        grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)
        self.X_np = grid.reshape(-1, 3).astype(np.float64)
        self.n_nodes = self.X_np.shape[0]
        self.n_dof = 3 * self.n_nodes

        def nid(i, j, k):
            return i * (ny + 1) * (nz + 1) + j * (nz + 1) + k

        elems = []
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    elems.append([
                        nid(i,   j,   k),   nid(i+1, j,   k),
                        nid(i+1, j+1, k),   nid(i,   j+1, k),
                        nid(i,   j,   k+1), nid(i+1, j,   k+1),
                        nid(i+1, j+1, k+1), nid(i,   j+1, k+1),
                    ])
        self.elems_np = np.array(elems, dtype=np.int32)
        self.n_elems = self.elems_np.shape[0]
        n_npe = 8  # nodes per element

        self.elem_dofs_np = np.zeros(
            (self.n_elems, 3 * n_npe), dtype=np.int32)
        for i in range(n_npe):
            self.elem_dofs_np[:, 3*i]   = 3 * self.elems_np[:, i]
            self.elem_dofs_np[:, 3*i+1] = 3 * self.elems_np[:, i] + 1
            self.elem_dofs_np[:, 3*i+2] = 3 * self.elems_np[:, i] + 2

    # ------------------------------------------------------------------
    #  Q2 (27-node) initialisation
    # ------------------------------------------------------------------
    def _init_q2(self, Lx, Ly, Lz, nx, ny, nz):
        """Set up nodes and connectivity for 27-node quadratic hex."""
        # Q2 grid has (2*nx+1) x (2*ny+1) x (2*nz+1) nodes
        nnx, nny, nnz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
        xs = np.linspace(0.0, Lx, nnx)
        ys = np.linspace(0.0, Ly, nny)
        zs = np.linspace(0.0, Lz, nnz)
        grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)
        self.X_np = grid.reshape(-1, 3).astype(np.float64)
        self.n_nodes = self.X_np.shape[0]
        self.n_dof = 3 * self.n_nodes

        def nid(i, j, k):
            return i * nny * nnz + j * nnz + k

        # 27-node connectivity: tensor product of 3 quadratic nodes
        # Node ordering matches _q2_node_order: xi fastest = outermost
        # loop, zeta fastest = innermost loop
        elems = []
        for ei in range(nx):
            for ej in range(ny):
                for ek in range(nz):
                    # Base node in Q2 grid
                    bi, bj, bk = 2 * ei, 2 * ej, 2 * ek
                    nodes = []
                    for di in range(3):      # xi: -1, 0, +1
                        for dj in range(3):  # eta
                            for dk in range(3):  # zeta
                                nodes.append(nid(bi + di, bj + dj,
                                                 bk + dk))
                    elems.append(nodes)

        self.elems_np = np.array(elems, dtype=np.int32)
        self.n_elems = self.elems_np.shape[0]
        n_npe = 27

        self.elem_dofs_np = np.zeros(
            (self.n_elems, 3 * n_npe), dtype=np.int32)
        for i in range(n_npe):
            self.elem_dofs_np[:, 3*i]   = 3 * self.elems_np[:, i]
            self.elem_dofs_np[:, 3*i+1] = 3 * self.elems_np[:, i] + 1
            self.elem_dofs_np[:, 3*i+2] = 3 * self.elems_np[:, i] + 2

    # ------------------------------------------------------------------
    #  Precompute quadrature data
    # ------------------------------------------------------------------
    def _precompute(self):
        """Pre-compute quadrature data and reference Jacobian inverses."""
        n_npe = self.nodes_per_elem

        if self.order == 1:
            g = 1.0 / np.sqrt(3.0)
            self.qpts = np.array([
                [-g, -g, -g], [+g, -g, -g], [+g, +g, -g], [-g, +g, -g],
                [-g, -g, +g], [+g, -g, +g], [+g, +g, +g], [-g, +g, +g],
            ])
            self.n_qpts = 8
            self.qwts = np.ones(8)
            shape_grad_fn = _shape_grad
        else:
            self.qpts, self.qwts = _gauss_4th_order()
            self.n_qpts = len(self.qwts)
            shape_grad_fn = _shape_grad_q2

        nQ = self.n_qpts

        # Shape function gradients: (nQ, n_npe, 3)
        dN_dxi_np = np.zeros((nQ, n_npe, 3))
        for q, (xi, eta, zeta) in enumerate(self.qpts):
            dN_dxi_np[q] = shape_grad_fn(xi, eta, zeta)
        self.dN_dxi = jnp.array(dN_dxi_np)

        # Reference Jacobian inverses: (n_elems, nQ, 3, 3)
        nE = self.n_elems
        Xinv_ref_np = np.zeros((nE, nQ, 3, 3))
        detX_ref_np = np.zeros((nE, nQ))
        for e in range(nE):
            Xe = self.X_np[self.elems_np[e]]
            for q in range(nQ):
                Xxi = dN_dxi_np[q].T @ Xe
                detX_ref_np[e, q] = np.linalg.det(Xxi)
                Xinv_ref_np[e, q] = np.linalg.inv(Xxi)

        self.Xinv_ref = jnp.array(Xinv_ref_np)

        # Pre-compute dN/dX: (n_elems, nQ, n_npe, 3)
        dN_dX_np = np.zeros((nE, nQ, n_npe, 3))
        for e in range(nE):
            for q in range(nQ):
                dN_dX_np[e, q] = dN_dxi_np[q] @ Xinv_ref_np[e, q].T
        self.dN_dX = jnp.array(dN_dX_np)

        # Weights including det: (n_elems, nQ)
        self.qw = jnp.array(detX_ref_np * self.qwts[None, :])


# ======================================================================
#  Shape functions
# ======================================================================

def _shape_grad(xi, eta, zeta):
    """Gradient of 8 trilinear shape functions w.r.t. (xi, eta, zeta).
    Returns (8, 3)."""
    dN = np.zeros((8, 3))
    sx = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=float)
    se = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=float)
    sz = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=float)
    for a in range(8):
        dN[a, 0] = 0.125 * sx[a] * (1 + se[a]*eta)  * (1 + sz[a]*zeta)
        dN[a, 1] = 0.125 * se[a] * (1 + sx[a]*xi)   * (1 + sz[a]*zeta)
        dN[a, 2] = 0.125 * sz[a] * (1 + sx[a]*xi)   * (1 + se[a]*eta)
    return dN


# ======================================================================
#  Quadratic (Q2, 27-node) shape functions
# ======================================================================

def _lagrange_1d(xi, node_vals=(-1.0, 0.0, 1.0)):
    """1D quadratic Lagrange basis values and derivatives at xi.

    Returns N (3,) and dN (3,).
    """
    N = np.zeros(3)
    dN = np.zeros(3)
    N[0] = 0.5 * xi * (xi - 1.0)
    N[1] = 1.0 - xi * xi
    N[2] = 0.5 * xi * (xi + 1.0)
    dN[0] = xi - 0.5
    dN[1] = -2.0 * xi
    dN[2] = xi + 0.5
    return N, dN


def _q2_node_order():
    """Return (27, 3) array of parametric coordinates for Q2 nodes.

    Ordering: tensor product of (-1, 0, +1) in each direction,
    with fastest index = zeta, then eta, then xi.
    """
    pts_1d = np.array([-1.0, 0.0, 1.0])
    nodes = []
    for xi in pts_1d:
        for eta in pts_1d:
            for zeta in pts_1d:
                nodes.append([xi, eta, zeta])
    return np.array(nodes)


def _shape_grad_q2(xi, eta, zeta):
    """Gradient of 27 quadratic shape functions w.r.t. (xi, eta, zeta).
    Returns (27, 3)."""
    Nx, dNx = _lagrange_1d(xi)
    Ne, dNe = _lagrange_1d(eta)
    Nz, dNz = _lagrange_1d(zeta)

    dN = np.zeros((27, 3))
    idx = 0
    for ix in range(3):
        for ie in range(3):
            for iz in range(3):
                dN[idx, 0] = dNx[ix] * Ne[ie] * Nz[iz]
                dN[idx, 1] = Nx[ix] * dNe[ie] * Nz[iz]
                dN[idx, 2] = Nx[ix] * Ne[ie] * dNz[iz]
                idx += 1
    return dN


def _shape_vals_q2(xi, eta, zeta):
    """Values of 27 quadratic shape functions. Returns (27,)."""
    Nx, _ = _lagrange_1d(xi)
    Ne, _ = _lagrange_1d(eta)
    Nz, _ = _lagrange_1d(zeta)

    N = np.zeros(27)
    idx = 0
    for ix in range(3):
        for ie in range(3):
            for iz in range(3):
                N[idx] = Nx[ix] * Ne[ie] * Nz[iz]
                idx += 1
    return N


def _gauss_4th_order():
    """4-point Gauss quadrature in each direction (4x4x4 = 64 points).

    Returns qpts (64, 3) and qwts (64,).
    """
    # 4-point Gauss-Legendre
    g1 = np.sqrt(3.0 / 7.0 - 2.0 / 7.0 * np.sqrt(6.0 / 5.0))
    g2 = np.sqrt(3.0 / 7.0 + 2.0 / 7.0 * np.sqrt(6.0 / 5.0))
    w1 = (18.0 + np.sqrt(30.0)) / 36.0
    w2 = (18.0 - np.sqrt(30.0)) / 36.0
    pts_1d = np.array([-g2, -g1, g1, g2])
    wts_1d = np.array([w2, w1, w1, w2])

    qpts = []
    qwts = []
    for i in range(4):
        for j in range(4):
            for k in range(4):
                qpts.append([pts_1d[i], pts_1d[j], pts_1d[k]])
                qwts.append(wts_1d[i] * wts_1d[j] * wts_1d[k])
    return np.array(qpts), np.array(qwts)


# ======================================================================
#  FEM Engine
# ======================================================================

class FEMEngine:
    """Finite-element engine for inverse characterisation.

    Parameters
    ----------
    mesh     : HexMesh
    material : NeoHookean or MooneyRivlin from materials.py
    """

    def __init__(self, mesh, material):
        self.mesh = mesh
        self.mat = material

        # Build free-DOF local mapping for element-by-element matvec
        self._build_free_dof_map()
        # Build coupled-DOF mapping (free DOFs + single interface d DOF)
        self._build_coupled_dof_map()

        # Pre-compute COO indices for sparse direct solver assembly
        self._precompute_sparse_indices()

        # Static condensation for Q2 elements (condense out interior nodes)
        self._use_condensation = (mesh.order == 2)
        if self._use_condensation:
            self._setup_static_condensation()

        # JIT-compile hot-path functions (first call compiles, subsequent
        # calls with same-shaped inputs reuse the compiled kernel)
        self._jit_global_force = jax.jit(self._global_force_impl)
        self._jit_force_and_Ke = jax.jit(self._force_and_Ke_impl)
        self._jit_param_deriv = jax.jit(self._param_deriv_impl)

    def _build_free_dof_map(self):
        """Build mapping from global free DOFs to local element DOFs."""
        # Global-to-local index map: global_to_free[global_dof] = local_idx
        # (only for free DOFs; constrained DOFs map to -1)
        n_dof = self.mesh.n_dof
        free_dofs = self.mesh.free_dofs
        self.n_free = len(free_dofs)

        global_to_free = -np.ones(n_dof, dtype=np.int32)
        global_to_free[free_dofs] = np.arange(self.n_free, dtype=np.int32)
        self._global_to_free = global_to_free  # keep for sparse assembly

        # For each element DOF, which free-DOF index does it correspond to?
        # -1 if constrained
        self.elem_free_map = jnp.array(global_to_free[self.mesh.elem_dofs_np])
        # Shape: (n_elems, 24)

        # Boolean mask: which element DOFs are free?
        self.elem_free_mask = jnp.array(
            global_to_free[self.mesh.elem_dofs_np] >= 0)
        # Shape: (n_elems, 24)

    def _build_coupled_dof_map(self):
        """Build mapping for the coupled system (Schumacher Sec IV-D).

        The coupled DOF vector is (u_free, d) where d is a single scalar
        interface displacement shared by all moving_dofs_x.  The map has
        size n_coupled = n_free + 1.
        """
        n_dof = self.mesh.n_dof
        free_dofs = self.mesh.free_dofs
        moving_x = self.mesh.moving_dofs_x

        self.n_coupled = self.n_free + 1

        global_to_coupled = -np.ones(n_dof, dtype=np.int32)
        global_to_coupled[free_dofs] = np.arange(self.n_free, dtype=np.int32)
        global_to_coupled[moving_x] = self.n_free  # all -> single d DOF
        self._global_to_coupled = global_to_coupled  # keep for sparse assembly

        self.elem_coupled_map = jnp.array(
            global_to_coupled[self.mesh.elem_dofs_np])   # (nE, 24)
        self.elem_coupled_mask = jnp.array(
            global_to_coupled[self.mesh.elem_dofs_np] >= 0)  # (nE, 24)

        # Float mask for moving_x DOFs within elements (for K_dd)
        is_moving_x = np.zeros(n_dof, dtype=np.float64)
        is_moving_x[moving_x] = 1.0
        self.elem_moving_mask = jnp.array(
            is_moving_x[self.mesh.elem_dofs_np])  # (nE, 24)

    # ------------------------------------------------------------------
    #  Pre-compute COO indices for sparse matrix assembly
    # ------------------------------------------------------------------
    def _precompute_sparse_indices(self):
        """Pre-compute COO row/col/value-index arrays for sparse assembly.

        Called once during __init__.  The sparsity pattern is fixed for a
        given mesh; only the values change at each Newton iteration.
        """
        mesh = self.mesh
        nE = mesh.n_elems
        nd = mesh.dofs_per_elem

        # All (element, local_i, local_j) combinations
        e_idx = np.repeat(np.arange(nE), nd * nd)
        i_idx = np.tile(np.repeat(np.arange(nd), nd), nE)
        j_idx = np.tile(np.arange(nd), nE * nd)

        # --- Free-DOF system ---
        elem_free_np = self._global_to_free[mesh.elem_dofs_np]  # (nE, nd)
        rows_f = elem_free_np[e_idx, i_idx]
        cols_f = elem_free_np[e_idx, j_idx]
        mask_f = (rows_f >= 0) & (cols_f >= 0)
        self._coo_rows_free = rows_f[mask_f]
        self._coo_cols_free = cols_f[mask_f]
        self._coo_elem_free = e_idx[mask_f]
        self._coo_i_free = i_idx[mask_f]
        self._coo_j_free = j_idx[mask_f]

        # --- Coupled system ---
        elem_coupled_np = self._global_to_coupled[mesh.elem_dofs_np]  # (nE, nd)
        rows_c = elem_coupled_np[e_idx, i_idx]
        cols_c = elem_coupled_np[e_idx, j_idx]
        mask_c = (rows_c >= 0) & (cols_c >= 0)
        self._coo_rows_coupled = rows_c[mask_c]
        self._coo_cols_coupled = cols_c[mask_c]
        self._coo_elem_coupled = e_idx[mask_c]
        self._coo_i_coupled = i_idx[mask_c]
        self._coo_j_coupled = j_idx[mask_c]

        # --- Solve-DOF system (free + moving_x, for force-controlled) ---
        solve_dofs = np.sort(np.concatenate(
            [mesh.free_dofs, mesh.moving_dofs_x]))
        self._solve_dofs = solve_dofs
        self._n_solve = len(solve_dofs)
        global_to_solve = -np.ones(mesh.n_dof, dtype=np.int32)
        global_to_solve[solve_dofs] = np.arange(
            self._n_solve, dtype=np.int32)

        elem_solve_np = global_to_solve[mesh.elem_dofs_np]
        rows_s = elem_solve_np[e_idx, i_idx]
        cols_s = elem_solve_np[e_idx, j_idx]
        mask_s = (rows_s >= 0) & (cols_s >= 0)
        self._coo_rows_solve = rows_s[mask_s]
        self._coo_cols_solve = cols_s[mask_s]
        self._coo_elem_solve = e_idx[mask_s]
        self._coo_i_solve = i_idx[mask_s]
        self._coo_j_solve = j_idx[mask_s]

        # --- Pre-compute CSR structures for direct assembly (skip COO→CSR) ---
        self._precompute_csr('free', self._coo_rows_free,
                             self._coo_cols_free, self.n_free)
        self._precompute_csr('coupled', self._coo_rows_coupled,
                             self._coo_cols_coupled, self.n_coupled)
        self._precompute_csr('solve', self._coo_rows_solve,
                             self._coo_cols_solve, self._n_solve)

    def _precompute_csr(self, name, coo_rows, coo_cols, n):
        """Build CSR structure and COO-to-CSR mapping for a DOF system.

        Stores _csr_indptr_{name}, _csr_indices_{name},
        _coo_to_csr_{name}, _csr_nnz_{name} on self.
        """
        template = sp.coo_matrix(
            (np.ones(len(coo_rows), dtype=np.float64),
             (coo_rows, coo_cols)),
            shape=(n, n)).tocsr()
        setattr(self, f'_csr_indptr_{name}', template.indptr.copy())
        setattr(self, f'_csr_indices_{name}', template.indices.copy())
        setattr(self, f'_csr_nnz_{name}', template.nnz)

        # Map each COO entry to its position in CSR data array
        # (fully vectorised using flat-key binary search)
        indptr = template.indptr
        indices = template.indices
        # Build sorted flat keys for the CSR entries: row * n + col
        csr_rows_expanded = np.repeat(np.arange(n), np.diff(indptr))
        csr_flat = csr_rows_expanded.astype(np.int64) * n + indices
        # csr_flat is already sorted (rows ascending, cols sorted per row)
        coo_flat = coo_rows.astype(np.int64) * n + coo_cols
        coo_to_csr = np.searchsorted(csr_flat, coo_flat).astype(np.int64)
        setattr(self, f'_coo_to_csr_{name}', coo_to_csr)

    # ------------------------------------------------------------------
    #  Static condensation for Q2 elements
    # ------------------------------------------------------------------
    def _setup_static_condensation(self):
        """Pre-compute data structures for static condensation.

        For Q2 (27-node) hex elements, each element has one interior node
        (node 13, at the centre of the 3x3x3 lattice) with 3 DOFs that
        belong exclusively to that element.  Condensing these out at the
        element level reduces the global system by nE*3 DOFs.
        """
        mesh = self.mesh
        nE = mesh.n_elems
        nd = mesh.dofs_per_elem  # 81

        # Local DOF indices of the interior node (node 13, DOFs 39-41)
        self._sc_ii = np.array([39, 40, 41])
        self._sc_bb = np.array([i for i in range(nd) if i not in [39, 40, 41]])
        assert len(self._sc_bb) == 78

        # Condensed element DOF maps (boundary DOFs only)
        self._elem_dofs_condensed = mesh.elem_dofs_np[:, self._sc_bb]  # (nE,78)

        # Interior global DOFs for recovery
        self._sc_interior_global = mesh.elem_dofs_np[:, self._sc_ii]  # (nE,3)

        # ---- Reduced coupled DOF system ----
        # Only condense interior nodes whose ALL 3 DOFs are truly free
        # (not moving_x, not fixed).  Near-boundary elements have interior
        # nodes in the bond zone whose x-DOF maps to the interface DOF.
        interior_coupled = self._global_to_coupled[
            self._sc_interior_global]  # (nE, 3)
        # A DOF is "truly free" if its coupled index is in [0, n_free-1]
        all_free = np.all(
            (interior_coupled >= 0) & (interior_coupled < self.n_free),
            axis=1)  # (nE,) bool
        n_condensable = int(np.sum(all_free))

        if n_condensable < nE:
            # Some interior nodes are on the boundary — disable
            # condensation to keep the implementation simple.
            self._use_condensation = False
            print(f"  Static condensation: disabled "
                  f"({nE - n_condensable}/{nE} elements have "
                  f"non-free interior nodes)")
            return

        # All interior nodes are condensable
        condensable_coupled = interior_coupled.ravel()
        self._sc_interior_coupled = np.unique(condensable_coupled)
        n_interior_c = len(self._sc_interior_coupled)
        self.n_reduced = self.n_coupled - n_interior_c

        # Mapping: coupled -> reduced (-1 for interior DOFs)
        is_interior = np.zeros(self.n_coupled, dtype=bool)
        is_interior[self._sc_interior_coupled] = True
        self._sc_coupled_to_reduced = -np.ones(self.n_coupled, dtype=np.int32)
        reduced_idx = 0
        for c in range(self.n_coupled):
            if not is_interior[c]:
                self._sc_coupled_to_reduced[c] = reduced_idx
                reduced_idx += 1
        assert reduced_idx == self.n_reduced

        # Reverse mapping: reduced -> coupled
        self._sc_reduced_to_coupled = np.where(~is_interior)[0].astype(
            np.int32)

        # The interface DOF (last in coupled) should be a boundary DOF
        self._sc_d_reduced = int(
            self._sc_coupled_to_reduced[self.n_free])
        assert self._sc_d_reduced >= 0, "Interface DOF is interior?!"

        # ---- Assembly indices for condensed system ----
        elem_coupled_c = self._global_to_coupled[self._elem_dofs_condensed]
        elem_reduced_c = np.where(
            elem_coupled_c >= 0,
            self._sc_coupled_to_reduced[elem_coupled_c],
            -1)

        nd_c = 78
        e_idx = np.repeat(np.arange(nE), nd_c * nd_c)
        i_idx = np.tile(np.repeat(np.arange(nd_c), nd_c), nE)
        j_idx = np.tile(np.arange(nd_c), nE * nd_c)
        rows_r = elem_reduced_c[e_idx, i_idx]
        cols_r = elem_reduced_c[e_idx, j_idx]
        mask_r = (rows_r >= 0) & (cols_r >= 0)
        self._coo_rows_reduced = rows_r[mask_r]
        self._coo_cols_reduced = cols_r[mask_r]
        self._coo_elem_reduced = e_idx[mask_r]
        self._coo_i_reduced = i_idx[mask_r]
        self._coo_j_reduced = j_idx[mask_r]

        self._precompute_csr('reduced', self._coo_rows_reduced,
                             self._coo_cols_reduced, self.n_reduced)

        # Assembly indices for condensed element forces → reduced residual
        # fe_c has shape (nE, 78); we scatter-add into reduced residual
        self._sc_fe_to_reduced = elem_reduced_c  # (nE, 78)

        # Pre-compute mapping for interior DOF recovery (scatter du_i → x)
        interior_coupled_flat = self._global_to_coupled[
            self._sc_interior_global.ravel()]
        # Filter valid entries (should all be valid for interior nodes)
        mask_valid_flat = interior_coupled_flat >= 0
        self._sc_interior_coupled_flat = interior_coupled_flat[mask_valid_flat]
        self._sc_interior_ravel_mask = mask_valid_flat

    def _static_condense(self, Ke_np, fe_np):
        """Condense interior DOFs out of element stiffness and force.

        Parameters
        ----------
        Ke_np : (nE, 81, 81) element stiffness matrices (numpy)
        fe_np : (nE, 81) element force vectors (numpy)

        Returns
        -------
        Ke_c     : (nE, 78, 78) condensed element stiffness
        fe_c     : (nE, 78) condensed element force
        K_ii_inv : (nE, 3, 3) inverse of interior block (for recovery)
        K_ib     : (nE, 3, 78) interior-boundary coupling (for recovery)
        """
        ii = self._sc_ii
        bb = self._sc_bb
        K_bb = Ke_np[:, bb][:, :, bb]   # (nE, 78, 78)
        K_bi = Ke_np[:, bb][:, :, ii]   # (nE, 78, 3)
        K_ib = Ke_np[:, ii][:, :, bb]   # (nE, 3, 78)
        K_ii = Ke_np[:, ii][:, :, ii]   # (nE, 3, 3)
        f_b = fe_np[:, bb]              # (nE, 78)
        f_i = fe_np[:, ii]              # (nE, 3)

        K_ii_inv = np.linalg.inv(K_ii)            # (nE, 3, 3)
        K_bi_Kii_inv = K_bi @ K_ii_inv            # (nE, 78, 3)

        Ke_c = K_bb - K_bi_Kii_inv @ K_ib         # (nE, 78, 78)
        fe_c = f_b - (K_bi_Kii_inv @ f_i[..., None]).squeeze(-1)

        return Ke_c, fe_c, K_ii_inv, K_ib

    def _assemble_reduced(self, Ke_c_np):
        """Assemble condensed element stiffnesses into reduced system."""
        return self._assemble_csr(Ke_c_np, 'reduced', self.n_reduced)

    def _assemble_reduced_residual(self, fe_c_np, f_step):
        """Assemble condensed element forces into reduced residual vector.

        Returns (n_reduced,) residual with external force at interface DOF.
        """
        r = np.zeros(self.n_reduced)
        fe_map = self._sc_fe_to_reduced  # (nE, 78)
        mask = fe_map >= 0
        np.add.at(r, fe_map[mask], fe_c_np[mask])
        r[self._sc_d_reduced] -= f_step
        return r

    def _recover_interior_dofs(self, du_reduced, K_ii_inv, K_ib, fe_np):
        """Recover interior DOF increments after solving the reduced system.

        du_interior[e] = -K_ii_inv[e] @ (K_ib[e] @ du_b[e] + f_i[e])

        Returns (nE, 3) interior DOF increments.
        """
        ii = self._sc_ii
        fe_map = self._sc_fe_to_reduced  # (nE, 78)

        # Gather boundary du for each element (vectorised)
        du_b = np.where(fe_map >= 0, du_reduced[np.maximum(fe_map, 0)], 0.0)

        f_i = fe_np[:, ii]  # (nE, 3)
        rhs = (K_ib @ du_b[..., None]).squeeze(-1) + f_i  # (nE, 3)
        du_i = -(K_ii_inv @ rhs[..., None]).squeeze(-1)    # (nE, 3)
        return du_i

    # ------------------------------------------------------------------
    #  Compute deformation gradients at all quadrature points
    # ------------------------------------------------------------------
    def _all_F(self, u):
        """Deformation gradients at all elements and quadrature points.

        Returns F: (n_elems, 8, 3, 3)
        """
        x = self.mesh.X + u.reshape(-1, 3)
        xe = x[self.mesh.elems]
        x_xi = jnp.einsum('eai, qaj -> eqij', xe, self.mesh.dN_dxi)
        F = jnp.einsum('eqij, eqjk -> eqik', x_xi, self.mesh.Xinv_ref)
        return F

    # ------------------------------------------------------------------
    #  Global internal force vector (vectorised assembly)
    # ------------------------------------------------------------------
    def _global_force_impl(self, u, params):
        """Internal force vector (pure implementation for JIT)."""
        F_all = self._all_F(u)
        P_all = self.mat.pk1_batch(F_all, params)
        dN_dX = self.mesh.dN_dX
        qw = self.mesh.qw

        fe = jnp.einsum('eqam, eqim, eq -> eai', dN_dX, P_all, qw)
        nd = self.mesh.dofs_per_elem
        fe_flat = fe.reshape(self.mesh.n_elems, nd)

        f_int = jnp.zeros(self.mesh.n_dof).at[self.mesh.elem_dofs].add(fe_flat)
        return f_int

    def global_force(self, u, params):
        """Internal force vector, shape (n_dof,)."""
        return self._jit_global_force(u, params)

    # ------------------------------------------------------------------
    #  Element stiffness matrices (for assembled mode + preconditioner)
    # ------------------------------------------------------------------
    def _element_stiffnesses(self, u, params):
        """Compute per-element stiffness matrices.

        Returns
        -------
        Ke_all : (n_elems, nd, nd)  where nd = dofs_per_elem
        """
        F_all = self._all_F(u)
        C_all = self.mat.dpk1_dF_batch(F_all, params)
        dN_dX = self.mesh.dN_dX
        qw = self.mesh.qw
        nE = self.mesh.n_elems
        nd = self.mesh.dofs_per_elem

        # Two-step einsum for stiffness
        BK = jnp.einsum('eqimjn, eqbn -> eqbimj', C_all, dN_dX)
        Ke = jnp.einsum('eqam, eqbimj, eq -> eaibj', dN_dX, BK, qw)
        Ke_flat = Ke.reshape(nE, nd, nd)
        return Ke_flat

    # ------------------------------------------------------------------
    #  Combined: force + element stiffnesses (avoid recomputing F)
    # ------------------------------------------------------------------
    def _force_and_Ke_impl(self, u, params):
        """Element forces + stiffnesses (pure implementation for JIT).

        Returns (fe_flat, Ke_flat) — element-level quantities only.
        Global force assembly is done by the caller outside JIT.
        """
        F_all = self._all_F(u)
        P_all = self.mat.pk1_batch(F_all, params)
        C_all = self.mat.dpk1_dF_batch(F_all, params)
        dN_dX = self.mesh.dN_dX
        qw = self.mesh.qw
        nE = self.mesh.n_elems
        nd = self.mesh.dofs_per_elem

        # Force
        fe = jnp.einsum('eqam, eqim, eq -> eai', dN_dX, P_all, qw)
        fe_flat = fe.reshape(nE, nd)

        # Stiffness
        BK = jnp.einsum('eqimjn, eqbn -> eqbimj', C_all, dN_dX)
        Ke = jnp.einsum('eqam, eqbimj, eq -> eaibj', dN_dX, BK, qw)
        Ke_flat = Ke.reshape(nE, nd, nd)

        return fe_flat, Ke_flat

    def _force_and_element_stiffnesses(self, u, params):
        """Compute both internal force and per-element stiffness.

        Returns
        -------
        f_int  : (n_dof,) internal force
        Ke_all : (n_elems, nd, nd) element stiffness matrices
        """
        fe_all, Ke_all = self._jit_force_and_Ke(u, params)
        f_int = jnp.zeros(self.mesh.n_dof).at[
            self.mesh.elem_dofs].add(fe_all)
        return f_int, Ke_all

    def _force_stiffness_and_elem_forces(self, u, params):
        """Compute global force, element stiffness AND element forces.

        Returns
        -------
        f_int  : (n_dof,) global internal force
        Ke_all : (n_elems, nd, nd) element stiffness matrices
        fe_all : (n_elems, nd) element force vectors
        """
        fe_all, Ke_all = self._jit_force_and_Ke(u, params)
        f_int = jnp.zeros(self.mesh.n_dof).at[
            self.mesh.elem_dofs].add(fe_all)
        return f_int, Ke_all, fe_all

    # ------------------------------------------------------------------
    #  Global stiffness-vector product (element-by-element, for CG)
    # ------------------------------------------------------------------
    def _stiffness_matvec_free(self, Ke_all, v_free):
        """Compute K_ff @ v_free via element-by-element multiplication.

        Parameters
        ----------
        Ke_all  : (n_elems, 24, 24) element stiffness matrices
        v_free  : (n_free,) vector in free-DOF space

        Returns
        -------
        Kv_free : (n_free,) result
        """
        # Gather: for each element DOF, get the corresponding free-DOF value
        # elem_free_map: (nE, 24) -- index into v_free, -1 if constrained
        # We pad v_free with a 0 at the end for safe indexing of -1
        v_padded = jnp.concatenate([v_free, jnp.zeros(1)])
        # Map -1 -> last index (which is 0)
        safe_map = jnp.where(self.elem_free_map >= 0,
                             self.elem_free_map,
                             self.n_free)
        v_e = v_padded[safe_map]  # (nE, 24)
        # Zero out constrained DOFs
        v_e = v_e * self.elem_free_mask  # (nE, 24)

        # Element matvec
        Kv_e = jnp.einsum('eij, ej -> ei', Ke_all, v_e)  # (nE, 24)

        # Scatter-add into free-DOF space (only free DOFs)
        Kv_e_masked = Kv_e * self.elem_free_mask
        Kv_free = jnp.zeros(self.n_free + 1).at[safe_map].add(Kv_e_masked)
        return Kv_free[:self.n_free]

    # ------------------------------------------------------------------
    #  Jacobi preconditioner (diagonal of K_ff)
    # ------------------------------------------------------------------
    def _jacobi_precond(self, Ke_all):
        """Extract diagonal of K_ff from element stiffness matrices.

        Returns diag_K_ff: (n_free,) diagonal entries.
        """
        # Diagonal of Ke: Ke_all[:, i, i] for i in 0..23
        Ke_diag = jnp.diagonal(Ke_all, axis1=1, axis2=2)  # (nE, 24)
        Ke_diag_masked = Ke_diag * self.elem_free_mask

        safe_map = jnp.where(self.elem_free_map >= 0,
                             self.elem_free_map,
                             self.n_free)
        diag_K = jnp.zeros(self.n_free + 1).at[safe_map].add(Ke_diag_masked)
        return diag_K[:self.n_free]

    # ------------------------------------------------------------------
    #  CG solve with Jacobi preconditioner
    # ------------------------------------------------------------------
    def _cg_solve(self, Ke_all, rhs_free, tol=1e-8, maxiter=1000):
        """Solve K_ff @ x = rhs_free using CG with Jacobi preconditioner.

        Returns
        -------
        x : (n_free,) solution
        info : 0 if converged
        """
        matvec = lambda v: self._stiffness_matvec_free(Ke_all, v)

        # Jacobi preconditioner
        diag_K = self._jacobi_precond(Ke_all)
        inv_diag = 1.0 / jnp.maximum(jnp.abs(diag_K), 1e-30)
        precond = lambda v: inv_diag * v

        x, info = jax_cg(matvec, rhs_free, tol=tol, maxiter=maxiter,
                         M=precond)
        # JAX CG returns info=None on success, or an int > 0 on failure
        return x, 0 if info is None else info

    # ------------------------------------------------------------------
    #  Coupled system: matvec  (Schumacher Sec IV-D)
    # ------------------------------------------------------------------
    def _coupled_matvec(self, Ke_all, v_coupled):
        """Compute K_coupled @ v_coupled element-by-element.

        The coupled DOF vector is (v_free, v_d).  All moving_dofs_x share
        the single scalar v_d.  Zero-constrained DOFs are excluded.

        Parameters
        ----------
        Ke_all    : (n_elems, 24, 24)
        v_coupled : (n_coupled,)   where n_coupled = n_free + 1

        Returns
        -------
        Kv_coupled : (n_coupled,)
        """
        v_padded = jnp.concatenate([v_coupled, jnp.zeros(1)])
        safe_map = jnp.where(self.elem_coupled_map >= 0,
                             self.elem_coupled_map,
                             self.n_coupled)
        v_e = v_padded[safe_map] * self.elem_coupled_mask   # (nE, 24)

        Kv_e = jnp.einsum('eij, ej -> ei', Ke_all, v_e)    # (nE, 24)
        Kv_masked = Kv_e * self.elem_coupled_mask

        Kv = jnp.zeros(self.n_coupled + 1).at[safe_map].add(Kv_masked)
        return Kv[:self.n_coupled]

    # ------------------------------------------------------------------
    #  Coupled system: Jacobi preconditioner
    # ------------------------------------------------------------------
    def _coupled_jacobi_precond(self, Ke_all):
        """Diagonal of K_coupled for the Jacobi preconditioner.

        Free-DOF entries are the usual assembled diagonal.
        The d-d entry is  1^T K_mm 1  (sum of ALL entries of the
        moving_x-moving_x block), not just the diagonal of K_mm.
        """
        # Free-DOF diagonal via scatter (identical to _jacobi_precond)
        Ke_diag = jnp.diagonal(Ke_all, axis1=1, axis2=2)       # (nE, 24)
        Ke_diag_masked = Ke_diag * self.elem_coupled_mask

        safe_map = jnp.where(self.elem_coupled_map >= 0,
                             self.elem_coupled_map,
                             self.n_coupled)
        diag_K = jnp.zeros(self.n_coupled + 1).at[safe_map].add(
            Ke_diag_masked)
        diag_coupled = diag_K[:self.n_coupled]

        # Fix the d-d entry:  K_dd = sum_e sum_{i,j both moving_x} Ke[e,i,j]
        K_dd = jnp.einsum('eij, ei, ej ->', Ke_all,
                          self.elem_moving_mask, self.elem_moving_mask)
        diag_coupled = diag_coupled.at[self.n_free].set(K_dd)
        return diag_coupled

    # ------------------------------------------------------------------
    #  Coupled CG solve
    # ------------------------------------------------------------------
    def _coupled_cg_solve(self, Ke_all, rhs_coupled, tol=1e-8, maxiter=1000):
        """Solve K_coupled @ x = rhs using CG + Jacobi preconditioner.

        Returns (x, info) where info == 0 means converged.
        """
        matvec = lambda v: self._coupled_matvec(Ke_all, v)

        diag_K = self._coupled_jacobi_precond(Ke_all)
        inv_diag = 1.0 / jnp.maximum(jnp.abs(diag_K), 1e-30)
        precond = lambda v: inv_diag * v

        x, info = jax_cg(matvec, rhs_coupled, tol=tol, maxiter=maxiter,
                         M=precond)
        return x, 0 if info is None else info

    # ------------------------------------------------------------------
    #  Sparse matrix assembly (for direct solver)
    # ------------------------------------------------------------------
    def _assemble_csr(self, Ke_all_np, name, n):
        """Assemble global stiffness directly into pre-allocated CSR.

        Uses pre-computed COO-to-CSR mapping to scatter-add element values
        directly into the CSR data array, skipping COO→CSR conversion.
        """
        coo_elem = getattr(self, f'_coo_elem_{name}')
        coo_i = getattr(self, f'_coo_i_{name}')
        coo_j = getattr(self, f'_coo_j_{name}')
        coo_to_csr = getattr(self, f'_coo_to_csr_{name}')
        nnz = getattr(self, f'_csr_nnz_{name}')
        indptr = getattr(self, f'_csr_indptr_{name}')
        indices = getattr(self, f'_csr_indices_{name}')

        data = np.zeros(nnz, dtype=np.float64)
        vals = Ke_all_np[coo_elem, coo_i, coo_j]
        np.add.at(data, coo_to_csr, vals)
        return sp.csr_matrix((data, indices, indptr), shape=(n, n),
                             copy=False)

    def _assemble_free(self, Ke_all_np):
        """Assemble global stiffness K_ff as CSR from element stiffnesses."""
        return self._assemble_csr(Ke_all_np, 'free', self.n_free)

    def _assemble_coupled(self, Ke_all_np):
        """Assemble global stiffness K_coupled as CSR from element stiffnesses."""
        return self._assemble_csr(Ke_all_np, 'coupled', self.n_coupled)

    def _assemble_solve(self, Ke_all_np):
        """Assemble global stiffness for solve DOFs (free + moving_x)."""
        return self._assemble_csr(Ke_all_np, 'solve', self._n_solve)

    # ------------------------------------------------------------------
    #  Direct sparse solvers
    # ------------------------------------------------------------------
    def _direct_solve_free(self, Ke_all, rhs_free):
        """Solve K_ff @ x = rhs_free using sparse direct solver (SuperLU).

        Returns
        -------
        x    : (n_free,) solution (JAX array)
        info : 0  (always; direct solver either succeeds or raises)
        """
        Ke_np = np.asarray(Ke_all)
        K = self._assemble_free(Ke_np)
        rhs_np = np.asarray(rhs_free)
        lu = splu(K.tocsc())
        x = lu.solve(rhs_np)
        return jnp.array(x), 0

    def _direct_solve_coupled(self, Ke_all, rhs_coupled, lu_cached=None):
        """Solve K_coupled @ x = rhs using sparse direct solver.

        Parameters
        ----------
        lu_cached : SuperLU factorization object (optional).  When provided,
                    skip assembly + factorization and use cached factors
                    for back-substitution only.

        Returns
        -------
        x    : (n_coupled,) solution (JAX array)
        info : 0
        """
        rhs_np = np.asarray(rhs_coupled)
        if lu_cached is not None:
            x = lu_cached.solve(rhs_np)
        else:
            Ke_np = np.asarray(Ke_all)
            K = self._assemble_coupled(Ke_np)
            lu = splu(K.tocsc())
            x = lu.solve(rhs_np)
        return jnp.array(x), 0

    def _direct_solve_solve(self, Ke_all, rhs):
        """Solve K_solve @ x = rhs using sparse direct solver (SuperLU).

        For the force-controlled solver (free + moving_x DOFs).

        Returns
        -------
        x    : (n_solve,) solution (JAX array)
        info : 0
        """
        Ke_np = np.asarray(Ke_all)
        K = self._assemble_solve(Ke_np)
        rhs_np = np.asarray(rhs)
        lu = splu(K.tocsc())
        x = lu.solve(rhs_np)
        return jnp.array(x), 0

    # ------------------------------------------------------------------
    #  Parameter Jacobian in coupled DOF space
    # ------------------------------------------------------------------
    def global_force_param_deriv_coupled(self, u, params):
        """df_int/dp projected into coupled DOF space.

        Returns (n_coupled, n_params).
        """
        dfint_dp = self.global_force_param_deriv(u, params)   # (n_dof, n_p)
        dfint_free = dfint_dp[self.mesh.free_dofs]            # (n_free, n_p)
        dfint_d = jnp.sum(dfint_dp[self.mesh.moving_dofs_x],
                          axis=0, keepdims=True)              # (1, n_p)
        return jnp.concatenate([dfint_free, dfint_d], axis=0)

    def global_force_param_deriv_coupled_batched(self, u_all, params,
                                                  chunk_size=None):
        """Batched df_int/dp over multiple displacement states.

        Processes samples in chunks to avoid GPU OOM when vmapping
        jacfwd over many samples at once.

        Parameters
        ----------
        u_all : list of (n_dof,) arrays, one per sample
        params : (n_params,) shared material parameters
        chunk_size : int or None
            Number of samples to process per vmap chunk.  If None,
            auto-selects based on mesh size to stay under ~8 GB.

        Returns
        -------
        list of (n_coupled, n_params) arrays
        """
        if chunk_size is None:
            # Empirical: 64 elems + 421 params -> chunk=4 fits in ~2 GB.
            # 288 elems + 421 params -> chunk=4 used ~12 GB (OK on 40GB).
            # 512 elems + 421 params -> chunk=4 OOM'd at 26.5 GiB.
            # Scale linearly: chunk = max(1, 4 * 64 / n_elems)
            n_elems = self.mesh.n_elems
            chunk_size = max(1, int(256 / n_elems))
            chunk_size = min(chunk_size, 4)
        free = self.mesh.free_dofs
        moving = self.mesh.moving_dofs_x
        n_samples = len(u_all)

        # JIT-compiled single-sample param Jacobian + projection
        @jax.jit
        def _single_coupled_jac(u_single):
            dfint_dp = self._param_deriv_impl(u_single, params)
            dfint_free = dfint_dp[free]                    # (n_free, n_p)
            dfint_d = jnp.sum(dfint_dp[moving], axis=0,
                              keepdims=True)               # (1, n_p)
            return jnp.concatenate([dfint_free, dfint_d],
                                   axis=0)                 # (n_coupled, n_p)

        results = []
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            chunk = u_all[start:end]
            if len(chunk) > 1:
                u_chunk = jnp.stack(chunk)
                chunk_out = jax.vmap(_single_coupled_jac)(u_chunk)
                for i in range(chunk_out.shape[0]):
                    results.append(chunk_out[i])
            else:
                results.append(_single_coupled_jac(chunk[0]))

        return results

    # ==================================================================
    #  Newton solver: coupled force-controlled  (Schumacher Sec IV-D)
    # ==================================================================
    def solve_equilibrium_coupled(self, params, f_applied,
                                  u_init=None, tol=1e-6, max_iter=50,
                                  n_load_steps=1, verbose=False,
                                  skip_lu_cache=False,
                                  reuse_Ke=None):
        """Force-controlled solve with single-d interface coupling.

        All moving_dofs_x share a single displacement d.  The applied
        force f_applied is a scalar distributed to that single DOF.

        Parameters
        ----------
        reuse_Ke : (n_elems, nd, nd) array or None
            If provided, use this stiffness matrix for the first Newton
            iteration instead of calling dpk1_dF_batch.  Subsequent
            iterations recompute normally.  This saves one expensive
            material tangent evaluation when the parameters changed
            only slightly.

        Returns
        -------
        u         : (n_dof,) full displacement field
        d_sim     : float, scalar interface displacement
        converged : bool
        Ke_last   : (n_elems, nd, nd) element stiffnesses at equilibrium
                    (returned for reuse in adjoint gradient computation)
        timing    : dict with cumulative timing breakdown (seconds)
        lu_last   : SuperLU factorization of the last coupled stiffness
                    matrix (for reuse in adjoint solve, avoids re-factorize)
        """
        mesh = self.mesh
        n_dof = mesh.n_dof
        free_dofs = mesh.free_dofs
        moving_x = mesh.moving_dofs_x

        u = jnp.array(u_init) if u_init is not None else jnp.zeros(n_dof)

        # Timing accumulators
        t_elem = 0.0   # element stiffness + force (GPU)
        t_xfer = 0.0   # GPU → CPU transfer
        t_solve = 0.0  # sparse assembly + direct solve (CPU)
        t_ls = 0.0     # line search
        n_newton = 0

        converged = False
        Ke_last = None
        lu_last = None
        # Preconditioned CG state (Approach 4)
        lu_precond = None      # LU factor from first Newton step
        lu_precond_r = None    # Same for reduced system
        prev_du = None         # Previous Newton step's du (warm-start CG)
        prev_du_r = None
        for step in range(1, n_load_steps + 1):
            # Reset preconditioner at each load step
            lu_precond = None
            lu_precond_r = None
            prev_du = None
            prev_du_r = None
            frac = step / n_load_steps
            f_step = f_applied * frac

            for it in range(max_iter):
                # --- Element computation (GPU) ---
                t0 = _time.perf_counter()
                # Quasi-Newton: reuse Ke on first iteration if provided
                if (reuse_Ke is not None and it == 0
                        and step == 1 and not self._use_condensation):
                    # Only compute force (pk1_batch), skip tangent
                    f_int = self.global_force(u, params)
                    Ke_all = reuse_Ke
                    reuse_Ke = None  # Only reuse once
                elif self._use_condensation:
                    f_int, Ke_all, fe_all = \
                        self._force_stiffness_and_elem_forces(u, params)
                else:
                    f_int, Ke_all = \
                        self._force_and_element_stiffnesses(u, params)
                Ke_last = Ke_all
                t1 = _time.perf_counter()

                # --- GPU→CPU transfer (single sync point) ---
                f_int_np = np.asarray(f_int)
                Ke_np = np.asarray(Ke_all)
                if self._use_condensation:
                    fe_np = np.asarray(fe_all)
                t2 = _time.perf_counter()

                t_elem += t1 - t0
                t_xfer += t2 - t1

                # Coupled residual (CPU) — for convergence check
                r_free = f_int_np[free_dofs]
                r_d = float(np.sum(f_int_np[moving_x]) - f_step)
                rhs = np.concatenate([r_free, [r_d]])
                rn = float(np.linalg.norm(rhs))

                if verbose and n_load_steps > 1:
                    print(f"  Step {step}/{n_load_steps} Newton it {it}: "
                          f"|r| = {rn:.3e}")
                elif verbose:
                    print(f"  Newton it {it}: |r| = {rn:.3e}")
                if rn < tol:
                    converged = True
                    break

                # --- Sparse assembly + solve (CPU) ---
                t3 = _time.perf_counter()
                try:
                    if self._use_condensation:
                        # Static condensation: solve reduced system
                        Ke_c, fe_c, K_ii_inv, K_ib = \
                            self._static_condense(Ke_np, fe_np)
                        K_r = self._assemble_reduced(Ke_c)
                        r_r = self._assemble_reduced_residual(
                            fe_c, f_step)

                        # Preconditioned CG when residual is large
                        use_cg_r = (lu_precond_r is not None
                                    and rn > 1000 * tol)
                        if use_cg_r:
                            n_r = self.n_reduced
                            M = LinearOperator(
                                (n_r, n_r),
                                matvec=lu_precond_r.solve)
                            x_r, cg_info = scipy_cg(
                                K_r, -r_r, M=M, x0=prev_du_r,
                                rtol=1e-12, maxiter=10)
                            if cg_info != 0:
                                lu_r = splu(K_r.tocsc())
                                x_r = lu_r.solve(-r_r)
                                lu_precond_r = lu_r
                        else:
                            lu_r = splu(K_r.tocsc())
                            x_r = lu_r.solve(-r_r)
                            lu_precond_r = lu_r
                        prev_du_r = x_r.copy()

                        # Map reduced solution to coupled DOFs
                        x = np.zeros(self.n_coupled)
                        x[self._sc_reduced_to_coupled] = x_r
                        # Recover interior DOFs
                        du_i = self._recover_interior_dofs(
                            x_r, K_ii_inv, K_ib, fe_np)
                        x[self._sc_interior_coupled_flat] = \
                            du_i.ravel()[self._sc_interior_ravel_mask]
                        du_c = jnp.array(x)
                    else:
                        K = self._assemble_coupled(Ke_np)
                        # Preconditioned CG when residual is large
                        use_cg = (lu_precond is not None
                                  and rn > 1000 * tol)
                        if use_cg:
                            n_c = self.n_coupled
                            M = LinearOperator(
                                (n_c, n_c),
                                matvec=lu_precond.solve)
                            x_cg, cg_info = scipy_cg(
                                K, -rhs, M=M, x0=prev_du,
                                rtol=1e-12, maxiter=10)
                            if cg_info != 0:
                                # Fallback to full factorization
                                lu_last = splu(K.tocsc())
                                x_cg = lu_last.solve(-rhs)
                                lu_precond = lu_last
                            x = x_cg
                        else:
                            lu_last = splu(K.tocsc())
                            x = lu_last.solve(-rhs)
                            lu_precond = lu_last
                        prev_du = x.copy()
                        du_c = jnp.array(x)
                except Exception:
                    if verbose:
                        print("  Newton: linear solve failed")
                    converged = False
                    break
                t4 = _time.perf_counter()
                t_solve += t4 - t3
                n_newton += 1

                du_free = du_c[:self.n_free]
                dd = float(du_c[self.n_free])

                # --- Conditional line search (backtracking) ---
                t5 = _time.perf_counter()
                # Apply full Newton step
                u_trial = u.at[free_dofs].set(
                    u[free_dofs] + du_free)
                u_trial = u_trial.at[moving_x].set(
                    u[moving_x[0]] + dd)

                # Skip line search when residual is already small
                if rn < 100 * tol:
                    u = u_trial
                else:
                    # Evaluate trial residual
                    f_int_trial = self.global_force(u_trial, params)
                    f_trial_np = np.asarray(f_int_trial)
                    r_free_t = f_trial_np[free_dofs]
                    r_d_t = float(np.sum(f_trial_np[moving_x]) - f_step)
                    rn_trial = float(np.linalg.norm(
                        np.concatenate([r_free_t, [r_d_t]])))

                    # Only backtrack if residual increased by >10%
                    if rn_trial > 1.1 * rn:
                        alpha = 0.5
                        for ls in range(9):
                            u_trial = u.at[free_dofs].set(
                                u[free_dofs] + alpha * du_free)
                            u_trial = u_trial.at[moving_x].set(
                                u[moving_x[0]] + alpha * dd)

                            f_int_trial = self.global_force(u_trial, params)
                            f_trial_np = np.asarray(f_int_trial)
                            r_free_t = f_trial_np[free_dofs]
                            r_d_t = float(np.sum(f_trial_np[moving_x])
                                          - f_step)
                            rn_trial = float(np.linalg.norm(
                                np.concatenate([r_free_t, [r_d_t]])))
                            if rn_trial < rn or alpha < 0.01:
                                break
                            alpha *= 0.5
                    u = u_trial
                t6 = _time.perf_counter()
                t_ls += t6 - t5
            else:
                converged = False

            if not converged and step < n_load_steps:
                break

        d_sim = float(u[moving_x[0]])

        # Cache full coupled LU for adjoint reuse (one-time cost).
        # Always factorize at equilibrium since CG may have skipped
        # re-factorization during Newton iteration.
        if converged and Ke_last is not None and not skip_lu_cache:
            Ke_last_np = np.asarray(Ke_last)
            K_full = self._assemble_coupled(Ke_last_np)
            lu_last = splu(K_full.tocsc())

        timing = dict(elem=t_elem, xfer=t_xfer, solve=t_solve,
                      ls=t_ls, n_newton=n_newton)
        return u, d_sim, converged, Ke_last, timing, lu_last

    # ------------------------------------------------------------------
    #  Parameter Jacobian via autodiff
    # ------------------------------------------------------------------
    def _param_deriv_impl(self, u, params):
        """df_int/dp via autodiff (pure implementation for JIT)."""
        def force_fn(p):
            return self._global_force_impl(u, p)
        return jax.jacfwd(force_fn)(params)

    def global_force_param_deriv(self, u, params):
        """df_int/dp via autodiff, shape (n_dof, n_params)."""
        return self._jit_param_deriv(u, params)

    # ==================================================================
    #  Newton solver: displacement-controlled with load stepping
    # ==================================================================
    def solve_equilibrium_disp(self, params, applied_disp,
                               u_init=None, tol=1e-6, max_iter=50,
                               n_load_steps=1, verbose=False):
        """Displacement-controlled solve with incremental loading.

        Returns (u_eq, f_reaction, converged).
        """
        mesh = self.mesh
        n_dof = mesh.n_dof

        u = jnp.array(u_init) if u_init is not None else jnp.zeros(n_dof)
        free_dofs = mesh.free_dofs

        converged = False
        for step in range(1, n_load_steps + 1):
            frac = step / n_load_steps
            u = u.at[mesh.moving_dofs_x].set(applied_disp * frac)

            for it in range(max_iter):
                f_int, Ke_all = self._force_and_element_stiffnesses(u, params)

                # Single GPU→CPU transfer
                f_int_np = np.asarray(f_int)
                Ke_np = np.asarray(Ke_all)

                res_s = f_int_np[free_dofs]
                rn = float(np.linalg.norm(res_s))

                if verbose and n_load_steps > 1:
                    print(f"  Step {step}/{n_load_steps} Newton it {it}: |r| = {rn:.3e}")
                elif verbose:
                    print(f"  Newton it {it}: |r| = {rn:.3e}")
                if rn < tol:
                    converged = True
                    break

                try:
                    K = self._assemble_free(Ke_np)
                    lu = splu(K.tocsc())
                    x = lu.solve(-res_s)
                    du = jnp.array(x)
                except Exception:
                    if verbose:
                        print("  Newton: linear solve failed")
                    converged = False
                    break

                # Conditional line search (backtracking)
                u_trial = u.at[free_dofs].set(u[free_dofs] + du)

                if rn < 100 * tol:
                    u = u_trial
                else:
                    f_int_trial = self.global_force(u_trial, params)
                    f_trial_np = np.asarray(f_int_trial)
                    rn_trial = float(np.linalg.norm(f_trial_np[free_dofs]))

                    if rn_trial > 1.1 * rn:
                        alpha = 0.5
                        for ls in range(9):
                            u_trial = u.at[free_dofs].set(
                                u[free_dofs] + alpha * du)
                            f_int_trial = self.global_force(u_trial, params)
                            f_trial_np = np.asarray(f_int_trial)
                            rn_trial = float(np.linalg.norm(
                                f_trial_np[free_dofs]))
                            if rn_trial < rn or alpha < 0.01:
                                break
                            alpha *= 0.5
                    u = u_trial
            else:
                converged = False

            if not converged and step < n_load_steps:
                break

        f_int_final = self.global_force(u, params)
        f_reaction = float(jnp.sum(f_int_final[mesh.moving_dofs_x]))
        return u, f_reaction, converged

    # ==================================================================
    #  Newton solver: force-controlled
    # ==================================================================
    def solve_equilibrium(self, params, f_applied,
                          u_init=None, tol=1e-6, max_iter=50,
                          n_load_steps=1, verbose=False):
        """Force-controlled equilibrium solve with incremental loading.

        Returns (u_eq, d_sim, converged).
        """
        mesh = self.mesh
        n_dof = mesh.n_dof

        u = jnp.array(u_init) if u_init is not None else jnp.zeros(n_dof)

        solve_dofs = self._solve_dofs
        n_mov = len(mesh.moving_dofs_x)

        converged = False
        for step in range(1, n_load_steps + 1):
            frac = step / n_load_steps
            f_ext = jnp.zeros(n_dof).at[mesh.moving_dofs_x].set(
                (f_applied * frac) / n_mov)

            f_ext_np = np.asarray(f_ext)

            for it in range(max_iter):
                f_int, Ke_all = self._force_and_element_stiffnesses(u, params)

                # Single GPU→CPU transfer
                f_int_np = np.asarray(f_int)
                Ke_np = np.asarray(Ke_all)

                residual_np = f_int_np - f_ext_np
                res_s = residual_np[solve_dofs]
                rn = float(np.linalg.norm(res_s))

                if verbose and n_load_steps > 1:
                    print(f"  Step {step}/{n_load_steps} Newton it {it}: |r| = {rn:.3e}")
                elif verbose:
                    print(f"  Newton it {it}: |r| = {rn:.3e}")
                if rn < tol:
                    converged = True
                    break

                try:
                    K = self._assemble_solve(Ke_np)
                    lu = splu(K.tocsc())
                    x = lu.solve(-res_s)
                    du = jnp.array(x)
                except Exception:
                    if verbose:
                        print("  Newton: linear solve failed")
                    converged = False
                    break

                # Conditional line search (backtracking)
                u_trial = u.at[solve_dofs].set(u[solve_dofs] + du)

                if rn < 100 * tol:
                    u = u_trial
                else:
                    f_int_trial = self.global_force(u_trial, params)
                    f_trial_np = np.asarray(f_int_trial)
                    rn_trial = float(np.linalg.norm(
                        (f_trial_np - f_ext_np)[solve_dofs]))

                    if rn_trial > 1.1 * rn:
                        alpha = 0.5
                        for ls in range(9):
                            u_trial = u.at[solve_dofs].set(
                                u[solve_dofs] + alpha * du)
                            f_int_trial = self.global_force(u_trial, params)
                            f_trial_np = np.asarray(f_int_trial)
                            rn_trial = float(np.linalg.norm(
                                (f_trial_np - f_ext_np)[solve_dofs]))
                            if rn_trial < rn or alpha < 0.01:
                                break
                            alpha *= 0.5
                    u = u_trial
            else:
                converged = False

            if not converged and step < n_load_steps:
                break

        d_sim = float(jnp.mean(u[mesh.moving_dofs_x]))
        return u, d_sim, converged
