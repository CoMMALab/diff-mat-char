# Thrust 3 progress: a trustworthy objective, then the geometry result under controls

The method throughout is **piecewise-differentiable shape optimization with periodic
remeshing**: the neural SDF is the design; dual contouring and fTetWild are forward only;
gradients pass through level-set motion at fixed connectivity; the mesh is remade
periodically. It is not end-to-end differentiable and is not called that.

The rule for this thrust: a negative result is a result. If a control removes the shape's
advantage, the numbers are recorded, the README says so, and the remaining steps go on. No
control is tuned until an earlier result survives it.

## Status

| # | Step | State |
|---|------|-------|
| 1a | Quadratic tets, JAX form, and the locking benchmark | **done** (diff-vbd `6a610ce`) |
| 1b | Quadratic tets in the megakernel (step, assembly, coarse space, linear solves) | **done** (diff-vbd `02c5b21`) |
| 1c | Tangent, pull and rest-position derivative on quadratic tets; suites off and on | **done** (diff-vbd `02c5b21`) |
| 2 | Convergence of the information itself | next |
| 3 | Gradient against independent remeshing | |
| 4 | Validation meshes inside the optimizer | |
| 5 | Volume control: equal-volume mode, thickened-bar and w(z) baselines | |
| 6 | Limits made physical: nonlocal stretch, interface measure, check resolutions | |
| 7 | Redo the designs on the trustworthy objective | |
| 8 | Sensitivity to noise and material assumptions | |
| 9 | Model-form check | |
| 10 | Expressivity: capacity and accessibility | |
| 11 | Demo, README and the record | |

Branch `thrust3-objective`, cut from `thrust2-geometry` at `52c23a3`. Submodule on
`experiment-design` at `18b1693`.

## Decision (step 1): the user chose option A, quadratic tets in the megakernel

Answered with "A." after the options below were laid out. The table is kept for the record.

## The options that were laid out (step 1)

**What diff-vbd offers today: linear tetrahedra and nothing else.** No other element type, no
quadrature option, no mixed or averaged-pressure formulation, in the megakernel or in the
JAX potential. Its own documentation says linear tets lock near incompressibility and keeps
its validation cases at a Poisson ratio of 0.40 or below (`validation/analytical.py`,
README "Meshes are authored").

**How the megakernel is laid out** (read from `newton_mk/cuda/*.cu`, `coarse.py`,
`linearization.py`, `tangent.py`), which is what decides the cost of each option:

- The element is the 4-node tet, hand-written in `elastic.cu`: per-tet state (F, cof F, J),
  then the 12 x 12 element Hessian formed row by row straight from F and cof F, in a fixed
  thread layout (32 tets, 128 threads per block).
- `step.cu` runs the whole Newton loop of a time step in one resident kernel. The tet state,
  the tet rows, the energy inside the line search and the stop test are phases of that
  kernel; they include `elastic.cu`'s device functions directly.
- The Hessian is a block-sparse-row matrix whose pattern is "a vertex and its mesh
  neighbours" (`coarse.bsr_pattern`, built once from the tets), with a `slots` table mapping
  each tet's 16 vertex pairs into it. The preconditioned CG (`pcgb.cu`, `pcgs.cu`) and the
  coarse Galerkin operator (`galerkin.cu`) work on that pattern.
- The same energy exists a second time in JAX (`materials.tet_energy`,
  `potential.elastic_potential`), one tet at a time. `tangent.py` and `gradient.py` take
  right-hand sides, reaction tangents and third derivatives from the JAX form and do their
  linear solves with the kernel's assembled matrix. The two must agree.

So anything that couples more than one tet, adds an unknown, or changes the node count is a
rewrite of the megakernel's element and of everything that assumes its sparsity. That is
every candidate:

| Option | What changes | Keeps tangent / pull / rest derivative | Cost and risk |
|---|---|---|---|
| **A. Quadratic tets (10 nodes)** in the megakernel | New element kernel (10 nodes, 4 or more quadrature points, 30 x 30 blocks), new pattern and `slots`, lumped mass, the tet phases of `step.cu`, the coarse space; the JAX energy in quadratic form; mid-edge nodes added to fTetWild meshes; `mesh_motion` and the face labelling carry mid-edge nodes. | Yes, the same way as now, once kernel and JAX forms agree. | Largest kernel job. The standard remedy; good at nu = 0.45 to 0.49, degrades towards 0.499. Unknowns grow 6.8 times at a given mesh size (measured: 2257 -> 15287 nodes at 2.5 mm), though a coarser mesh should do. |
| **B. Nodally averaged volumetric strain** (or F-bar over a patch) on linear tets, in the megakernel | The volumetric term is evaluated at a J averaged over each node's patch; a new assembly phase over patches; a denser pattern; the line-search energy; the JAX energy. | Yes, same mechanism. | Unknowns unchanged, but the Hessian has 4.1 to 4.6 times as many blocks (measured on the 5 / 2.5 / 1.6 mm bars: 10 -> 41, 11.5 -> 52, 12.4 -> 57.5 off-diagonal blocks per vertex). Pure nodal averaging is known to admit spurious pressure modes; the usual fix blends it with the element term, which adds a numerical parameter that would need its own justification. The material law is unchanged, but where its volumetric part is evaluated is not: arguably a change of the model's discrete form. |
| **C. Mixed displacement-pressure** | A pressure unknown; a saddle-point system. | Would need new derivations. | The solver is a projected Newton-CG for a positive-definite system; this is a different solver. Not recommended. |
| **Selectively reduced integration** | Nothing: a linear tet has one strain and one quadrature point. | | Not applicable. |
| **D. A second solver, outside the megakernel**: the new discretization (A or B) written in JAX, solved by Newton with a sparse direct or matrix-free solve; tangent and pull by AD with the same solves | New code in diff-vbd beside newton_mk; the megakernel untouched and still the default. | Yes, by construction (AD of one energy). | No kernel work and the least risk of a subtle kernel bug. Slower: not measured, my estimate is 5 to 10 times per rollout at 2.5 mm. It also departs from "rollouts through newton_mk", which Thrusts 1 and 2 fixed. Could be used only to *evaluate* designs (steps 2, 7 to 9) with optimization staying on the megakernel, or for everything. |
| **E. No new element**: keep linear tets and establish convergence by refinement and extrapolation alone | Nothing in the solver. | Yes. | Cheapest. Does not do what step 1 asks, and Thrust 2's numbers (still falling by 0.5 from 2.5 to 1.6 mm) suggest it will not converge at sizes that fit in memory and time. |

## Assumptions carried over from Thrust 2 (still unconfirmed)

See "Assumptions" and "Open questions" in `docs/thrust2-progress.md`: the constraint values
(30 mm envelope, 70 to 110% volume, 4 mm feature, stretch 1.5), the stretch limit applied
only to the designable part, the placeholder sensor noise, contact-mode motion limits,
gravity along -z, the fixture plate not modelled. Steps 5, 6 and 8 of this thrust exist to
replace or measure several of them.

## What the next iteration must know

- **Step 1 is done. For step 2 (and everything after) on quadratic tets, this repo has
  nothing yet.** `experiment_design` and `geometry_design` build linear meshes only. Needed:
  - `specimen.assemble_specimen` (and `tetmesh.build_specimen`, `specimen.load_beam`) with a
    `quadratic` option: convert with `diff_vbd.setup.topology.quadratic_mesh`, and put a
    mid-edge node in the base or moving set when both its corners are. Keep the corner
    count and the mid-edge nodes' corner pairs on the `Specimen`.
  - Boundary triangles, face labelling, `mesh_motion` and the constraints work on the corner
    tets (`tets[:, :4]`). `with_rest_positions` takes corner positions and rebuilds midpoints.
  - A gradient with respect to rest positions comes back on all nodes: the element's part
    is on the corners only, but the "rollout starts at rest" part (`position_bar`) is on
    every node. Fold a mid-edge node's share onto its two corners, half each, before
    `MeshMotion.vjp`. Likewise a corner direction for `wrench_shape_tangent` is extended to
    the mid-edge nodes as the average of their corners.
  - For step 2 alone, only the first item is needed (information, standard errors, peak
    wrench on fixed bars).
  - Unknowns: a quadratic mesh has about 6.8 times the nodes of the linear mesh it is made
    from (2257 -> 15287 at 2.5 mm). Expect the working mesh to be coarser than 2.5 mm.
- **How quadratic tets reach the megakernel (for whoever touches it next).** The node count is
  not an argument: `step.cu` reads it as `slots / tets` (16 or 100 pattern entries per node
  row). `kernel.py` sizes the per-element state as 101 doubles. The stand-alone kernels
  (`pcgb.cu`, `pcgs.cu`, `galerkin.cu`) are unchanged: `kernels.as_linear_blocks` hands them
  quadratic blocks as a flat list padded to a multiple of sixteen with a dummy connectivity.
  `kernels.elastic_blocks` returns `(T, 10, 10, 3, 3)` from JAX for quadratic meshes.
- **Quadratic element, as implemented (1a).** Ten columns of connectivity select it: corners
  0 to 3, then mid-edge nodes in `kinematics.TET10_EDGES` order (01, 12, 02, 03, 13, 23).
  Subparametric: the rest geometry is the straight-edged tet of the corners, so mid-edge
  *rest* positions never enter the energy, and a rest-position derivative is a derivative in
  the corners. For shape optimization that means `mesh_motion` moves corners and mid-edge
  nodes follow as midpoints (boundary mid-edge nodes then sit on chords, not on the level
  set: the same flat-facet geometry as with linear tets). Four-point quadrature (degree 2).
  Lumped mass by HRZ: 1/36 of the element on each corner, 4/27 on each mid-edge node
  (row-sum lumping gives corners a negative mass). `topology.quadratic_mesh(points, tets)`
  converts a linear mesh; `validation/locking.py` has the benchmark.

- Read first, once: "Open questions", "What the next iteration must know" and "Summary of
  Thrust 2" in `docs/thrust2-progress.md`.
- The stencil measurements in the table above came from Thrust 1's gmsh bar meshes
  (`specimen.load_beam(5.0 | 2.5 | 1.6)`): 450 / 2257 / 7081 vertices, 1433 / 9366 / 33414
  tets, 12.7 / 16.6 / 18.9 tets per vertex.
- Rules of this thrust that are easy to forget: comparisons between designs are means over
  several fresh meshes with the standard deviation stated; no test threshold is set before
  the quantity it bounds has been measured; never run a GPU job beside
  `tools/newton_mk_gpu_check.sh`; background jobs need `PYTHONUNBUFFERED=1`.

## Step 1a: quadratic tets in JAX, and the locking benchmark (done)

diff-vbd `6a610ce` (branch `experiment-design`): `solver/kinematics.py`, `materials.py`
(`tet10_energy`), `potential.py` (dispatch on the column count), `setup/topology.py`
(`quadratic_mesh`, HRZ masses), `validation/locking.py`, `tests/test_quadratic_tets.py`.
Linear tets take the same code path as before.

- Element checks (15 tests, CPU, 16 s): shape functions are 1 at their node and 0 at the
  others; derivatives against finite differences; the quadrature integrates quadratics
  exactly; an affine map gives its gradient at every quadrature point (1e-13); a quadratic
  displacement field is reproduced exactly; under an affine map the energy equals the linear
  tet's (1e-13 relative); rest and rigid motion cost nothing; masses positive and summing to
  the volume. The consistent-mass diagonal (1/70, 8/105) and the negative row-sum corner mass
  (-1/20) were confirmed by an 8 x 8 x 8 Gauss rule before being relied on.
- **Locking benchmark**: a clamped 10 x 1 x 1 bar under transverse body force, linearized
  static solve at the rest state, Kuhn-split meshes. Tip deflection over that of the
  quadratic element at 19440 unknowns (itself 0.9997 / 0.984 / 0.975 / 0.970 of
  Euler-Bernoulli at nu = 0.3 / 0.45 / 0.49 / 0.499):

  | Element, unknowns | nu = 0.3 | 0.45 | 0.49 | 0.499 |
  |---|---|---|---|---|
  | Linear, 120 | 0.224 | 0.114 | 0.040 | 0.016 |
  | Linear, 540 | 0.509 | 0.306 | 0.110 | 0.025 |
  | Linear, 3000 | 0.794 | 0.610 | 0.297 | 0.058 |
  | Linear, 19440 | 0.937 | 0.853 | 0.596 | 0.163 |
  | Quadratic, 270 | 0.954 | 0.835 | 0.712 | 0.652 |
  | Quadratic, 540 | 0.979 | 0.929 | 0.884 | 0.865 |
  | Quadratic, 3000 | 0.996 | 0.986 | 0.975 | 0.967 |

  The linear element visibly locks (at 19440 unknowns it still has 85% of the deflection at
  nu = 0.45 and 16% at 0.499); the quadratic one converges at every Poisson ratio, more
  slowly as nu rises (at 3000 unknowns: 0.4% short at 0.3, 3.3% short at 0.499). Caveat: the
  reference is the same element on a finer mesh, so the last column's reference may itself
  be a percent or two short.
- This is the discretization only. Step 1's check also needs the megakernel and its
  derivatives on the new element (1b, 1c).
- diff-vbd suite: 451 passed, 1 xfailed, 1 failed (the known `test_static` bit-identity
  test). The GPU check was not run: nothing under `newton_mk` changed.

## Steps 1b and 1c: quadratic tets in the megakernel, and their derivatives (done)

diff-vbd `02c5b21`, pinned here in `db7063f`. With this, step 1 as written is finished.

- **What changed in the kernel.** `elastic.cu`: `tet10_weight` (grad N at a quadrature point
  from the barycentric gradients), `tet10_store` (per-element state: barycentric gradients,
  volume, and F, cof F and the four stress scalars at each of the four points; also the
  energy), `tet10_row_values` (one row of the 30 x 30 element Hessian and its gradient
  entry: the linear element's row formula at each point with that point's grad N).
  `step.cu`: a nodes-per-element count read from the pattern, `tet10_row`, the row loop,
  the energy phase, the state size. The linear element's functions are not edited.
- **What did not change.** The megakernel's CG works on the assembled block-sparse matrix
  and never saw elements. The stand-alone solve and Galerkin kernels read element blocks as
  a flat list, so quadratic blocks are repacked on the host and their C++ is untouched.
- **Check, forward, against plain JAX** (quadratic cantilever, 81 nodes, gravity): the
  megakernel's converged step against `reference.reference_step`, `|x_mk - x_ref| / moved`
  per step: 6.5e-10, 1.5e-10, 1.7e-10, 6.3e-10 at lam = mu (nu = 0.33); 4.3e-10, 4.9e-10,
  7.9e-9, 9.0e-9 at lam = 49 mu (nu = 0.49). Test tolerance 1e-6, the linear tests' own.
  The first Newton update against a system whose gradient is JAX autodiff and whose Hessian
  is `jax.hessian` of `tet10_energy`: `|H d + g| / |g|` = 6.3e-13 (tolerance 1e-8). Neither
  reference shares code with the kernel's element.
- **Check, derivatives, with the option on**: every test of `BoundaryDrivenTests` again on
  quadratic tets (`QuadraticBoundaryDrivenTests`), same tolerances as the linear ones:

  | Derivative | Linear tets | Quadratic tets | Tolerance |
  |---|---|---|---|
  | Tangent along the boundary (position, velocity, reaction) | 1.8e-10 to 3.1e-10 | 1.8e-9 to 2.4e-9 | 5e-6 |
  | Tangent along mu | 5.3e-9 to 5.8e-9 | 7.6e-8 to 1.1e-7 | 5e-6 |
  | Tangent along lam | 1.1e-8 | 1.4e-7 to 1.8e-7 | 5e-6 |
  | Tangent along rest positions | 2.1e-9 to 2.2e-9 | 2.5e-8 to 2.9e-8 | 5e-6 |
  | Pull: previous position, previous velocity, rest positions | 1.4e-9, 1.9e-9, 5.3e-10 | 2.8e-9, 6.8e-8, 7.9e-9 | 5e-6 |
  | Pull: tangents' inputs | 7e-12 to 8e-9 | 3.5e-11 to 5.6e-10 | 1e-7 |
  | Plain adjoint against `gradient.py` | 2.5e-16 | 3.3e-16 | 1e-7 |

- **Check, the option off.** "Bit for bit" cannot be shown by running: two runs of one step
  already differ in the last bits (the kernel sums contributions with atomics in arbitrary
  order). What holds: the linear element's device functions are unchanged; the build uses
  `-fmad=false`, so their arithmetic does not depend on surrounding code; the branch on the
  node count selects them whole. Every existing test passes unchanged, including the
  megakernel-against-reference tests and the adjoint and tangent finite-difference tests.
- **Check, the locking benchmark**: step 1a's table (linear 0.61 / 0.06 of the converged
  deflection at nu = 0.45 / 0.499 with 3000 unknowns; quadratic 0.986 / 0.967).
- **Limits of the quadratic element**: stable Neo-Hookean only; no mesh contact; `newton_mk`
  only. Each is refused with an error, not silently wrong (`materials.tet_energy` now
  refuses a 10-node element instead of reading its first four nodes).
- Suites: `tools/newton_mk_gpu_check.sh` 74 passed; diff-vbd full suite 463 passed, 1
  xfailed, 1 failed (the known `test_static` bit-identity test), run twice; this repo 131
  passed (linear tets throughout: nothing here uses the new element yet).
