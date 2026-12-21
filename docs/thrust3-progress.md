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
| 2 | Convergence of the information itself | **done** (`009ceb4`): converged at nu = 0.45 with quadratic tets at 2.5 mm; not at 0.49 |
| 3 | Gradient against independent remeshing | done |
| 4 | Validation meshes inside the optimizer | done |
| 5 | Volume control: equal-volume mode, thickened-bar and w(z) baselines | carried into Thrust 4 (its steps 2, 3) |
| 6 | Limits made physical: nonlocal stretch, interface measure, check resolutions | carried into Thrust 4 (step 2) |
| 7 | Redo the designs on the trustworthy objective | carried into Thrust 4 (steps 5, 10) |
| 8 | Sensitivity to noise and material assumptions | deferred |
| 9 | Model-form check | deferred |
| 10 | Expressivity: capacity and accessibility | deferred |
| 11 | Demo, README and the record | carried into Thrust 4 (step 11) |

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

- **From step 3 (the gradient is valid across remeshing; the optimizer's step is not).**
  (i) Finite shape changes give the same change of log det whether the shape is meshed afresh
  or one mesh is moved with the field, so the adjoint may be trusted for what it predicts on
  its own mesh. (ii) Its *linear range is short along some directions*: along the Thrust 2
  optimizer's own step (shape-space preconditioned, damping 1e-3) log det FALLS for +0.5 mm
  of boundary motion although the gradient is positive (one-sided changes -0.07 / +0.19 to
  +0.22), with the peak along that line about 0.1 mm away; along "random 2" the response
  changes sign between 0.5 and 1 mm. **Step 4 must fix the step regularization** (for
  example stronger damping chosen by a predicted-against-realized ratio on the optimization
  mesh, i.e. a trust region), before the designs are redone in step 7. (iii) The response to
  a shape change is the same at quadratic 5, 3.5 and 2.5 mm within noise, so a **coarse
  quadratic mesh (5 mm, about 4,000 nodes) is adequate as the optimization mesh**, with
  validation at the working mesh. (iv) A single mesh often cannot follow +-1 mm of boundary
  motion (boundary nodes miss the level set, or a tet inverts): 1 of 3 meshes failed for
  about half the +-1 mm moves; remesh at well under 1 mm of accumulated travel. (v) Cost on
  fTetWild quadratic meshes, meshing plus evaluation with gradient: 46 s at 5 mm (4,150 nodes), 74 s at
  3.5 mm (13,300), 111 s at 2.5 mm (24,900). `GeometrySpecimen.points` / `.tets` are the
  corner mesh on quadratic specimens; `rest_gradient` is on the corners.
- **THE WORKING MESH (from step 2): quadratic tets on a 2.5 mm fTetWild mesh** (about 26,000
  nodes for the bar). It is the coarsest size whose log det is within noise of the finest
  one run (1.8 mm, about 103,000 nodes). Every assessment and every comparison between
  designs from here on is on quadratic tets at 2.5 mm, with "one finer" meaning 1.8 mm.
  What it costs: an information evaluation (rollout with the two material tangents) takes
  46 s at 2.5 mm and 350 s at 1.8 mm; 23 s at 3.5 mm, 13 s at 5 mm. A gradient will cost
  more (measure it in step 3). That is too slow to run whole optimizations on: step 4's
  split is what makes it affordable, an optimization mesh that may be coarser (quadratic 5
  mm is 0.31 / 0.08 high in log det and has mesh noise 0.13 / 0.09; 3.5 mm is 0.12 / 0.05
  high with noise 0.03 / 0.02) and validation meshes at the working size deciding what is
  kept. Whether a coarser optimization mesh's gradient points the right way is step 3's
  question, so step 3 should be run at both the optimization and the working size.
- **nu = 0.49 is not converged with either element** (step 2). Step 8's material case "nu =
  0.49" will be evaluated on a discretization whose log det is still falling by 0.2 to 0.4
  per refinement at 2.5 mm, and at 1.8 mm the tangent solve did not finish (3000 CG
  iterations). Its results can rank designs at best; say so there.
- **Linear tets must not be used for any reported number.** At 2.5 mm they put log det 0.8
  to 1.3 too high and the standard error of lam 30% to 50% too low at nu = 0.45, and they
  change the gap between the two trajectories (1.62 against 2.20 converged).
- Solver note: a quadratic problem's tangent solve is capped at 3000 CG iterations
  (`tangent.py`); at nu = 0.49 on 103,000 nodes it hit the cap. Not needed at nu = 0.45.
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

## Step 2: convergence of the information itself (done)

Commit `009ceb4`. `geometry_design/convergence.py` (the study; resumes from its JSON),
`docs/figures/thrust3_convergence.json` (all 116 runs), `specimen.assemble_specimen(...,
quadratic=True)` and what goes with it, tests.

The bar, two trajectories, fresh fTetWild meshes (three per size; two at 1.8 mm). One mesh
serves both Poisson ratios and both trajectories. Mean log det, with the standard deviation
over meshes; the standard error of lam in MPa:

**nu = 0.45, Thrust 1's optimized trajectory**

| Linear tets | nodes | log det | se(lam) | Quadratic tets | nodes | log det | se(lam) |
|---|---|---|---|---|---|---|---|
| 5 mm | 551 | 31.80 +- 0.14 | 0.0058 | 10 mm | 1,219 | 29.18 +- 0.23 | 0.0202 |
| 2.5 mm | 3,694 | 29.77 +- 0.03 | 0.0151 | 7 mm | 2,125 | 28.82 +- 0.19 | 0.0241 |
| 1.6 mm | 16,355 | 29.11 +- 0.01 | 0.0208 | 5 mm | 4,001 | 28.72 +- 0.13 | 0.0253 |
| 1.2 mm | 27,000 | 28.99 +- 0.02 | 0.0220 | 3.5 mm | 12,812 | 28.53 +- 0.03 | 0.0276 |
| | | | | 2.5 mm | 26,286 | 28.44 +- 0.01 | 0.0289 |
| | | | | 1.8 mm | 103,000 | 28.41 +- 0.06 | 0.0293 |

**nu = 0.45, the bar's best trajectory**

| Linear tets | log det | se(lam) | Quadratic tets | log det | se(lam) |
|---|---|---|---|---|---|
| 5 mm | 33.02 +- 0.13 | 0.0041 | 10 mm | 30.88 +- 0.12 | 0.0109 |
| 2.5 mm | 31.40 +- 0.02 | 0.0085 | 7 mm | 30.73 +- 0.07 | 0.0117 |
| 1.6 mm | 30.95 +- 0.01 | 0.0105 | 5 mm | 30.69 +- 0.09 | 0.0119 |
| 1.2 mm | 30.86 +- 0.02 | 0.0110 | 3.5 mm | 30.66 +- 0.02 | 0.0121 |
| | | | 2.5 mm | 30.61 +- 0.01 | 0.0123 |
| | | | 1.8 mm | 30.61 +- 0.03 | 0.0123 |

**nu = 0.49** (log det; Thrust 1's trajectory, then the bar's best)

| Linear tets | Thrust 1 | bar's best | Quadratic tets | Thrust 1 | bar's best |
|---|---|---|---|---|---|
| 5 mm | 30.32 +- 0.06 | 31.38 +- 0.10 | 10 mm | 24.37 +- 0.43 | 25.33 +- 0.24 |
| 2.5 mm | 27.60 +- 0.03 | 28.60 +- 0.03 | 7 mm | 23.80 +- 0.49 | 25.00 +- 0.40 |
| 1.6 mm | 26.15 +- 0.07 | 27.06 +- 0.04 | 5 mm | 23.24 +- 0.34 | 24.57 +- 0.32 |
| 1.2 mm | 25.71 +- 0.05 | 26.55 +- 0.06 | 3.5 mm | 22.74 +- 0.15 | 24.46 +- 0.08 |
| | | | 2.5 mm | 22.36 +- 0.03 | 24.28 +- 0.03 |
| | | | 1.8 mm | did not run | did not run |

Peak forces barely move with the mesh (largest force component 17.0 to 17.2 N and 14.9 to
15.1 N for the two trajectories on every mesh finer than 5 mm linear): the wrench converges
long before its sensitivity to lam does. The standard error of mu is within 5% across the
quadratic sizes for Thrust 1's trajectory (1.09e-4 to 1.17e-4 MPa) and drifts down 18% for the
bar's best (6.9e-5 to 5.7e-5).

- **Quadratic tets, nu = 0.45: converged.** Change between the two finest sizes (2.5 to 1.8
  mm): -0.028 for Thrust 1's trajectory and +0.002 for the bar's best, against standard
  errors of that difference of 0.043 and 0.021: 0.7 and 0.1 standard errors. Against the
  1.8 mm value, the coarser sizes are high by 0.78, 0.41, 0.31, 0.12, 0.03 (Thrust 1) and
  0.27, 0.12, 0.08, 0.05, 0.00 (bar's best) at 10, 7, 5, 3.5, 2.5 mm: falling at second order
  or faster between 5 and 2.5 mm, though with these noise levels a single rate is not
  resolved. **The coarsest size within noise of the finest is 2.5 mm** (3.5 mm is 2.6 and
  2.0 standard errors off): that is the working mesh.
- **Linear tets, nu = 0.45: not converged at 1.2 mm**, the finest run. Change between the two
  finest sizes: -0.113 and -0.089, at 7.6 and 9.5 standard errors. They are still 0.59 and
  0.25 above the quadratic value, and their error against it falls as 3.39, 1.36, 0.70,
  0.59 at 5, 2.5, 1.6, 1.2 mm: the rate drops from about 1.4 to about 0.6, so not a single
  rate, and no affordable linear mesh gets there.
- **nu = 0.49: neither element converged.** Quadratic: -0.38 and -0.18 between 3.5 and 2.5
  mm (4.3 and 3.6 standard errors), with the standard error of lam still growing 20% and 9%
  per refinement. At 1.8 mm the rollout ran but the tangent solve hit its cap of 3000 CG
  iterations on both meshes, so there is no finer point (4 failed runs, kept in the JSON).
  Linear: -0.44 and -0.51 between 1.6 and 1.2 mm.
- **What this does to Thrusts 1 and 2.** Their numbers were on linear tets at 5 and 2.5 mm.
  At 2.5 mm linear, log det of the bar is 1.34 (Thrust 1's trajectory) and 0.79 (bar's
  best) above the converged value, and the predicted standard error of lam is 0.0151
  against 0.0289 and 0.0085 against 0.0123: half to two thirds of what it should be. The
  gain of the bar's best trajectory over Thrust 1's is 2.20 converged, against the 1.62
  that Thrust 2 measured. So the bias is not the same for different designs, and Thrust 2's
  comparisons between designs cannot be carried over: they are redone in step 7.
- **On stopping.** The step says to stop if the new element does not converge. It converges
  at the Poisson ratio every design in this project uses (0.45, fixed since Thrust 1). It
  does not at 0.49, which enters only step 8 as a sensitivity case. I continued, and the
  limitation is carried into step 8's notes. If the user wants 0.49 treated as a second
  design point instead, the element is not good enough for it and a mixed formulation would
  be the next thing to look at.
- Cost per information evaluation (nu = 0.45): linear 5 / 8 / 17 / 28 s at 5 / 2.5 / 1.6 /
  1.2 mm; quadratic 9 / 12 / 13 / 23 / 46 / 347 s at 10 / 7 / 5 / 3.5 / 2.5 / 1.8 mm.
- Tests: `tests/test_experiment_design_specimen.py` (three new, quadratic specimen),
  `tests/test_geometry_design_convergence.py` (4: bookkeeping, and that the committed record
  has every cell and shows the convergence stated here). Whole suite: 138 passed (28 min).

## Step 3: the gradient against independent remeshing (done)

Code: `geometry_design/gradient_check.py` (the study; `--summarize` prints the table),
record `docs/figures/thrust3_gradient_check.json`; quadratic meshes through the shape
gradient (`information_gradient.fold_onto_corners`, `spread_from_corners`;
`tetmesh.GeometrySpecimen.points` / `.tets`; `shape_sensitivity.wrench_shape_tangent`).
Commit: `5a0ba5b`.

**The experiment.** Base shape: the bar moved 1 mm (largest boundary motion) along a random
weight direction, so that it is not a symmetric point. Trajectory: the bar's best. Five
directions in weight space, each scaled to 1 mm of largest boundary motion: "ascent" (the
optimizer's shape-space preconditioned step, damping 1e-3, from one quadratic 5 mm mesh) and
four random ones. Quadratic tets at 5 / 3.5 / 2.5 mm, with 5 / 3 / 3 fresh fTetWild meshes of
the base shape and of each of the shapes at +-1 mm and +-0.5 mm. Three numbers per row, all
central changes log det(+a) - log det(-a):

- **adjoint**: 2a times the directional derivative, mean over the base meshes (its sd across
  base meshes is 0.001 to 0.005: the gradient hardly depends on the mesh);
- **same mesh**: one mesh of the base shape moved with the field, no remeshing (mean over the
  2 or 3 meshes that could follow; 1 at 2.5 mm "ascent" +-1 mm);
- **fresh**: every shape meshed afresh; se from the scatter of the fresh meshes.

```
 size    a direction   adjoint  same mesh    fresh  +- se  fresh-adjoint  fresh-same
  5.0  1.0 ascent       +0.216     +0.407   +0.435  0.019       +11.7 se     +1.5 se
  5.0  1.0 random 0     -0.338     -0.338   -0.304  0.020        +1.7 se     +1.8 se
  5.0  1.0 random 1     -0.752     -0.747   -0.759  0.021        -0.3 se     -0.5 se
  5.0  1.0 random 2     -0.326     +0.081   +0.065  0.030       +13.2 se     -0.6 se
  5.0  1.0 random 3     -0.695     -0.701   -0.671  0.024        +1.0 se     +1.3 se
  5.0  0.5 ascent       +0.108     +0.132   +0.144  0.019        +1.9 se     +0.6 se
  5.0  0.5 random 0     -0.169     -0.169   -0.156  0.015        +0.9 se     +0.9 se
  5.0  0.5 random 1     -0.376     -0.376   -0.360  0.029        +0.6 se     +0.6 se
  5.0  0.5 random 2     -0.163     -0.113   -0.081  0.016        +5.1 se     +2.0 se
  5.0  0.5 random 3     -0.348     -0.348   -0.371  0.027        -0.9 se     -0.9 se
  3.5  1.0 ascent       +0.220     +0.406   +0.388  0.021        +8.2 se     -0.8 se
  3.5  1.0 random 0     -0.337     -0.337   -0.315  0.026        +0.8 se     +0.8 se
  3.5  1.0 random 1     -0.748     -0.744   -0.718  0.032        +1.0 se     +0.8 se
  3.5  1.0 random 2     -0.341     +0.072   +0.093  0.018       +23.8 se     +1.1 se
  3.5  1.0 random 3     -0.689     -0.694   -0.698  0.008        -1.1 se     -0.4 se
  3.5  0.5 ascent       +0.110     +0.133   +0.096  0.021        -0.7 se     -1.8 se
  3.5  0.5 random 0     -0.168     -0.169   -0.182  0.003        -3.9 se     -3.8 se
  3.5  0.5 random 1     -0.374     -0.374   -0.361  0.019        +0.7 se     +0.7 se
  3.5  0.5 random 2     -0.171     -0.119   -0.064  0.009       +12.2 se     +6.3 se
  3.5  0.5 random 3     -0.344     -0.344   -0.333  0.014        +0.8 se     +0.8 se
  2.5  1.0 ascent       +0.220     +0.401   +0.407  0.006       +31.5 se     +1.1 se
  2.5  1.0 random 0     -0.337     -0.333   -0.313  0.014        +1.7 se     +1.5 se
  2.5  1.0 random 1     -0.747     -0.735   -0.719  0.009        +3.1 se     +1.7 se
  2.5  1.0 random 2     -0.342     +0.065   +0.051  0.010       +40.1 se     -1.4 se
  2.5  1.0 random 3     -0.686     -0.684   -0.700  0.005        -2.5 se     -2.9 se
  2.5  0.5 ascent       +0.110     +0.132   +0.126  0.014        +1.1 se     -0.4 se
  2.5  0.5 random 0     -0.168     -0.167   -0.170  0.006        -0.3 se     -0.4 se
  2.5  0.5 random 1     -0.374     -0.370   -0.354  0.011        +1.8 se     +1.4 se
  2.5  0.5 random 2     -0.171     -0.119   -0.111  0.013        +4.5 se     +0.6 se
  2.5  0.5 random 3     -0.343     -0.339   -0.362  0.010        -1.8 se     -2.2 se
```

**The check, stated.**

- *Fresh against same mesh* (does remeshing change the response?): 26 of 30 rows within 2
  se, 28 within 3; root mean square 1.8 se, mean +0.3 se; the largest absolute difference is
  0.055 (3.5 mm, random 2, half amplitude), every other one is at most 0.037. The se are
  estimated from 3 to 5 meshes a side, so they are themselves uncertain by a factor of about
  two (they range from 0.003 to 0.032 for the same kind of quantity), and the two worst rows
  (3.8 and 6.3 se) are rows with the smallest se (0.003, 0.009). With the typical se of 0.015
  to 0.02 every row is within 3. The criterion, derived after seeing the noise: agreement
  within about 2 typical se, that is 0.04 in log det. One row of 30 exceeds it (0.055).
- *Fresh against adjoint*: at +-0.5 mm, 11 of 15 rows within 2 se; the 4 others are "random
  2" at all three sizes and the spurious-se row. At +-1 mm, "ascent" and "random 2" are off
  by 8 to 40 se, and the same-mesh change is off by the same amount: this is the response's
  nonlinearity (third order: it survives a central difference), not remeshing. On the same
  mesh at small amplitude the adjoint is exact to 4e-8 to 1.9e-5 (the test on the 5 mm gmsh
  bar, 10 and 100 steps).

**Verdict.** The gradient predicts the response of independently meshed shapes as well as it
predicts the response of its own mesh family: remeshing adds scatter (the mesh noise) but no
detectable bias, down to about 0.04 in log det. What limits the prediction is the linear
range, which is below 0.5 mm of boundary motion along two of the five directions, one of them
the optimizer's own step. The method stays what it is called: piecewise-differentiable shape
optimization with periodic remeshing.

Tests: `tests/test_geometry_design_gradient_check.py` (4),
`tests/test_geometry_design_information_gradient.py` (+2, one on the GPU).
Whole `tests/` directory: 228 passed, 5 skipped, 9 errors (35 min). The 9 errors are all in
the pre-revamp `tests/test_fem_engine.py` and `tests/test_materials.py`, which read
`tests/baselines/fem_engine.npz` and its like: git-ignored files that are absent on this
machine. They are unrelated to Thrusts 1 to 3 and were not part of earlier "whole suite"
counts (those ran the experiment-design and geometry-design files).

## Step 4: validation meshes inside the optimizer (done)

Code: `geometry_design/optimize_geometry.py` (`Options.quadratic`, `validation_meshes`,
`validation_edge_length`, `validation_every`, `validation_patience`; `Validation`,
`validate`, `retains`; the `validator` argument; `ratio` in the history; CLI `--quadratic`,
`--damping`, `--validation-*`), `constraints.trajectory_stretch` and `max_principal_stretch`
on ten-node meshes (corner tets: the affine part of the element), `codesign` passes
`quadratic` through. Record of the short run: `docs/figures/thrust3_validation_run.json`.

**What it does.** The optimization mesh (gradients, the merit test of each step) is
unchanged. Every `validation_every` accepted steps, and once at the end, the current field
is meshed afresh `validation_meshes` times at `validation_edge_length` and assessed against
every hard limit; the shape replaces the retained one only if its mean log det over those
meshes is higher than the retained one's and no limit is broken on any of them. After
`validation_patience` validations in a row that kept nothing, the run stops. What is
returned is the retained shape. Selection on a noisy mean is biased upward, so a finished
design is still assessed afresh afterwards.

**The step regularization (step 3's finding).** Four runs of 14 evaluations on a quadratic
5 mm mesh, Thrust 1's trajectory, differing only in the damping of the shape-space metric:

| damping | log det, start to end | gain | realized / predicted gain of the first trials |
|---|---|---|---|
| 1e-3 (Thrust 2) | 28.72 to 29.29 | +0.56 | 0.90, -0.10, 0.45, 1.28, 0.60 |
| 1e-2 | 28.87 to 29.76 | +0.89 | 0.91, 1.22, 0.88, 1.09 |
| 1e-1 | 28.59 to 29.62 | +1.03 | 0.90, 1.20, 1.14, 0.42 |
| 1 | 28.88 to 29.51 | +0.62 | 0.91, 0.84, 1.05 |

Each run is on its own 5 mm meshes (the starts alone differ by 0.28), so only the size of
the gains means anything. From 1e-2 up the gradient predicts the steps until the volume
band's edge is reached (108%), where the ratios collapse because the field penalty is not
in the linear prediction's range. Default damping is now **1e-2**. The travel of the next
step also follows the ratio (below 0.25: halve; below 0.5: do not grow).

**The check.**

- *A step that helps only the optimization mesh is not retained*:
  `test_a_step_that_helps_only_the_optimization_mesh_is_not_retained` (GPU): the
  optimization mesh accepts two steps, a validator that reports each later shape as worse
  refuses both, the run stops after two refusals and returns the starting weights exactly.
  `test_a_shape_is_retained_only_if_its_validation_mean_rose_and_every_limit_holds_there`
  covers the rule itself, including a higher mean with one mesh over a limit.
- *Short run* (quadratic 5 mm optimization mesh, 3 validation meshes at 2.5 mm every 3
  accepted steps, 16 evaluations, Thrust 1's trajectory, 110% volume band): the retained
  designs' validation log det is 28.423 (sd 0.006), 29.025 (0.002), 29.223 (0.005), 29.298
  (0.025): non-decreasing, every limit held on all 12 meshes. On the optimization meshes the
  same shapes read 28.70, 29.23, 29.48, 29.50: 0.2 to 0.3 higher (the known 5 mm offset),
  the same ordering.
- *Added cost*: a validation took 244 to 284 s (three meshes; about 88 s each, of which the
  information evaluation is about 46 s on an idle GPU; another user's jobs were on it),
  against 27 to 42 s for an optimization evaluation at 5 mm. At one validation per three
  accepted steps that is about **88 s added per accepted step**, roughly two and a half
  optimization evaluations: the run above spent 1061 s validating and 608 s optimizing.

Not a result about shapes: this run gained +0.88 on the validation meshes, but at 108% of
the bar's volume and under Thrust 1's trajectory. Whether a shape beats the bar at equal
volume is Thrust 4's step 5.

## Hand-over to Thrust 4

Thrust 3 ends here as a loop. Its steps 5, 6, 7 and 11 are carried into
`docs/thrust4-progress.md` (equal volume and baselines, physical limits, the designs redone,
demo and README); its steps 8, 9 and 10 (sensitivity to assumptions, model-form check,
expressivity) are deferred until the user asks for them.

Commit: `5039910`. Whole `tests/` directory: 230 passed, 5 skipped, the 9 known errors (35 min).
