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
| 1 | Locking-resistant discretization | **blocked: the user must choose** (see the question below) |
| 2 | Convergence of the information itself | |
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

## Question for the user (step 1): which discretization, and where it lives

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

**My recommendation, for what it is worth:** prototype B and A in JAX on a small static
locking benchmark first (option D's code, a day's work, no kernel change), so the choice of
formulation is made on measured displacement convergence at nu = 0.45, 0.49 and 0.499, and
only then decide whether to port the winner into the megakernel (fast, large job) or to run
the rest of this thrust on the JAX solver (slow, small job). I have not started either: the
prompt says to stop here.

**What I need from you:** which option (A, B, D with A or B inside it, E, or the prototype
first), and, if D, whether the slower solver may carry the optimization runs of step 7 or
only the evaluations.

## Assumptions carried over from Thrust 2 (still unconfirmed)

See "Assumptions" and "Open questions" in `docs/thrust2-progress.md`: the constraint values
(30 mm envelope, 70 to 110% volume, 4 mm feature, stretch 1.5), the stretch limit applied
only to the designable part, the placeholder sensor noise, contact-mode motion limits,
gravity along -z, the fixture plate not modelled. Steps 5, 6 and 8 of this thrust exist to
replace or measure several of them.

## What the next iteration must know

- Read first, once: "Open questions", "What the next iteration must know" and "Summary of
  Thrust 2" in `docs/thrust2-progress.md`.
- Nothing has been changed in either repository in this thrust except this file. Step 1's
  survey read the kernels; it did not edit them.
- The stencil measurements in the table above came from Thrust 1's gmsh bar meshes
  (`specimen.load_beam(5.0 | 2.5 | 1.6)`): 450 / 2257 / 7081 vertices, 1433 / 9366 / 33414
  tets, 12.7 / 16.6 / 18.9 tets per vertex.
- Rules of this thrust that are easy to forget: comparisons between designs are means over
  several fresh meshes with the standard deviation stated; no test threshold is set before
  the quantity it bounds has been measured; never run a GPU job beside
  `tools/newton_mk_gpu_check.sh`; background jobs need `PYTHONUNBUFFERED=1`.
