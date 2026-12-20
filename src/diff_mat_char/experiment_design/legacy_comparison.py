"""The Schumacher strip on tets, against the force-displacement curves of the legacy hex engine.

    uv run python -m diff_mat_char.experiment_design.legacy_comparison [--sizes 2 1 0.5]

The legacy engine and this one differ in two ways at once, and the report separates them:

* the element: trilinear / triquadratic hexes there, linear tets here (which lock near
  incompressibility);
* the energy: the legacy Neo-Hookean is ``mu/2 (I1 - 3 - 2 ln J) + lam/2 (ln J)^2``, diff-vbd's
  is the stable Neo-Hookean. They share the small-strain moduli and part ways at finite strain.

The second is measured at a material point (uniaxial stress at the strip's gauge stretch); the
first is what is left, and shows as the trend under mesh refinement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from diff_vbd.setup.mesh_io import parse_gmsh22_binary_tets
from diff_vbd.setup.problem_builder import initial_state
from diff_vbd.solver.materials import stable_neo_hookean_energy_density
from diff_vbd.solver.reactions import reaction_forces

from diff_mat_char.experiment_design import meshing, rollout
from diff_mat_char.experiment_design.specimen import Specimen, assemble_specimen, lame_parameters

BASELINES = Path(__file__).resolve().parents[3] / "tests" / "baselines"
#: The strip's bonded ends: everything beyond these x planes is held (legacy ``bond_len`` = 10 mm).
BOND_X = 30.0
GAUGE_LENGTH, SECTION_AREA = 60.0, 40.0
#: Legacy fitted Neo-Hookean modulus (MPa) and the Poisson ratio it was fitted at.
LEGACY_E, LEGACY_NU = 1.313816, 0.45
#: Quasi-static: at this time step the inertia term is ~1e-9 of the elastic one.
QUASI_STATIC_DT = 1.0
SUBSTEPS = 3


def load_strip(size: float) -> Specimen:
    path = meshing.strip_mesh_path(size)
    if not path.exists():
        meshing.build_strip_mesh(size)
    rest, tets = parse_gmsh22_binary_tets(path, dtype=jnp.float64)
    x = np.asarray(rest)[:, 0]
    mu, lam = lame_parameters(LEGACY_E, LEGACY_NU)
    return assemble_specimen(
        rest, tets, np.flatnonzero(x <= -BOND_X + 1e-9), np.flatnonzero(x >= BOND_X - 1e-9),
        mu=mu, lam=lam, dt=QUASI_STATIC_DT, gravity=(0.0, 0.0, 0.0))


def displacement_sweep(strip: Specimen, displacements) -> np.ndarray:
    """Axial force at each grip displacement (ascending), stepping quasi-statically between them."""
    displacements = np.asarray(displacements, dtype=np.float64)
    if np.any(np.diff(displacements) <= 0.0):
        raise ValueError("displacements must be ascending")
    knots = np.concatenate([[0.0], displacements])
    path = np.concatenate([
        np.linspace(a, b, SUBSTEPS + 1)[1:] for a, b in zip(knots[:-1], knots[1:])])
    rest = strip.rest_positions
    moving = rest[strip.moving_vertices][None] + path[:, None, None] * np.array([1.0, 0.0, 0.0])
    run = rollout.roll_out(strip, moving)
    forces = []
    for index in range(len(displacements)):
        step = (index + 1) * SUBSTEPS
        state = initial_state(strip.problem, position=run.positions[step], velocity=run.velocities[step])
        reaction = np.asarray(reaction_forces(strip.problem, state))
        forces.append(reaction[strip.moving_vertices, 0].sum())
    return np.asarray(forces)


def _uniaxial_force(psi, stretch: float) -> float:
    lateral, axial = jnp.asarray(1.0), jnp.asarray(stretch)
    energy = lambda s, a: psi(jnp.diag(jnp.stack([a, s, s])))  # noqa: E731
    for _ in range(60):
        lateral = lateral - jax.grad(energy)(lateral, axial) / jax.grad(jax.grad(energy))(lateral, axial)
    return float(SECTION_AREA * jax.grad(energy, argnums=1)(lateral, axial))


def constitutive_ratio(displacements, material) -> np.ndarray:
    """Stable-NH over legacy-NH axial force in uniaxial stress at the gauge stretch of each sample."""
    mu, lam = float(material.mu), float(material.lam)

    def legacy(f):
        log_j = jnp.log(jnp.linalg.det(f))
        return 0.5 * mu * (jnp.sum(f * f) - 3.0 - 2.0 * log_j) + 0.5 * lam * log_j**2

    stable = lambda f: stable_neo_hookean_energy_density(material, f)  # noqa: E731
    stretches = 1.0 + np.asarray(displacements) / GAUGE_LENGTH
    return np.asarray([_uniaxial_force(stable, s) / _uniaxial_force(legacy, s) for s in stretches])


def compare(sizes) -> dict:
    baseline = np.load(BASELINES / "legacy_forward.npz")
    d_bar = baseline["d_bar"]
    references = {name: baseline[f"f_sim_nh_{name}"] for name in ("q1_64x16x2", "q2_16x4x1")}
    report = {"d_bar": d_bar.tolist(), "meshes": {}}
    for size in sizes:
        strip = load_strip(size)
        forces = displacement_sweep(strip, d_bar)
        if "constitutive_ratio" not in report:
            report["constitutive_ratio"] = constitutive_ratio(d_bar, strip.problem.material).tolist()
        entry = {"vertices": int(strip.rest_positions.shape[0]), "force": forces.tolist()}
        for name, reference in references.items():
            entry[f"relative_error_vs_{name}"] = (forces / reference - 1.0).tolist()
        report["meshes"][f"{size:g}"] = entry
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=float, nargs="+", default=[2.0, 1.0, 0.5])
    parser.add_argument("--out", type=Path, default=BASELINES / "tet_vs_legacy.json")
    args = parser.parse_args()
    report = compare(args.sizes)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    d = np.asarray(report["d_bar"])
    picks = [0, len(d) // 2, len(d) - 1]
    ratio = np.asarray(report["constitutive_ratio"])
    print("grip displacement (mm):       " + "  ".join(f"{d[i]:8.2f}" for i in picks))
    print("stable NH / legacy NH - 1:    " + "  ".join(f"{100 * (ratio[i] - 1):7.2f}%" for i in picks))
    for size, entry in report["meshes"].items():
        for name in ("q1_64x16x2", "q2_16x4x1"):
            error = np.asarray(entry[f"relative_error_vs_{name}"])
            print(f"h={size:>4} ({entry['vertices']:>6} v) vs {name:<10}: "
                  + "  ".join(f"{100 * error[i]:7.2f}%" for i in picks))


if __name__ == "__main__":
    main()
