"""The test specimen as a diff-vbd problem: mesh, the two fixture interfaces, material.

The beam is a 20 x 20 x 80 mm bar along z. Its z = 0 face is bonded to the fixed base
and its z = 80 face to the moving fixture that carries the force/torque sensor. Both
faces are fully prescribed Dirichlet groups; there are no rigid regions and no contact.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from diff_vbd.model import DirichletSpec, SimulationProblem
from diff_vbd.setup.boundary_conditions import assemble_dirichlet_boundary_conditions
from diff_vbd.setup.mesh_io import parse_gmsh22_binary_tets
from diff_vbd.setup.problem_builder import assemble_problem
from diff_vbd.setup.selector_io import (
    SelectorVertexMembership,
    classify_selector_vertices,
    parse_binary_stl_mesh,
)

from diff_mat_char.experiment_design.meshing import ASSETS, beam_mesh_path

#: Starting material: Young's modulus (MPa), Poisson ratio, density (tonne/mm^3).
YOUNGS_MODULUS = 1.31
POISSON_RATIO = 0.45
DENSITY = 1.07e-9
#: Gravity in mm/s^2. The bar stands on its base with the moving fixture on top.
GRAVITY = (0.0, 0.0, -9810.0)

BASE = "base_bc"
MOVING = "moving_bc"


def lame_parameters(youngs_modulus: float, poisson_ratio: float) -> tuple[float, float]:
    """``(mu, lam)`` in the units of ``youngs_modulus``."""
    mu = youngs_modulus / (2.0 * (1.0 + poisson_ratio))
    lam = youngs_modulus * poisson_ratio / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    return mu, lam


@dataclass(frozen=True)
class Specimen:
    """A solver-ready problem plus what the experiment needs to know about its interfaces."""

    problem: SimulationProblem
    #: Vertex indices of the fixed and the driven face, ascending.
    base_vertices: np.ndarray
    moving_vertices: np.ndarray
    #: Centre of the driven face at rest: the fixture's pivot and the sensor frame's origin.
    moving_center: np.ndarray
    #: Quadratic (10-node) tets only: the two corners each mid-edge node sits between, ``(M, 2)``,
    #: for nodes ``corner_count`` onwards. ``None`` on a linear mesh.
    edge_corners: np.ndarray | None = None
    #: A density design only: one factor per tet on the stiffness (both Lame parameters, so
    #: Poisson's ratio is kept) and on the mass. The problem's material then holds ``mu`` and
    #: ``lam`` per tet, the nominal value times the factor, and ``nominal`` the two nominal values.
    factors: np.ndarray | None = None
    nominal: tuple[float, float] | None = None

    @property
    def material_parameters(self) -> tuple[float, float]:
        """The two Lame parameters the experiment identifies: the nominal ones under factors."""
        if self.nominal is not None:
            return self.nominal
        return float(self.problem.material.mu), float(self.problem.material.lam)

    def with_factors(self, factors) -> "Specimen":
        """The same specimen with every tet's stiffness and mass scaled by its factor."""
        import dataclasses

        from diff_vbd.setup.topology import build_lumped_masses

        problem = self.problem
        mu, lam = self.material_parameters
        dtype = problem.mesh.rest_positions.dtype
        factors = jnp.asarray(factors, dtype)
        if factors.shape != (problem.mesh.tets.shape[0],):
            raise ValueError(f"one factor per tet: expected {(problem.mesh.tets.shape[0],)}, got {factors.shape}")
        material = dataclasses.replace(problem.material, mu=mu * factors, lam=lam * factors)
        mass = build_lumped_masses(problem.mesh.rest_positions, problem.mesh.tets, factors) * problem.material.density
        scaled = dataclasses.replace(problem, material=material,
                                     topology=dataclasses.replace(problem.topology, mass=mass))
        return dataclasses.replace(self, problem=scaled, factors=np.asarray(factors), nominal=(mu, lam))

    @property
    def rest_positions(self) -> np.ndarray:
        return np.asarray(self.problem.mesh.rest_positions)

    @property
    def quadratic(self) -> bool:
        return self.edge_corners is not None

    @property
    def corner_count(self) -> int:
        """How many nodes are element corners: all of them on a linear mesh."""
        count = self.rest_positions.shape[0]
        return count if self.edge_corners is None else count - len(self.edge_corners)

    @property
    def corner_tets(self) -> np.ndarray:
        """The four corners of every element, ``(T, 4)``: the mesh's geometry."""
        return np.asarray(self.problem.mesh.tets)[:, :4]

    def with_material(self, mu: float, lam: float) -> "Specimen":
        """The same specimen with other Lame parameters (the density is kept)."""
        import dataclasses

        dtype = self.problem.material.mu.dtype
        if self.factors is not None:  # per tet: the factors stay, the nominal values change
            factors = jnp.asarray(self.factors, dtype)
            material = dataclasses.replace(self.problem.material, mu=mu * factors, lam=lam * factors)
            return dataclasses.replace(self, problem=dataclasses.replace(self.problem, material=material),
                                       nominal=(float(mu), float(lam)))
        material = dataclasses.replace(
            self.problem.material, mu=jnp.asarray(mu, dtype), lam=jnp.asarray(lam, dtype))
        return dataclasses.replace(self, problem=dataclasses.replace(self.problem, material=material))

    def with_rest_positions(self, points) -> "Specimen":
        """The same specimen (connectivity, held regions, material, time step, gravity) with its
        undeformed nodes at ``points``: reassembled, so masses and everything derived follow."""
        problem = self.problem
        material = problem.material
        if self.factors is not None:
            raise NotImplementedError("a specimen with per-tet factors is not reshaped: its mesh is fixed")
        corners = self.corner_count
        points = np.asarray(points)
        if points.shape[0] not in (corners, self.rest_positions.shape[0]):
            raise ValueError(f"points must give the {corners} corner nodes (or all nodes), got {points.shape[0]}")
        # A quadratic mesh is rebuilt from its corners: the mid-edge nodes are their midpoints.
        rebuilt = assemble_specimen(
            points[:corners], self.corner_tets, self.base_vertices[self.base_vertices < corners],
            self.moving_vertices[self.moving_vertices < corners],
            mu=float(material.mu), lam=float(material.lam), density=float(material.density),
            dt=float(problem.solver.dt), gravity=np.asarray(problem.solver.external_acceleration)[0],
            quadratic=self.quadratic)
        import dataclasses

        return dataclasses.replace(rebuilt, moving_center=self.moving_center)


def assemble_specimen(
    rest,
    tets,
    base_vertices,
    moving_vertices,
    *,
    mu: float,
    lam: float,
    density: float = DENSITY,
    dt: float = 1.0e-2,
    gravity=GRAVITY,
    quadratic: bool = False,
) -> Specimen:
    """Assemble a specimen from mesh arrays and the vertex indices of its two held regions.

    ``rest`` and ``tets`` are a linear tet mesh. With ``quadratic`` it is turned into quadratic
    (10-node) tets, which do not lock near incompressibility as linear ones do: a node is added at
    the midpoint of every edge, and a mid-edge node belongs to a held region when both its
    corners do.
    """
    edge_corners = None
    if quadratic:
        from diff_vbd.setup.topology import quadratic_mesh
        from diff_vbd.solver.kinematics import TET10_EDGES

        corner_count = np.asarray(rest).shape[0]
        rest, tets = quadratic_mesh(np.asarray(rest, dtype=np.float64), np.asarray(tets))
        edge_corners = np.zeros((rest.shape[0] - corner_count, 2), dtype=np.int64)
        for column, edge in enumerate(TET10_EDGES, start=4):
            edge_corners[tets[:, column] - corner_count] = tets[:, list(edge)]

        def with_edges(indices):
            held = np.zeros(corner_count, dtype=bool)
            held[np.asarray(indices, dtype=np.int64)] = True
            both = held[edge_corners[:, 0]] & held[edge_corners[:, 1]]
            return np.concatenate([np.flatnonzero(held), corner_count + np.flatnonzero(both)])

        base_vertices, moving_vertices = with_edges(base_vertices), with_edges(moving_vertices)
    rest = jnp.asarray(rest, dtype=jnp.float64)
    count = rest.shape[0]
    memberships = []
    for name, indices in ((BASE, base_vertices), (MOVING, moving_vertices)):
        indices = np.sort(np.asarray(indices, dtype=np.int64))
        if indices.size == 0:
            raise ValueError(f"the {name} region holds no vertex")
        mask = np.zeros(count, dtype=bool)
        mask[indices] = True
        memberships.append(SelectorVertexMembership(name, jnp.asarray(indices), jnp.asarray(mask)))
    base_vertices, moving_vertices = (np.asarray(m.vertex_indices) for m in memberships)

    # The base never moves. The driven region is an "array" group: its targets are data, and
    # the rollout replaces them every step.
    boundary = assemble_dirichlet_boundary_conditions(
        rest,
        memberships,
        [DirichletSpec(BASE, "position"), DirichletSpec(MOVING, "array")],
        dirichlet_values={MOVING: np.zeros((moving_vertices.size, 3))},
    )
    problem = assemble_problem(
        rest, tets, boundary,
        dt=dt, external_acceleration=gravity, mu=mu, lam=lam, density=density,
        contact_enabled=False,
    )
    rest_np = np.asarray(rest)
    return Specimen(
        problem=problem,
        base_vertices=base_vertices,
        moving_vertices=moving_vertices,
        # The middle of the region's bounding box: the vertex mean of an unstructured mesh is
        # not its centre.
        moving_center=0.5 * (rest_np[moving_vertices].min(axis=0) + rest_np[moving_vertices].max(axis=0)),
        edge_corners=edge_corners,
    )


def load_specimen(mesh_path: Path, base_selector: Path, moving_selector: Path, **options) -> Specimen:
    """Assemble a specimen from a Gmsh 2.2 tet mesh and two closed STL selector volumes."""
    rest, tets = parse_gmsh22_binary_tets(mesh_path, dtype=jnp.float64)
    picked = []
    for path in (base_selector, moving_selector):
        membership = classify_selector_vertices(rest, parse_binary_stl_mesh(path))
        if np.asarray(membership.vertex_indices).size == 0:
            raise ValueError(f"selector {path} picks no vertex of {mesh_path}")
        picked.append(np.asarray(membership.vertex_indices))
    return assemble_specimen(rest, tets, picked[0], picked[1], **options)


def load_beam(size: float = 1.6, *, youngs_modulus: float = YOUNGS_MODULUS,
              poisson_ratio: float = POISSON_RATIO, **options) -> Specimen:
    """The 20 x 20 x 80 mm beam at tet edge length ``size`` mm (a committed mesh)."""
    mu, lam = lame_parameters(youngs_modulus, poisson_ratio)
    beam = ASSETS / "beam"
    return load_specimen(
        beam_mesh_path(size), beam / f"{BASE}.stl", beam / f"{MOVING}.stl", mu=mu, lam=lam, **options)
