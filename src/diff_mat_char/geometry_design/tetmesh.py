"""From the neural field to a simulation-ready specimen: surface, tetrahedra, labelled faces.

    field --dual contouring--> triangles --fTetWild--> tetrahedra --project, label--> Specimen

Forward only, and replaceable: nothing downstream depends on which surface extractor or which
mesher produced the tetrahedra, only on the result having its boundary nodes on the field's zero
level set and its two mounting faces identified.

fTetWild does not keep the input surface's vertices: it returns a mesh whose boundary lies within
an envelope of the input (``epsilon`` times the bounding-box diagonal). So afterwards every
boundary node is moved the last few hundredths of a millimetre onto the level set, and the nodes
of the two mounting faces onto their planes exactly.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from diff_vbd.setup.mesh_io import parse_gmsh22_binary_tets

from diff_mat_char.experiment_design.specimen import Specimen, assemble_specimen, lame_parameters
from diff_mat_char.experiment_design import specimen as specimen_module
from diff_mat_char.geometry_design import extraction, sdf

FTETWILD = Path(os.environ.get("DMC_FTETWILD", "~/.local/bin/fTetWild")).expanduser()


def write_obj(path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    with open(path, "w") as handle:
        for v in vertices:
            handle.write(f"v {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}\n")
        for t in triangles + 1:
            handle.write(f"f {t[0]} {t[1]} {t[2]}\n")


#: fTetWild's own default envelope, as a fraction of the bounding-box diagonal (0.09 mm on the
#: bar). Tighter is not better: at 2e-4 a curved specimen came out with sliver tets of 1e-5 mm^3
#: (against 0.3 mm^3 here) that inverted as soon as their nodes were touched, and took 55 s
#: instead of 2. The boundary is put on the level set afterwards, so the envelope costs no accuracy.
EPSILON = 1.0e-3


def tetrahedralize(vertices: np.ndarray, triangles: np.ndarray, edge_length: float, *,
                   epsilon: float = EPSILON, keep: Path | None = None,
                   threads: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Tetrahedralize the volume inside a closed triangle surface with fTetWild.

    ``edge_length`` is the target tet edge in mm; ``epsilon`` the envelope, as a fraction of the
    bounding-box diagonal, within which the output boundary may differ from the input surface.
    Returns ``(points (V, 3), tets (T, 4))`` with positively oriented tets and no unused points.

    fTetWild is not reproducible: two runs on the same input give different meshes (515 and 632
    vertices for the bar at 5 mm, on one thread), so anything computed on its output carries
    remeshing noise. ``threads`` limits its thread count; it does not make it deterministic.
    ``keep`` is a directory to leave the input surface, the mesh and fTetWild's log in.
    """
    if not FTETWILD.exists():
        raise FileNotFoundError(f"no fTetWild at {FTETWILD}; set DMC_FTETWILD to its binary")
    directory = Path(tempfile.mkdtemp(prefix="dmc_ftetwild_"))
    try:
        write_obj(directory / "surface.obj", vertices, triangles)
        command = [str(FTETWILD), "-i", "surface.obj", "-o", "volume.msh", "-a", f"{edge_length:.12g}",
                   "-e", f"{epsilon:.12g}", "--level", "3", "--log", "ftetwild.log"]
        if threads is not None:
            command += ["--max-threads", str(threads)]
        done = subprocess.run(command, cwd=directory, capture_output=True, text=True)
        if done.returncode != 0 or not (directory / "volume.msh").exists():
            raise RuntimeError(f"fTetWild failed ({done.returncode}): {done.stderr[-2000:] or done.stdout[-2000:]}")
        points, tets = parse_gmsh22_binary_tets(directory / "volume.msh", dtype=jnp.float64)
        if keep is not None:
            Path(keep).mkdir(parents=True, exist_ok=True)
            for name in ("surface.obj", "volume.msh", "ftetwild.log"):
                if (directory / name).exists():
                    shutil.copy(directory / name, Path(keep) / name)
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    points, tets = np.asarray(points), np.asarray(tets)
    if tets.shape[0] == 0:
        raise RuntimeError("fTetWild returned no tetrahedra")
    used, tets = np.unique(tets, return_inverse=True)
    points, tets = points[used], tets.reshape(-1, 4)
    flipped = tet_volumes(points, tets) < 0.0
    tets[flipped] = tets[flipped][:, [1, 0, 2, 3]]
    return points, tets


def tet_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    return np.einsum("ni,ni->n", np.cross(b - a, c - a), d - a) / 6.0


def boundary_triangles(tets: np.ndarray) -> np.ndarray:
    """The faces that belong to exactly one tet, wound outward for positively oriented tets."""
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]])
    key = np.sort(faces, axis=1)
    _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
    return faces[first[count == 1]]


@dataclasses.dataclass(frozen=True)
class GeometrySpecimen:
    """A specimen built from a field, with what later steps need to move its mesh with the field."""

    specimen: Specimen
    #: Indices of the nodes on the boundary, ascending; the rest are interior.
    boundary_vertices: np.ndarray
    #: Outward-wound boundary faces, as node indices.
    boundary_triangles: np.ndarray
    #: How far the projection onto the level set moved the mesher's boundary nodes, at most (mm).
    projection_distance: float

    @property
    def points(self) -> np.ndarray:
        return self.specimen.rest_positions

    @property
    def tets(self) -> np.ndarray:
        return np.asarray(self.specimen.problem.mesh.tets)


def specimen_from_mesh(config: sdf.SDFConfig, params, points, tets, *, tolerance: float,
                       youngs_modulus: float = specimen_module.YOUNGS_MODULUS,
                       poisson_ratio: float = specimen_module.POISSON_RATIO,
                       **specimen_options) -> GeometrySpecimen:
    """A tetrahedral mesh of the field's interior as a diff-vbd specimen. Mesher-independent.

    Puts every boundary node on the field's zero level set and the nodes of the two mounting
    faces on their planes, labels those faces, and assembles the problem. ``tolerance`` (mm) is
    how far from a mounting plane the mesher may have left that face's nodes.
    ``specimen_options`` go to ``experiment_design.specimen.assemble_specimen`` (``dt``,
    ``gravity``, ``density``).
    """
    points = np.array(points, dtype=np.float64)
    tets = np.asarray(tets)
    surface = boundary_triangles(tets)
    boundary = np.unique(surface)

    # The mounting faces are planes of the bar, and the mask keeps them so: boundary nodes
    # within the mesher's tolerance of one are that face's nodes.
    original = points[boundary]
    on_surface = sdf.project_to_level_set(config, params, original)
    for _ in range(2):  # plane, then level set again, so rim nodes end on both
        base = np.abs(on_surface[:, 2]) < tolerance
        moving = np.abs(on_surface[:, 2] - config.length) < tolerance
        on_surface[base, 2] = 0.0
        on_surface[moving, 2] = config.length
        lateral = sdf.project_to_level_set(config, params, on_surface)
        on_surface[:, :2] = lateral[:, :2]
        on_surface[~(base | moving)] = lateral[~(base | moving)]
    moved = float(np.linalg.norm(on_surface - original, axis=1).max())
    points[boundary] = on_surface
    if tet_volumes(points, tets).min() <= 0.0:
        raise RuntimeError("putting the boundary on the level set inverted a tetrahedron")
    if not base.any() or not moving.any():
        raise RuntimeError("a mounting face has no nodes: the mesh does not reach z = 0 or z = length")

    mu, lam = lame_parameters(youngs_modulus, poisson_ratio)
    specimen = assemble_specimen(points, tets, boundary[base], boundary[moving], mu=mu, lam=lam, **specimen_options)
    # The fixture's pivot is the centre of the driven face of the bar, wherever its nodes fall.
    specimen = dataclasses.replace(specimen, moving_center=np.array([0.0, 0.0, config.length]))
    return GeometrySpecimen(specimen, boundary, surface, moved)


def build_specimen(config: sdf.SDFConfig, params, *, edge_length: float = 5.0, grid_spacing: float = 2.5,
                   epsilon: float = EPSILON, keep: Path | None = None, **options) -> GeometrySpecimen:
    """The field as a diff-vbd specimen: dual contouring, fTetWild, then ``specimen_from_mesh``.

    ``edge_length`` is the target tet edge and ``grid_spacing`` the contouring grid, both in mm.
    ``options`` go to ``specimen_from_mesh``.
    """
    vertices, triangles = extraction.dual_contour(config, params, spacing=grid_spacing)
    points, tets = tetrahedralize(vertices, triangles, edge_length, epsilon=epsilon, keep=keep)
    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    return specimen_from_mesh(config, params, points, tets, tolerance=4.0 * epsilon * diagonal, **options)
