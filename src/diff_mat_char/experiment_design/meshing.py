"""STEP CAD to the files diff-vbd reads: Gmsh 2.2 binary tets and binary STL selectors.

Needs the ``mesh`` extra (gmsh). Run as a module to regenerate the committed assets:

    uv run python -m diff_mat_char.experiment_design.meshing
"""

from __future__ import annotations

import argparse
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[3] / "assets"


def _import_step(gmsh, step_path: Path) -> list[int]:
    """Load one STEP file into a fresh model, keeping its millimetres; return its volume tags."""
    gmsh.model.add(step_path.stem)
    # Without this gmsh rescales OpenCASCADE geometry to its own default unit.
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    gmsh.model.occ.importShapes(str(step_path))
    gmsh.model.occ.synchronize()
    volumes = [tag for _, tag in gmsh.model.getEntities(3)]
    if not volumes:
        raise ValueError(f"{step_path} holds no solid")
    return volumes


def _session():
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.Binary", 1)
    return gmsh


def tetrahedralize_step(step_path: Path, msh_path: Path, size: float, *, solid: str | None = None,
                        split_x: tuple[float, ...] = ()) -> tuple[int, int]:
    """Mesh the solids of ``step_path`` with linear tets of edge length about ``size`` (mm).

    ``solid`` keeps only the solid whose name ends with it (a STEP file may hold several).
    ``split_x`` cuts the geometry at those x planes first, so that the mesh has faces on them
    and a region "x beyond the plane" is bounded by element faces.

    Writes a Gmsh 2.2 binary file holding only the tets and returns ``(vertices, tets)``.
    """
    gmsh = _session()
    try:
        volumes = _import_step(gmsh, Path(step_path))
        if solid is not None:
            keep = [tag for tag in volumes if gmsh.model.getEntityName(3, tag).split("/")[-1] == solid]
            if len(keep) != 1:
                raise ValueError(f"{step_path} has no single solid named {solid!r}")
            gmsh.model.occ.remove([(3, tag) for tag in volumes if tag not in keep], recursive=True)
            gmsh.model.occ.synchronize()
            volumes = keep
        if split_x:
            x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(3, volumes[0])
            pad = 1.0
            planes = [(2, gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, 1.0, 1.0)) for _ in split_x]
            for (_, tag), x in zip(planes, split_x):
                # A unit square in the xy plane, stretched over the section and stood up at x.
                gmsh.model.occ.dilate([(2, tag)], 0.0, 0.0, 0.0, z1 - z0 + 2 * pad, y1 - y0 + 2 * pad, 1.0)
                gmsh.model.occ.rotate([(2, tag)], 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.5707963267948966)
                gmsh.model.occ.translate([(2, tag)], x, y0 - pad, z0 - pad)
            pieces, _ = gmsh.model.occ.fragment([(3, tag) for tag in volumes], planes)
            gmsh.model.occ.synchronize()
            volumes = [tag for dim, tag in pieces if dim == 3]
            # The parts of the cutting squares outside the solid are left over as free surfaces.
            used = {tag for dim, tag in gmsh.model.getBoundary([(3, v) for v in volumes], combined=False, oriented=False)}
            gmsh.model.removeEntities(
                [(2, tag) for _, tag in gmsh.model.getEntities(2) if tag not in used], recursive=True)
        # One physical group, so the file carries the tets and not the boundary elements.
        gmsh.model.addPhysicalGroup(3, volumes, tag=1)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.RandomSeed", 1)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.removeDuplicateNodes()
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        Path(msh_path).parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(msh_path))
        node_tags, _, _ = gmsh.model.mesh.getNodes()
        _, tet_tags, _ = gmsh.model.mesh.getElements(3)
        return len(node_tags), sum(len(tags) for tags in tet_tags)
    finally:
        gmsh.finalize()


def step_to_selector_stl(step_path: Path, stl_path: Path, size: float) -> None:
    """Write the closed surface of the solid in ``step_path`` as a binary STL selector."""
    gmsh = _session()
    try:
        _import_step(gmsh, Path(step_path))
        gmsh.option.setNumber("Mesh.MeshSizeMin", size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.model.mesh.generate(2)
        Path(stl_path).parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(stl_path))
    finally:
        gmsh.finalize()


def beam_mesh_path(size: float) -> Path:
    return ASSETS / "beam" / f"beam_h{size:g}.msh"


def strip_mesh_path(size: float) -> Path:
    return ASSETS / "schumacher" / f"strip_h{size:g}.msh"


def build_strip_mesh(size: float) -> tuple[int, int]:
    """The 80 x 20 x 2 mm Schumacher strip, with element faces on the bond lines x = -30 and 30."""
    return tetrahedralize_step(
        ASSETS / "schumacher" / "Schumacher2020.step", strip_mesh_path(size), size,
        solid="sample", split_x=(-30.0, 30.0))


def build_beam_assets(sizes=(5.0, 2.5, 1.6)) -> None:
    beam = ASSETS / "beam"
    for name in ("base_bc", "moving_bc"):
        step_to_selector_stl(beam / f"{name}.step", beam / f"{name}.stl", size=5.0)
        print(f"wrote {name}.stl")
    for size in sizes:
        vertices, tets = tetrahedralize_step(beam / "beam.step", beam_mesh_path(size), size)
        print(f"wrote {beam_mesh_path(size).name}: {vertices} vertices, {tets} tets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=float, nargs="+", default=[5.0, 2.5, 1.6],
                        help="target tet edge lengths in mm, one mesh each")
    build_beam_assets(tuple(parser.parse_args().sizes))
