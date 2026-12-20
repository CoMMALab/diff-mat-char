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


def tetrahedralize_step(step_path: Path, msh_path: Path, size: float) -> tuple[int, int]:
    """Mesh the solids of ``step_path`` with linear tets of edge length about ``size`` (mm).

    Writes a Gmsh 2.2 binary file holding only the tets and returns ``(vertices, tets)``.
    """
    gmsh = _session()
    try:
        volumes = _import_step(gmsh, Path(step_path))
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
