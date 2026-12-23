"""What a workshop needs of a map-based design: its measured controls and its surface.

A design of a map backend (spline sections, free-form deformation) is the bar carried by a
smooth map, so its surface is the bar's six faces carried by that map. This module samples
those faces on a fine grid, writes the result as an STL file with the trajectory beside it,
and measures the controls that decide whether the part can be made:

* thinnest wall between opposite side faces;
* the largest control value and displacement gradient, against the backend's accepted range;
* clearance to the design envelope;
* volume, by the backend's own integral and as the volume the exported surface encloses;
* that the mounting zones are exactly the bar's;
* that the part is one body: the map's determinant is positive at every sample (so the map
  cannot fold the bar onto itself) and the exported surface is closed.

    uv run python -m diff_mat_char.geometry_design.manufacture

writes ``assets/designs/primary_candidate.stl``, ``.trajectory.json`` and ``.report.json`` for
the primary candidate of ``designs.PRIMARY``.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from diff_mat_char.geometry_design import codesign, constraints, designs, extraction, sdf

#: Spacing of the exported surface's vertices on the bar, mm.
SPACING = 0.5
EXPORT = designs.DESIGNS / "primary_candidate.stl"


def bar_surface(config: sdf.SDFConfig = sdf.SDFConfig(), spacing: float = SPACING) -> tuple[np.ndarray, np.ndarray]:
    """A closed triangle surface of the bar, wound outward, with vertices ``spacing`` apart
    and shared along the edges: ``(vertices (N, 3), triangles (M, 3))``."""
    half = 0.5 * config.width
    axes = [np.linspace(-half, half, int(round(config.width / spacing)) + 1)] * 2 \
        + [np.linspace(0.0, config.length, int(round(config.length / spacing)) + 1)]
    index: dict[tuple[int, int, int], int] = {}
    vertices, triangles = [], []

    def vertex(key):
        if key not in index:
            index[key] = len(vertices)
            vertices.append([axes[axis][key[axis]] for axis in range(3)])
        return index[key]

    for axis in range(3):
        first, second = [a for a in range(3) if a != axis]
        for side in (0, len(axes[axis]) - 1):
            for i in range(len(axes[first]) - 1):
                for j in range(len(axes[second]) - 1):
                    corners = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        key = [0, 0, 0]
                        key[axis], key[first], key[second] = side, i + di, j + dj
                        corners.append(vertex(tuple(key)))
                    # (first, second, axis) is right-handed for axis 0 and 2, left-handed for 1.
                    outward = (side > 0) == (axis != 1)
                    a, b, c, d = corners if outward else corners[::-1]
                    triangles += [[a, b, c], [a, c, d]]
    return np.asarray(vertices), np.asarray(triangles)


def design_surface(shape: codesign.ShapeDesign, spacing: float = SPACING) -> tuple[np.ndarray, np.ndarray]:
    """The design's surface: the bar's, carried by the backend's map."""
    vertices, triangles = bar_surface(shape.backend.frame, spacing)
    return np.asarray(shape.backend.transform(vertices, shape.design)), triangles


def write_stl(path: Path, vertices: np.ndarray, triangles: np.ndarray, name: str = "specimen, mm") -> None:
    """Binary STL, lengths as given (mm)."""
    corners = vertices[triangles].astype("<f4")
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    record = np.zeros(len(triangles), dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    record["normal"], record["corners"] = normals, corners
    with open(path, "wb") as out:
        out.write(name.encode()[:80].ljust(80, b" "))
        out.write(struct.pack("<I", len(triangles)))
        out.write(record.tobytes())


def read_stl(path: Path) -> np.ndarray:
    """The triangles of a binary STL, ``(M, 3, 3)``."""
    data = Path(path).read_bytes()
    count = struct.unpack("<I", data[80:84])[0]
    record = np.frombuffer(data[84:], dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")],
                           count=count)
    return record["corners"].astype(np.float64)


def controls(shape: codesign.ShapeDesign, limits: constraints.Limits = constraints.LIMITS,
             spacing: float = SPACING) -> dict:
    """The manufacturability controls of a map-backend design, each with its limit and a verdict."""
    backend, design, config = shape.backend, np.asarray(shape.design), shape.backend.frame
    report = backend.report(design)
    vertices, triangles = bar_surface(config, spacing)
    moved = np.asarray(backend.transform(vertices, design))
    mounts = (vertices[:, 2] <= config.mount_zone) | (vertices[:, 2] >= config.length - config.mount_zone)
    enclosed = extraction.enclosed_volume(moved, triangles) / config.bar_volume
    # The map's determinant on a grid through the designable span (the map is the identity
    # in the mounting zones).
    half = 0.5 * config.width
    grid = np.stack(np.meshgrid(np.linspace(-half, half, 21), np.linspace(-half, half, 21),
                                np.linspace(config.mount_zone, config.length - config.mount_zone, 61),
                                indexing="ij"), axis=-1).reshape(-1, 3)
    determinant = np.asarray(backend.local_volume(grid, design))
    largest = float(np.abs(design).max()) if design.size else 0.0
    gradient = float(backend.gradient_size(design))
    accepted = backend.range
    rows = {
        "thinnest wall, mm": (report.minimum_feature, f">= {limits.minimum_feature:g}", report.minimum_feature >= limits.minimum_feature),
        "largest control displacement, mm": (largest, f"<= {accepted.displacement:g}", largest <= accepted.displacement),
        "largest displacement gradient": (gradient, f"<= {accepted.gradient:g}", gradient <= accepted.gradient),
        "largest surface displacement, mm": (float(np.linalg.norm(moved - vertices, axis=1).max()), "reported", True),
        "clearance to the envelope, mm": (report.envelope_margin, ">= 0", report.envelope_margin >= 0.0),
        "volume, fraction of the bar's (backend integral)": (report.volume_fraction, "within 0.5% of 1", abs(report.volume_fraction - 1.0) <= 0.005),
        "volume, fraction of the bar's (enclosed by the exported surface)": (enclosed, "within 0.5% of 1", abs(enclosed - 1.0) <= 0.005),
        "largest motion of a mounting-zone surface point, mm": (float(np.abs(moved - vertices)[mounts].max()), "0", float(np.abs(moved - vertices)[mounts].max()) == 0.0),
        "smallest determinant of the map": (float(determinant.min()), "> 0 (one body, no fold)", float(determinant.min()) > 0.0),
        "open edges of the exported surface": (extraction.open_edges(triangles), "0 (closed)", extraction.open_edges(triangles) == 0),
    }
    return {"backend": backend.name, "variables": int(design.size), "surface_spacing": spacing,
            "surface_triangles": int(len(triangles)),
            "controls": {name: {"value": float(value), "limit": limit, "inside": bool(inside)}
                         for name, (value, limit, inside) in rows.items()},
            "inside_every_control": all(inside for _, _, inside in rows.values())}


def export(shape: codesign.ShapeDesign, path: Path = EXPORT, name: str = designs.PRIMARY, spacing: float = SPACING) -> dict:
    """Write the surface (``.stl``), the trajectory (``.trajectory.json``) and the measured
    controls (``.report.json``); returns the controls, with the volume read back from the file."""
    path = Path(path)
    vertices, triangles = design_surface(shape, spacing)
    write_stl(path, vertices, triangles, f"{name}; lengths in mm; z is the bar's axis")
    report = controls(shape, spacing=spacing)
    corners = read_stl(path)
    report["volume_read_back_from_stl"] = float(
        np.einsum("ni,ni->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6.0 / shape.backend.frame.bar_volume)
    report["design"] = name
    path.with_suffix(".trajectory.json").write_text(json.dumps({
        "design": name,
        "what": "control points of the pose spline of the moving mounting face, as experiment_design.trajectory.PoseSpline reads them",
        "control": np.asarray(shape.control).tolist()}, indent=1))
    path.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    return report


def table(report: dict) -> str:
    lines = [f"{report.get('design', report['backend'])}: {report['variables']} variables, surface of "
             f"{report['surface_triangles']} triangles ({report['surface_spacing']:g} mm)"]
    for name, row in report["controls"].items():
        lines.append(f"  {name:66s} {row['value']:10.4f}   {row['limit']:26s} {'PASS' if row['inside'] else 'FAIL'}")
    if "volume_read_back_from_stl" in report:
        lines.append(f"  {'volume read back from the STL file, fraction of the bar':66s} {report['volume_read_back_from_stl']:10.4f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", default=designs.PRIMARY, help="a design of designs.saved_designs (a map backend's)")
    parser.add_argument("--out", type=Path, default=EXPORT)
    parser.add_argument("--spacing", type=float, default=SPACING)
    args = parser.parse_args()
    backend, mode = (part.strip() for part in args.design.split(","))
    shape = codesign.load_shape(designs.design_path(backend, mode))
    print(table(export(shape, args.out, args.design, args.spacing)))
    print(f"wrote {args.out}, {args.out.with_suffix('.trajectory.json')}, {args.out.with_suffix('.report.json')}")


if __name__ == "__main__":
    main()
