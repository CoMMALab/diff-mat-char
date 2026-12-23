"""The density design problem: a fixed background mesh, and a density on its elements.

    uv run python -m diff_mat_char.geometry_design.density --study [--out docs/figures/thrust4_density.json]

The design envelope (``SDFConfig.envelope`` square, the bar's length) is meshed once, with
quadratic tets on a regular grid whose planes include the bar's faces, so the bar is an exact
union of elements. A design is one number per element:

    design variable x  ->  filtered (a cone of radius ``filter_radius``)  ->  projected (a
    smooth step at ``eta`` of sharpness ``beta``)  ->  physical density rho in [0, 1]

and an element of density rho has its stiffness (both Lame parameters, so Poisson's ratio is
kept) and its mass scaled by ``a(rho) = a_min + (1 - a_min) rho**p``. The same factor on both
keeps every element's wave speed, so nearly empty elements carry no slow local modes.

In the mount zones the density is fixed: one inside the bar's cross-section, zero outside it.
The mounting faces are therefore the bar's, and the two held node sets are the bar's.

Nothing computed on a density field is a design's performance: intermediate densities cannot
be made. This module measures what the density *model* does (how close the bar as a density
field is to the bar as a mesh, and what nearly empty material does to the solver); a design
counts only as the solid reconstructed from it.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from diff_mat_char.experiment_design import information, rollout, sensitivities
from diff_mat_char.experiment_design import specimen as specimen_module
from diff_mat_char.geometry_design import sdf

DEFAULT_RECORD = Path("docs/figures/thrust4_density.json")

#: The six tetrahedra of a cube around its main diagonal (Kuhn's subdivision): corner offsets.
_KUHN = [((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)), ((0, 0, 0), (1, 1, 0), (0, 1, 0), (1, 1, 1)),
         ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)), ((0, 0, 0), (0, 1, 1), (0, 0, 1), (1, 1, 1)),
         ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)), ((0, 0, 0), (1, 0, 1), (1, 0, 0), (1, 1, 1))]


@dataclass(frozen=True)
class DensityOptions:
    spacing: float = 5.0  # mm, the grid of the background mesh
    #: Radius of the density filter, mm. ``None``: 1.5 grid spacings.
    filter_radius: float | None = None
    a_min: float = 1.0e-3  # stiffness and mass of an empty element, as a fraction of solid
    exponent: float = 3.0  # SIMP's p
    eta: float = 0.5  # the projection's threshold
    beta: float = 1.0  # its sharpness; raised in stages (continuation)
    dt: float = 0.02

    @property
    def radius(self) -> float:
        return 1.5 * self.spacing if self.filter_radius is None else self.filter_radius


@dataclass(frozen=True)
class Background:
    """The background mesh (corner nodes and four-node connectivity) and its fixed regions."""

    config: sdf.SDFConfig
    spacing: float
    points: np.ndarray  # (N, 3) corner nodes
    tets: np.ndarray  # (T, 4)
    centroids: np.ndarray  # (T, 3)
    volumes: np.ndarray  # (T,)
    solid: np.ndarray  # (T,) bool: density fixed at one (mount zones, inside the bar's section)
    void: np.ndarray  # (T,) bool: density fixed at zero (mount zones, outside it)
    in_bar: np.ndarray  # (T,) bool: inside the bar
    base_nodes: np.ndarray
    moving_nodes: np.ndarray

    @property
    def designable(self) -> np.ndarray:
        return ~(self.solid | self.void)

    @property
    def bar_volume(self) -> float:
        return float(self.volumes[self.in_bar].sum())


def background(config: sdf.SDFConfig = sdf.SDFConfig(), spacing: float = 5.0, *, envelope: bool = True) -> Background:
    """The envelope on a regular grid of ``spacing`` (which must divide the bar's half-width, the
    envelope's and the length: 5, 2.5, 1.25 mm, ... for the default frame). With ``envelope=False`` only the bar itself is meshed: the same
    elements without the void around them, the conforming mesh the density model is compared with.
    """
    half = 0.5 * (config.envelope if envelope else config.width)
    counts = []
    # The grid's planes must include the envelope's faces, the bar's faces and the mount zones' ends.
    for extent in (2 * half, 2 * half, config.length, 0.5 * config.width, config.mount_zone, half):
        count = extent / spacing
        if abs(count - round(count)) > 1e-9:
            raise ValueError(f"a grid of {spacing} mm does not divide {extent} mm")
        counts.append(int(round(count)))
    nx, ny, nz = counts[:3]
    axes = [np.linspace(-half, half, nx + 1), np.linspace(-half, half, ny + 1), np.linspace(0.0, config.length, nz + 1)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    index = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    points = grid.reshape(-1, 3)
    cells = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), axis=-1).reshape(-1, 3)
    tets = np.concatenate([
        np.stack([index[cells[:, 0] + i, cells[:, 1] + j, cells[:, 2] + k] for i, j, k in tet], axis=1)
        for tet in _KUHN])
    corners = points[tets]
    edges = corners[:, 1:] - corners[:, :1]
    signed = np.linalg.det(edges) / 6.0
    tets[signed < 0] = tets[signed < 0][:, [0, 2, 1, 3]]
    volumes = np.abs(signed)
    centroids = corners.mean(axis=1)
    inside = (np.abs(centroids[:, 0]) < 0.5 * config.width) & (np.abs(centroids[:, 1]) < 0.5 * config.width)
    mount = (centroids[:, 2] < config.mount_zone) | (centroids[:, 2] > config.length - config.mount_zone)
    footprint = (np.abs(points[:, 0]) <= 0.5 * config.width + 1e-9) & (np.abs(points[:, 1]) <= 0.5 * config.width + 1e-9)
    base = np.flatnonzero(footprint & (np.abs(points[:, 2]) < 1e-9))
    moving = np.flatnonzero(footprint & (np.abs(points[:, 2] - config.length) < 1e-9))
    return Background(config, spacing, points, tets, centroids, volumes, mount & inside, mount & ~inside, inside,
                      base, moving)


def bar_density(mesh: Background) -> np.ndarray:
    """The bar as a density field: one inside it, zero in the rest of the envelope."""
    return mesh.in_bar.astype(np.float64)


def perforated_density(mesh: Background, radius: float = 4.0, stations=(25.0, 40.0, 55.0)) -> np.ndarray:
    """The bar with round holes through it along x, between the mount zones (a test pattern)."""
    rho = bar_density(mesh)
    for station in stations:
        hole = np.hypot(mesh.centroids[:, 1], mesh.centroids[:, 2] - station) < radius
        rho[hole & mesh.designable] = 0.0
    return rho


def filter_matrix(mesh: Background, radius: float):
    """Rows: for each element, the cone weights (``radius - distance``, by volume) of the elements
    within ``radius`` of its centroid, summing to one."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    tree = cKDTree(mesh.centroids)
    pairs = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
    weights = (radius - pairs.data) * mesh.volumes[pairs.col]
    matrix = csr_matrix((weights, (pairs.row, pairs.col)), shape=pairs.shape)
    return csr_matrix(matrix.multiply(1.0 / matrix.sum(axis=1)))


def project(filtered: np.ndarray, beta: float, eta: float) -> np.ndarray:
    """The smooth step of topology optimization: 0 at 0, 1 at 1, steep at ``eta`` for large ``beta``."""
    low, high = np.tanh(beta * eta), np.tanh(beta * (1.0 - eta))
    return (low + np.tanh(beta * (filtered - eta))) / (low + high)


def physical_density(mesh: Background, design: np.ndarray, options: DensityOptions, weights=None) -> np.ndarray:
    """``design`` (one value per element, in [0, 1]) filtered, projected, and fixed in the mount zones."""
    weights = filter_matrix(mesh, options.radius) if weights is None else weights
    start = np.where(mesh.solid, 1.0, np.where(mesh.void, 0.0, np.clip(design, 0.0, 1.0)))
    rho = project(weights @ start, options.beta, options.eta)
    return np.where(mesh.solid, 1.0, np.where(mesh.void, 0.0, rho))


def interpolate(rho: np.ndarray, options: DensityOptions) -> np.ndarray:
    """SIMP with a floor: an element's factor on stiffness and mass."""
    return options.a_min + (1.0 - options.a_min) * np.clip(rho, 0.0, 1.0) ** options.exponent


def design_gradient(mesh: Background, design: np.ndarray, factor_gradient: np.ndarray, options: DensityOptions,
                    weights=None) -> np.ndarray:
    """A gradient with respect to the elements' factors, taken back through the interpolation, the
    projection and the filter to the design variables. Zero on the fixed elements."""
    weights = filter_matrix(mesh, options.radius) if weights is None else weights
    fixed = mesh.solid | mesh.void
    start = np.where(mesh.solid, 1.0, np.where(mesh.void, 0.0, np.clip(design, 0.0, 1.0)))
    filtered = weights @ start
    rho = np.where(mesh.solid, 1.0, np.where(mesh.void, 0.0, project(filtered, options.beta, options.eta)))
    d_factor = (1.0 - options.a_min) * options.exponent * np.clip(rho, 0.0, 1.0) ** (options.exponent - 1.0)
    low, high = np.tanh(options.beta * options.eta), np.tanh(options.beta * (1.0 - options.eta))
    d_project = options.beta / np.cosh(options.beta * (filtered - options.eta)) ** 2 / (low + high)
    rho_bar = np.where(fixed, 0.0, np.asarray(factor_gradient) * d_factor)
    start_bar = weights.T @ (rho_bar * d_project)
    return np.where(fixed, 0.0, start_bar)


def volume_gradient(mesh: Background, design: np.ndarray, options: DensityOptions, weights=None) -> np.ndarray:
    """d ``volume_fraction(physical_density(design))`` / d design."""
    weights = filter_matrix(mesh, options.radius) if weights is None else weights
    fixed = mesh.solid | mesh.void
    start = np.where(mesh.solid, 1.0, np.where(mesh.void, 0.0, np.clip(design, 0.0, 1.0)))
    filtered = weights @ start
    low, high = np.tanh(options.beta * options.eta), np.tanh(options.beta * (1.0 - options.eta))
    d_project = options.beta / np.cosh(options.beta * (filtered - options.eta)) ** 2 / (low + high)
    rho_bar = np.where(fixed, 0.0, mesh.volumes / mesh.bar_volume)
    return np.where(fixed, 0.0, weights.T @ (rho_bar * d_project))


def volume_fraction(mesh: Background, rho: np.ndarray) -> float:
    """Material volume as a fraction of the bar's."""
    return float((rho * mesh.volumes).sum() / mesh.bar_volume)


def specimen(mesh: Background, rho: np.ndarray | None, options: DensityOptions = DensityOptions(), *,
             youngs_modulus: float = specimen_module.YOUNGS_MODULUS,
             poisson_ratio: float = specimen_module.POISSON_RATIO) -> specimen_module.Specimen:
    """The background mesh, with quadratic tets, as a specimen whose elements carry ``a(rho)``.

    ``rho`` ``None``: no factors at all (a plain specimen of the whole mesh).
    """
    mu, lam = specimen_module.lame_parameters(youngs_modulus, poisson_ratio)
    plain = specimen_module.assemble_specimen(mesh.points, mesh.tets, mesh.base_nodes, mesh.moving_nodes,
                                              mu=mu, lam=lam, dt=options.dt, quadratic=True)
    if rho is None:
        return plain
    return plain.with_factors(interpolate(rho, options))


# ---- what nearly empty material does to the solver ----------------------------------------

def _deformation_extremes(rest, tets, positions, groups: dict) -> dict:
    """Per group of elements: the smallest ``det F`` and the largest principal stretch over a rollout
    (corner-affine deformation gradient)."""
    X = rest[tets]
    inverse = np.linalg.inv(np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=-1))
    smallest, largest = np.full(len(tets), np.inf), np.zeros(len(tets))
    for frame in positions:
        x = frame[tets]
        F = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=-1) @ inverse
        smallest = np.minimum(smallest, np.linalg.det(F))
        largest = np.maximum(largest, np.linalg.svd(F, compute_uv=False)[:, 0])
    return {name: {"min_det_F": float(smallest[mask].min()), "max_stretch": float(largest[mask].max()),
                   "inverted": int((smallest[mask] <= 0.0).sum()), "elements": int(mask.sum())}
            for name, mask in groups.items() if mask.any()}


def evaluate(mesh: Background, rho, control, options: DensityOptions, *, noise=None, label: str = "", log=print) -> dict:
    """One rollout with tangents on the density model: log det, and how the solver fared.

    A failure of the solver (a step that does not converge, a tangent that is refused) is
    recorded, not raised.
    """
    from diff_mat_char.experiment_design import trajectory
    from diff_mat_char.geometry_design import optimize_geometry as geometry

    design_options = geometry.Options(dt=options.dt)
    spline = geometry._spline(control, design_options)
    noise = design_options.noise if noise is None else noise
    body = specimen(mesh, rho, options)
    reports = []

    def watch(solver_, problem, state, result):
        report = result.carry.report
        reports.append((int(report.passes), int(report.cg_iterations), float(report.residual), bool(report.stalled)))

    record = {"label": label, "spacing": mesh.spacing, "a_min": options.a_min if rho is not None else None,
              "nodes": int(body.rest_positions.shape[0]), "elements": int(len(mesh.tets))}
    started = time.perf_counter()
    try:
        result = sensitivities.tangent_sensitivities(body, spline)
        info = information.fisher_information(result.jacobian, noise)
        record["log_det"] = float(information.log_det(info))
        record["peak_force"] = float(np.abs(result.wrenches[:, :3]).max())
        record["peak_torque"] = float(np.abs(result.wrenches[:, 3:]).max())
    except Exception as error:  # the measurement is that it failed, and how
        record["failed"] = f"{type(error).__name__}: {str(error)[:200]}"
    record["seconds"] = time.perf_counter() - started
    # A second, plain rollout for the solver's own counts and the deformed states.
    try:
        rest = body.rest_positions
        run = rollout.roll_out(body, spline.targets(rest[body.moving_vertices], body.moving_center, options.dt),
                               observer=watch)
        counts = np.asarray(reports, dtype=float)
        record.update(newton_passes_mean=float(counts[:, 0].mean()), newton_passes_max=int(counts[:, 0].max()),
                      cg_mean=float(counts[:, 1].mean()), cg_max=int(counts[:, 1].max()),
                      residual_max=float(counts[:, 2].max()), stalled_steps=int(counts[:, 3].sum()))
        groups = {"all": np.ones(len(mesh.tets), dtype=bool)}
        if rho is not None:
            groups.update(solid=np.asarray(rho) > 0.5, empty=np.asarray(rho) <= 0.5)
        record["deformation"] = _deformation_extremes(mesh.points, mesh.tets, np.asarray(run.positions)[:, :len(mesh.points)], groups)
    except Exception as error:
        record["rollout_failed"] = f"{type(error).__name__}: {str(error)[:200]} (after {len(reports)} steps)"
    log(f"  {label:34s} h {mesh.spacing:g}  a_min {record['a_min']}  "
        + (f"log det {record['log_det']:.3f}" if "log_det" in record else f"FAILED {record.get('failed', '')[:60]}")
        + (f"  Newton {record['newton_passes_mean']:.1f} (max {record['newton_passes_max']})  CG {record['cg_mean']:.0f} "
           f"(max {record['cg_max']})" if "cg_mean" in record else f"  rollout FAILED {record.get('rollout_failed', '')[:60]}")
        + f"  {record['seconds']:.0f} s")
    return record


def study(spacings=(5.0, 2.5), floors=(1e-1, 1e-2, 1e-3, 1e-4, 1e-6), out: Path | None = DEFAULT_RECORD,
          log=print) -> dict:
    """The bar and a perforated bar, as density fields in the envelope, against the same elements
    meshed alone, under the bar's best trajectory: log det and the solver's behaviour against
    ``a_min`` and the grid spacing."""
    from diff_mat_char.geometry_design import designs

    control = designs.load_bar_trajectory()
    config = sdf.SDFConfig()
    record = {"trajectory": "the bar's best (assets/designs/t4_bar_trajectory.json)", "rows": []}
    for spacing in spacings:
        alone = background(config, spacing, envelope=False)
        record["rows"].append(evaluate(alone, None, control, DensityOptions(spacing=spacing),
                                       label="bar, its own elements only", log=log))
        mesh = background(config, spacing)
        for name, rho in (("bar in void", bar_density(mesh)), ("perforated bar in void", perforated_density(mesh))):
            for floor in floors:
                record["rows"].append(evaluate(mesh, rho, control, DensityOptions(spacing=spacing, a_min=floor),
                                               label=name, log=log))
                if out is not None:
                    Path(out).write_text(json.dumps(record, indent=1))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", action="store_true", help="the measurement of the density model (see above)")
    parser.add_argument("--spacings", type=float, nargs="*", default=[5.0, 2.5])
    parser.add_argument("--floors", type=float, nargs="*", default=[1e-1, 1e-2, 1e-3, 1e-4, 1e-6])
    parser.add_argument("--out", type=Path, default=DEFAULT_RECORD)
    args = parser.parse_args()
    if args.study:
        study(tuple(args.spacings), tuple(args.floors), args.out)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
