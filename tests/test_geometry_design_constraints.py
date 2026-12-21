"""Thrust 2, step 6: every constraint is detected on a shape built to break it; the bar breaks none."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_mat_char.experiment_design import optimize, specimen
from diff_mat_char.geometry_design import constraints, sdf

CONFIG = sdf.SDFConfig()
BAR = sdf.init_params(CONFIG, jax.random.PRNGKey(0))
BAR_FIELD = constraints.field_of(CONFIG, BAR)
Z = 0.5 * CONFIG.length


def _box(half):
    """Exact distance field of a box of half-widths ``half`` centred where the bar is."""
    half, center = np.asarray(half, dtype=float), np.array([0.0, 0.0, Z])

    def field(p):
        q = jnp.abs(p - center) - half
        deepest = jnp.max(q, axis=-1)
        outside = deepest > 0
        return jnp.where(outside, jnp.sqrt(jnp.where(outside, jnp.sum(jnp.maximum(q, 0.0) ** 2, axis=-1), 1.0)),
                         deepest)
    return field


def _mid(p, half_length):
    """Negative within ``half_length`` of the mid-plane: restricts a cut to the free middle."""
    return jnp.abs(p[..., 2] - Z) - half_length


SHAPES = {
    # name: (field, the rule it is built to break)
    "wider than the envelope": (_box([16.0, 10.0, 40.0]), "envelope"),
    "too much volume": (_box([12.0, 10.0, 40.0]), "volume"),
    "too little volume": (_box([6.5, 10.0, 40.0]), "volume"),
    # A slab 3 mm thick across the middle 12 mm of the bar.
    "3 mm waist": (lambda p: jnp.maximum(BAR_FIELD(p),
                                         jnp.where(_mid(p, 6.0) < 0, jnp.abs(p[..., 0]) - 1.5, -1e3)), "feature"),
    # The bar cut through at mid-length by a 4 mm gap.
    "cut in two": (lambda p: jnp.maximum(BAR_FIELD(p), 2.0 - jnp.abs(p[..., 2] - Z)), "pieces"),
    # The bar plus a loose ball beside it.
    "loose piece": (lambda p: jnp.minimum(BAR_FIELD(p),
                                          jnp.linalg.norm(p - jnp.array([13.5, 0.0, Z]), axis=-1) - 2.5), "pieces"),
    "not a distance field": (lambda p: 3.0 * BAR_FIELD(p), "distance field"),
    # The bar with 1 mm shaved off one side over its whole length, mounting zones included.
    "mount changed": (lambda p: jnp.maximum(BAR_FIELD(p), p[..., 0] - 9.0), "mounting"),
}


def test_the_bar_satisfies_every_geometric_constraint():
    report = constraints.check_geometry(BAR_FIELD, CONFIG)
    assert report.violations() == []
    assert report.mount_change == 0.0
    assert report.envelope_margin == pytest.approx(5.0, abs=1e-9)  # 30 mm envelope, 20 mm bar
    assert report.volume_fraction == pytest.approx(1.0, abs=5e-3)
    assert report.minimum_feature >= 8.0  # nothing thinner than the probe's reach
    assert (report.bodies, report.joins_faces) == (1, True)
    assert report.eikonal < 0.02


@pytest.mark.parametrize("name", SHAPES)
def test_each_violation_is_detected(name):
    field, rule = SHAPES[name]
    violations = constraints.check_geometry(field, CONFIG).violations()
    assert any(rule in v for v in violations), f"{name}: expected a '{rule}' violation, got {violations}"


def test_shapes_break_only_what_they_are_built_to_break():
    """The checks do not fire on everything: a cut bar keeps its volume band, envelope and mounts."""
    report = constraints.check_geometry(SHAPES["cut in two"][0], CONFIG)
    assert len(report.violations()) == 1 and report.bodies == 2 and not report.joins_faces
    report = constraints.check_geometry(SHAPES["3 mm waist"][0], CONFIG)
    assert len(report.violations()) == 1 and report.minimum_feature == pytest.approx(3.0, abs=0.25)
    report = constraints.check_geometry(SHAPES["loose piece"][0], CONFIG)
    assert report.bodies == 2 and report.joins_faces  # the bar still joins the faces; the ball is extra


def test_measured_values_match_the_shapes():
    assert constraints.volume_fraction(_box([12.0, 10.0, 40.0]), CONFIG) == pytest.approx(1.2, abs=5e-3)
    assert constraints.volume_fraction(_box([6.5, 10.0, 40.0]), CONFIG) == pytest.approx(0.65, abs=5e-3)
    assert constraints.envelope_margin(_box([16.0, 10.0, 40.0]), CONFIG) == pytest.approx(-1.0, abs=1e-9)
    assert constraints.envelope_margin(_box([15.2, 10.0, 40.0]), CONFIG) < 0.0  # 0.2 mm over is caught
    assert constraints.envelope_margin(_box([14.8, 10.0, 40.0]), CONFIG) > 0.0
    assert constraints.mounts_unchanged(SHAPES["mount changed"][0], CONFIG) == pytest.approx(1.0, abs=0.05)
    for thickness in (3.0, 5.0):  # a wall on either side of the 4 mm limit
        wall = _box([0.5 * thickness, 10.0, 40.0])
        assert constraints.minimum_feature(wall, CONFIG) == pytest.approx(thickness, abs=0.25)


def test_a_random_neural_residual_never_changes_the_mounts():
    key = jax.random.PRNGKey(4)
    params = [(w + 0.3 * jax.random.normal(jax.random.fold_in(key, i), w.shape), b) for i, (w, b) in enumerate(BAR)]
    field = constraints.field_of(CONFIG, params)
    assert float(jnp.abs(field(jnp.array([[3.0, 2.0, Z]])) - BAR_FIELD(jnp.array([[3.0, 2.0, Z]])))[0]) > 1e-3
    assert constraints.mounts_unchanged(field, CONFIG) == 0.0


def test_stretch_is_measured_from_the_deformation():
    rest = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    stretched = rest * np.array([1.0, 0.8, 1.6])
    rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert constraints.max_principal_stretch(rest, tets, rest[None]) == pytest.approx(1.0)
    assert constraints.max_principal_stretch(rest, tets, (rest @ rotation.T)[None]) == pytest.approx(1.0)
    frames = np.stack([rest, stretched @ rotation.T])
    assert constraints.max_principal_stretch(rest, tets, frames) == pytest.approx(1.6)
    assert constraints.max_principal_stretch(rest, tets, frames) > constraints.LIMITS.max_stretch


def _scaled_last_layer(scale, seed=5):
    """The bar's network with a random last layer: a field ``scale`` away from the bar."""
    weight, bias = BAR[-1]
    key = jax.random.PRNGKey(seed)
    return BAR[:-1] + [(scale * jax.random.normal(key, weight.shape), bias + scale)]


def test_penalties_vanish_on_the_bar_and_grow_with_a_violation():
    assert float(constraints.volume_penalty(BAR_FIELD, CONFIG)) == 0.0
    assert float(constraints.envelope_penalty(BAR_FIELD, CONFIG)) == 0.0
    assert float(constraints.feature_penalty(BAR_FIELD, CONFIG)) == 0.0
    assert float(constraints.geometry_penalty(CONFIG, BAR)) < 1e-2  # only the Eikonal term at the bar's medial axis
    for name, penalty in (("too much volume", constraints.volume_penalty),
                          ("too little volume", constraints.volume_penalty),
                          ("wider than the envelope", constraints.envelope_penalty),
                          ("3 mm waist", constraints.feature_penalty)):
        assert float(penalty(SHAPES[name][0], CONFIG)) > 0.0, name


def test_penalty_gradients_point_back_inside_the_constraints():
    """For a neural field that is too thin, too fat, or thin-walled, a step down the penalty's
    gradient reduces the penalty and moves the measured quantity towards its limit."""
    def step(penalty, params, size, **fixed):
        value, gradient = jax.value_and_grad(
            lambda p: penalty(constraints.field_of(CONFIG, p), CONFIG, **fixed))(params)
        norm = np.sqrt(sum(float(jnp.vdot(w, w) + jnp.vdot(b, b)) for w, b in gradient))
        assert np.isfinite(norm) and norm > 0.0
        moved = [(w - size * gw / norm, b - size * gb / norm) for (w, b), (gw, gb) in zip(params, gradient)]
        return float(value), float(penalty(constraints.field_of(CONFIG, moved), CONFIG, **fixed)), moved

    fat = BAR[:-1] + [(BAR[-1][0], BAR[-1][1] - 3.0)]   # phi lowered by up to 3 mm: fatter
    thin = BAR[:-1] + [(BAR[-1][0], BAR[-1][1] + 3.5)]  # raised: thinner
    for params, towards in ((fat, -1.0), (thin, 1.0)):
        field = constraints.field_of(CONFIG, params)
        before = constraints.volume_fraction(field, CONFIG)
        assert any("volume" in v for v in constraints.check_geometry(field, CONFIG).violations())
        value, after_value, moved = step(constraints.volume_penalty, params, 0.05)
        after = constraints.volume_fraction(constraints.field_of(CONFIG, moved), CONFIG)
        assert after_value < value and towards * (after - before) > 0.0

    wide = BAR[:-1] + [(BAR[-1][0], BAR[-1][1] - 6.0)]  # bulges past the 30 mm envelope
    assert constraints.envelope_margin(constraints.field_of(CONFIG, wide), CONFIG) < 0.0
    value, after_value, moved = step(constraints.envelope_penalty, wide, 0.05)
    assert after_value < value

    waist = BAR[:-1] + [(BAR[-1][0], BAR[-1][1] + 8.6)]  # a neck under 4 mm across
    field = constraints.field_of(CONFIG, waist)
    assert constraints.minimum_feature(field, CONFIG) < constraints.LIMITS.minimum_feature
    value, after_value, moved = step(constraints.feature_penalty, waist, 0.05,
                                     probes=constraints.feature_probes(field, CONFIG))
    assert value > 0.0 and after_value < value

    # The summed penalty differentiates too, with the probes found outside the gradient.
    probes = constraints.feature_probes(field, CONFIG)
    gradient = jax.grad(lambda p: constraints.geometry_penalty(CONFIG, p, probes=probes))(waist)
    assert all(bool(jnp.all(jnp.isfinite(w)) and jnp.all(jnp.isfinite(b))) for w, b in gradient)


@pytest.mark.cuda
def test_the_bar_stays_inside_the_mechanical_limits_on_the_committed_trajectories():
    beam = specimen.load_beam(5.0, dt=0.02)
    problem = optimize.DesignProblem(beam, duration=2.0)
    controls = optimize.load_controls(optimize.DESIGN_PATH)
    for name, control in controls.items():
        evaluation = problem.evaluate(control)
        assert evaluation.feasible, f"{name}: usage {evaluation.usage}"
        stretch = constraints.trajectory_stretch(beam, problem.spline(control), config=CONFIG)
        assert 1.0 < stretch <= constraints.LIMITS.max_stretch, f"{name}: stretch {stretch}"
        print(f"{name}: largest stretch {stretch:.3f}, largest limit use {evaluation.usage.max():.3f}")


@pytest.mark.cuda
def test_mechanical_violations_are_detected():
    """A pull far past the rig's limits: both the stretch and the wrench checks fire."""
    beam = specimen.load_beam(5.0, dt=0.02)
    problem = optimize.DesignProblem(beam, duration=2.0)
    control = np.zeros((3, 6))
    control[:, 2] = 60.0  # 60 mm of extension on an 80 mm bar
    evaluation = problem.evaluate(control)
    assert evaluation.simulated and not evaluation.feasible
    assert evaluation.usage[2] > 1.0  # axial force
    assert constraints.trajectory_stretch(beam, problem.spline(control), config=CONFIG) > constraints.LIMITS.max_stretch


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_gently_rippled_bar_has_no_thin_feature(seed):
    """Rays that start next to an edge run along the adjacent face and can leave through it
    sideways when that face is not perfectly flat. That is not a thin wall and must not count."""
    weight, bias = BAR[-1]
    params = BAR[:-1] + [(0.03 * jax.random.normal(jax.random.PRNGKey(seed), weight.shape), bias)]
    field = constraints.field_of(CONFIG, params)
    points, _ = constraints.surface_samples(field, CONFIG)
    assert 0.05 < float(jnp.abs(BAR_FIELD(jnp.asarray(points))).max()) < 1.0  # rippled, by under 1 mm
    assert constraints.minimum_feature(field, CONFIG) >= 8.0
    assert float(constraints.feature_penalty(field, CONFIG)) == 0.0


def test_the_stretch_limit_applies_to_the_part_the_design_can_change():
    """Tets within the mounting zone of a face are left out: the strain at the rim of a bonded
    face is singular, the same in every design, and its mesh value has no limit under refinement."""
    rest = np.array([[0.0, 0, 2], [1, 0, 2], [0, 1, 2], [0, 0, 3],      # near the fixed face
                     [0.0, 0, 40], [1, 0, 40], [0, 1, 40], [0, 0, 41],  # mid-length
                     [0.0, 0, 77], [1, 0, 77], [0, 1, 77], [0, 0, 78]])  # near the driven face
    tets = np.arange(12).reshape(3, 4)
    keep = constraints.designable_tets(CONFIG, rest, tets)
    assert keep.tolist() == [False, True, False]
    stretched = rest.copy()
    stretched[:4] = rest[:4] * np.array([2.0, 1.0, 1.0])  # the tet by the fixed face doubled in x
    stretched[4:8] = rest[4:8] * np.array([1.2, 1.0, 1.0])
    assert constraints.max_principal_stretch(rest, tets, stretched[None]) == pytest.approx(2.0)
    assert constraints.max_principal_stretch(rest, tets[keep], stretched[None]) == pytest.approx(1.2)


# ---- Thrust 4, step 2c: what the sampled checks resolve -------------------------------------

def _cut(width, normal, offset=0.0):
    """The bar with a planar slab ``width`` thick removed across it: two pieces."""
    normal = jnp.asarray(np.asarray(normal, dtype=float) / np.linalg.norm(normal))
    centre = jnp.array([0.0, 0.0, Z + offset])
    return lambda p: jnp.maximum(BAR_FIELD(p), 0.5 * width - jnp.abs(jnp.sum((p - centre) * normal, axis=-1)))


def _membrane(diameter, thickness, y=0.0, z=Z):
    """The bar with a blind round hole from its +x face that leaves ``thickness`` at the -x face."""
    def field(p):
        radial = jnp.sqrt((p[..., 1] - y) ** 2 + (p[..., 2] - z) ** 2) - 0.5 * diameter
        return jnp.maximum(BAR_FIELD(p), -jnp.maximum(radial, (-10.0 + thickness) - p[..., 0]))
    return field


@pytest.mark.parametrize("normal, offset", [((0, 0, 1), 0.13), ((0.3, -0.5, 1), -3.7), ((1, 1, 1), 5.2),
                                             ((-0.7, 0.2, 1), 0.0)])
def test_a_cut_just_wider_than_the_grid_spacing_separates_the_pieces(normal, offset):
    """The stated resolution of the connectivity check is its grid spacing, 0.5 mm."""
    bodies, joins = constraints.connected_bodies(_cut(0.6, normal, offset), CONFIG)
    assert bodies == 2 and not joins


def test_a_crack_well_under_the_grid_spacing_is_not_seen_and_is_reported_as_one_piece():
    """What a smaller defect does: it passes. (0.3 mm: none of 20 random cuts was caught.)"""
    assert constraints.connected_bodies(_cut(0.3, (0.3, -0.5, 1), -3.7), CONFIG) == (1, True)


@pytest.mark.parametrize("thickness", [3.6, 3.9, 3.95])
def test_a_wall_just_under_the_limit_is_read_as_what_it_is(thickness):
    """Stepping alone read a 3.8 mm wall as 4.0 and let it pass; the crossing is interpolated."""
    waist = lambda p: jnp.maximum(BAR_FIELD(p), jnp.where(_mid(p, 6.0) < 0, jnp.abs(p[..., 0]) - 0.5 * thickness, -1e3))
    found = constraints.minimum_feature(waist, CONFIG)
    assert found == pytest.approx(thickness, abs=0.02)
    assert found < constraints.LIMITS.minimum_feature


@pytest.mark.parametrize("diameter, y, z", [(1.5, 2.3, Z + 7.1), (1.5, -4.4, Z - 11.6), (1.0, 6.1, Z + 20.3),
                                            (4.0, 0.0, Z)])
def test_a_thin_membrane_over_a_patch_just_above_the_stated_resolution_is_found(diameter, y, z):
    """Stated resolution of the feature check: a thin region 1 mm across (surface sampled every
    1 mm). The second placement is one the old 2 mm sampling missed at 0.5 mm."""
    assert constraints.minimum_feature(_membrane(diameter, 2.0, y, z), CONFIG) < constraints.LIMITS.minimum_feature


def test_coarser_sampling_can_miss_a_small_thin_patch():
    """What a defect under the resolution does: it is not reported. A 2 mm membrane 0.5 mm
    across at this placement is missed with the surface sampled every 2 mm (the old default)
    and found at 1 mm."""
    field = _membrane(0.5, 2.0, -4.4, Z - 11.6)
    assert constraints.minimum_feature(field, CONFIG, spacing=2.0) >= constraints.LIMITS.minimum_feature
    assert constraints.minimum_feature(field, CONFIG) < constraints.LIMITS.minimum_feature


def test_a_mesh_in_two_pieces_is_counted_as_two():
    from diff_mat_char.geometry_design import optimize_geometry

    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [5, 6, 7, 8]])
    assert optimize_geometry.mesh_pieces(tets, 9) == 2
    assert optimize_geometry.mesh_pieces(tets[:2], 5) == 1
