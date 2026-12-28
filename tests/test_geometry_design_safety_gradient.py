"""Thrust 5, step 2: the safety measures as smooth functions with derivatives (no simulation)."""

import dataclasses

import numpy as np
import pytest

from diff_mat_char.experiment_design import specimen as specimen_module
from diff_mat_char.geometry_design import constraints, safety, safety_gradient


@pytest.fixture(scope="module", params=[False, True], ids=["linear", "quadratic"])
def bar(request):
    return specimen_module.load_beam(5.0, quadratic=request.param)


def _frames(rest, count=3):
    """A made-up trajectory: the bar pulled, twisted and bent a little more at every step."""
    out = []
    for k in range(1, count + 1):
        a = 0.25 * k / count
        x, y, z = rest.T
        angle = 0.016 * a * z
        c, s = np.cos(angle), np.sin(angle)
        out.append(np.stack([c * x - s * y + 0.002 * a * z * z, s * x + c * y, z * (1.0 + 0.6 * a) + 0.004 * a * x * z], axis=1))
    return np.array(out)


def test_the_hard_maxima_of_the_readings_are_the_safety_measures(bar):
    positions = _frames(np.asarray(bar.rest_positions))
    smooth = safety_gradient.SmoothSafety(bar, constraints.BONDED, sharpness=160.0, kind="lse")
    expected = safety.limit_usage(safety.SafetyMeasures(bar).over(positions), constraints.BONDED)
    np.testing.assert_allclose(smooth.read(positions).exact(), expected, rtol=1e-12)


def test_the_two_smooth_maxima_bracket_the_hard_one_and_close_on_it_as_they_sharpen(bar):
    positions = _frames(np.asarray(bar.rest_positions))
    found = safety_gradient.SmoothSafety(bar, constraints.BONDED).read(positions)
    exact = found.exact()
    gaps = []
    for sharpness in (40.0, 160.0, 640.0):
        above, below = found.smooth(sharpness, "lse"), found.smooth(sharpness, "mean")
        assert np.all(above >= exact) and np.all(below <= exact)
        gaps.append(above - below)
    assert np.all(gaps[0] > gaps[1]) and np.all(gaps[1] > gaps[2])


@pytest.mark.parametrize("kind", safety_gradient.KINDS)
def test_the_gradients_match_finite_differences_of_the_same_smooth_function(bar, kind):
    rest = np.asarray(bar.rest_positions)
    positions = _frames(rest)
    smooth = safety_gradient.SmoothSafety(bar, constraints.BONDED, sharpness=40.0, kind=kind)
    found = smooth.read(positions)
    masks, references = smooth._masks(found)
    value, d_positions, d_rest = smooth.value_and_gradients(positions, masks=masks, references=references)
    np.testing.assert_allclose(value, smooth.usage(positions, found=found), rtol=1e-12)
    rng = np.random.default_rng(0)
    along_positions, along_rest = rng.standard_normal(positions.shape), rng.standard_normal(rest.shape)
    if bar.quadratic:  # a mid-edge node rests at the midpoint of its corners
        pairs, corners = np.asarray(bar.edge_corners), bar.corner_count
        along_rest[corners:] = 0.5 * (along_rest[pairs[:, 0]] + along_rest[pairs[:, 1]])
    step = 1.0e-6
    for direction, gradient, moves_rest in ((along_positions, d_positions, False), (along_rest, d_rest, True)):
        def at(scale):
            if moves_rest:
                return smooth.value_and_gradients(positions, rest + scale * direction, masks=masks, references=references)[0]
            return smooth.value_and_gradients(positions + scale * direction, masks=masks, references=references)[0]

        difference = (at(step) - at(-step)) / (2.0 * step)
        analytic = np.array([np.vdot(gradient[measure], direction) for measure in range(3)])
        # Measured: 3e-8 at worst (round-off of a central difference with this step).
        np.testing.assert_allclose(analytic, difference, rtol=1.0e-6)


def test_entries_far_below_the_maximum_are_left_out_and_cost_nothing():
    bar = specimen_module.load_beam(5.0, quadratic=True)
    positions = _frames(np.asarray(bar.rest_positions))
    sharp = safety_gradient.SmoothSafety(bar, constraints.BONDED, sharpness=640.0, kind="lse")
    found = sharp.read(positions)
    masks, _ = sharp._masks(found)
    assert masks[0].sum() < masks[0].size  # the window cuts
    np.testing.assert_allclose(sharp.usage(positions, found=found), found.smooth(640.0, "lse"), atol=1e-12)


# ---- compression (Thrust 6, step 4) ------------------------------------------------------------

def _squeezed(rest, count=3):
    """A made-up trajectory that compresses one side: the bar shortened and bent more at every step."""
    out = []
    for k in range(1, count + 1):
        a = 0.3 * k / count
        x, y, z = rest.T
        out.append(np.stack([x * (1.0 + 0.3 * a) + 0.004 * a * z * z, y * (1.0 + 0.1 * a) + 0.002 * a * x * z,
                             z * (1.0 - 0.8 * a) - 0.02 * a * x * z], axis=1))
    return np.array(out)


def test_the_hard_compression_usage_is_the_safety_measure_against_the_limit(bar):
    positions = _squeezed(np.asarray(bar.rest_positions))
    smooth = safety_gradient.SmoothCompression(bar, 0.65)
    found = safety.SafetyMeasures(bar).over(positions)
    assert found.compression < 0.9  # the trajectory does compress
    assert smooth.exact(positions) == pytest.approx((1.0 - found.compression) / 0.35, rel=1e-10)
    assert safety.compression_usage(found, constraints.LIMITS) == pytest.approx(smooth.exact(positions), rel=1e-10)
    assert constraints.LIMITS.min_nonlocal_compression == 0.65
    # Everything made before Thrust 6 had no compression limit, and still has none.
    assert constraints.BONDED.min_nonlocal_compression == constraints.RIGID.min_nonlocal_compression == 0.0
    assert safety.compression_usage(found, constraints.BONDED) == 0.0


def test_the_smooth_compression_brackets_the_hard_one(bar):
    positions = _squeezed(np.asarray(bar.rest_positions))
    smooth = safety_gradient.SmoothCompression(bar, 0.65)
    exact = smooth.exact(positions)
    gaps = []
    for sharpness in (40.0, 160.0, 640.0):
        above = smooth.usage(positions, kind="lse", sharpness=sharpness)
        below = smooth.usage(positions, kind="mean", sharpness=sharpness)
        assert above >= exact >= below
        gaps.append(above - below)
    assert gaps[0] > gaps[1] > gaps[2]


@pytest.mark.parametrize("kind", safety_gradient.KINDS)
def test_the_compression_gradients_match_finite_differences(bar, kind):
    rest = np.asarray(bar.rest_positions)
    positions = _squeezed(rest)
    smooth = safety_gradient.SmoothCompression(bar, 0.65, sharpness=40.0, kind=kind)
    mask, reference = smooth._mask(*smooth.read(positions)[:3])
    value, d_positions, d_rest = smooth.value_and_gradients(positions, mask=mask, reference=reference)
    assert value == pytest.approx(smooth.usage(positions), rel=1e-12)
    rng = np.random.default_rng(0)
    along_positions, along_rest = rng.standard_normal(positions.shape), rng.standard_normal(rest.shape)
    if bar.quadratic:
        pairs, corners = np.asarray(bar.edge_corners), bar.corner_count
        along_rest[corners:] = 0.5 * (along_rest[pairs[:, 0]] + along_rest[pairs[:, 1]])
    step = 1.0e-6
    for direction, gradient, moves_rest in ((along_positions, d_positions, False), (along_rest, d_rest, True)):
        def at(scale):
            if moves_rest:
                return smooth.value_and_gradients(positions, rest + scale * direction, mask=mask, reference=reference)[0]
            return smooth.value_and_gradients(positions + scale * direction, mask=mask, reference=reference)[0]

        difference = (at(step) - at(-step)) / (2.0 * step)
        # The usage is of order 1 and the step 1e-6, so the central difference carries a
        # round-off of about 1e-16 / 1e-6 = 1e-10 in absolute terms; a derivative as small as
        # 6e-5 (the weighted mean along rest positions, measured) is known no better than that.
        np.testing.assert_allclose(np.vdot(gradient, direction), difference, rtol=1.0e-6, atol=3.0e-10)


def test_without_a_limit_the_compression_is_switched_off(bar):
    positions = _squeezed(np.asarray(bar.rest_positions))
    off = safety_gradient.SmoothCompression(bar, constraints.BONDED.min_nonlocal_compression)
    value, d_positions, d_rest = off.value_and_gradients(positions)
    assert value == 0.0 and not d_positions.any() and not d_rest.any()
    assert off.usage(positions) == 0.0 and off.exact(positions) == 0.0


# ---- through the geometry adjoint (Thrust 5, step 3) -------------------------------------------

@pytest.mark.cuda
def test_the_adjoint_carries_each_smooth_measure_to_the_ffd_design_variables():
    """Each smooth usage as a ``state_cost`` of the information gradient, pulled back through
    the free-form-deformation map, against a central difference of full rollouts on the same
    mesh. Held to the 2e-4 of the information gradient's own test (measured: 4.4e-6 at
    worst on the full trajectory, 5.5e-6 here). With no cost the gradient is the information gradient's."""
    import jax.numpy as jnp

    from diff_mat_char.experiment_design import rollout
    from diff_mat_char.experiment_design.trajectory import PoseSpline
    from diff_mat_char.geometry_design import backend as backends
    from diff_mat_char.geometry_design import ffd, information_gradient, tetmesh

    backend = ffd.FreeFormDeformation()
    bar = specimen_module.load_beam(5.0, dt=2.0e-3, quadratic=True)

    class Built:
        specimen = bar
        points = bar.rest_positions[: bar.corner_count]
        tets = bar.corner_tets
        boundary_vertices = np.unique(tetmesh.boundary_triangles(bar.corner_tets))

    design = np.random.default_rng(4).normal(size=backend.size)
    design *= 0.2 / backend.gradient_size(design)
    realization = backends.MapRealization(backend, design, Built)
    # Eight times the motion of the information gradient's test: the usages reach 0.1 to 0.3. Near
    # zero usage the smooth stretch is not a smooth function of the design (at rest the principal
    # stretches coincide, and which elements are left out for that changes from one evaluation
    # to the next); measured there, the stretch derivative does not settle with the step.
    control = 8.0 * np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.4, -0.3, 0.6, 0.01, -0.012, 0.015]])
    spline = PoseSpline(jnp.asarray(control), duration=10 * 2.0e-3)
    base = realization.specimen
    smooth = safety_gradient.SmoothSafety(base, constraints.BONDED)

    def usage(at):
        moved = base.with_rest_positions(realization.nodes(at))
        rest = moved.rest_positions
        run = rollout.roll_out(moved, spline.targets(rest[moved.moving_vertices], moved.moving_center, 2.0e-3))
        # ``roll_out`` returns the rest state first; the adjoint's cost sees the simulated steps.
        return smooth.usage(np.asarray(run.positions)[1:], rest)

    plain = realization.pull(design, information_gradient.log_det_shape_gradient(base, spline).rest_gradient)
    gradients = []
    for measure in range(3):
        found = information_gradient.log_det_shape_gradient(
            base, spline, state_cost=safety_gradient.measure_cost(smooth, measure))
        gradients.append(plain - realization.pull(design, found.rest_gradient))  # the objective is log det minus the cost
    assert np.all(np.abs(np.array(gradients)).max(axis=1) > 0.0)
    step = 1.0e-3
    for seed in (0, 1, 2):
        direction = np.random.default_rng(seed).normal(size=backend.size)
        direction /= np.abs(realization.motion_jacobian(design) @ direction).max()  # 1 mm of boundary motion
        numeric = (usage(design + step * direction) - usage(design - step * direction)) / (2.0 * step)
        analytic = np.array([gradient @ direction for gradient in gradients])
        assert np.all(np.abs(analytic - numeric) < 2.0e-4 * np.abs(numeric)), (seed, analytic, numeric)


@pytest.mark.cuda
def test_the_adjoint_carries_the_smooth_compression_to_the_ffd_design_variables():
    """As the test above, for the compression of Thrust 6: its smooth usage as a ``state_cost``,
    pulled back through the free-form-deformation map, against a central difference of full
    rollouts on the same mesh. Held to the same 2e-4."""
    import jax.numpy as jnp

    from diff_mat_char.experiment_design import rollout
    from diff_mat_char.experiment_design.trajectory import PoseSpline
    from diff_mat_char.geometry_design import backend as backends
    from diff_mat_char.geometry_design import ffd, information_gradient, tetmesh

    backend = ffd.FreeFormDeformation()
    bar = specimen_module.load_beam(5.0, dt=2.0e-3, quadratic=True)

    class Built:
        specimen = bar
        points = bar.rest_positions[: bar.corner_count]
        tets = bar.corner_tets
        boundary_vertices = np.unique(tetmesh.boundary_triangles(bar.corner_tets))

    design = np.random.default_rng(4).normal(size=backend.size)
    design *= 0.2 / backend.gradient_size(design)
    realization = backends.MapRealization(backend, design, Built)
    # The moving face pushed toward the base and tilted: the bar is compressed along its axis.
    control = 8.0 * np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.4, -0.3, -0.6, 0.01, -0.012, 0.015]])
    spline = PoseSpline(jnp.asarray(control), duration=10 * 2.0e-3)
    base = realization.specimen
    smooth = safety_gradient.SmoothCompression(base, 0.65)

    def usage(at):
        moved = base.with_rest_positions(realization.nodes(at))
        rest = moved.rest_positions
        run = rollout.roll_out(moved, spline.targets(rest[moved.moving_vertices], moved.moving_center, 2.0e-3))
        return smooth.usage(np.asarray(run.positions)[1:], rest)

    assert usage(design) > 0.1  # the trajectory does compress
    plain = realization.pull(design, information_gradient.log_det_shape_gradient(base, spline).rest_gradient)
    found = information_gradient.log_det_shape_gradient(base, spline, state_cost=smooth.cost())
    gradient = plain - realization.pull(design, found.rest_gradient)  # the objective is log det minus the cost
    assert np.abs(gradient).max() > 0.0
    step = 1.0e-3
    for seed in (0, 1, 2):
        direction = np.random.default_rng(seed).normal(size=backend.size)
        direction /= np.abs(realization.motion_jacobian(design) @ direction).max()  # 1 mm of boundary motion
        numeric = (usage(design + step * direction) - usage(design - step * direction)) / (2.0 * step)
        assert abs(gradient @ direction - numeric) < 2.0e-4 * abs(numeric), (seed, gradient @ direction, numeric)


def test_a_charge_is_zero_below_its_level_and_its_gradient_is_the_measures_weighted_by_the_excess():
    bar = specimen_module.load_beam(5.0, quadratic=True)
    rest = np.asarray(bar.rest_positions)
    positions = _frames(rest)
    smooth = safety_gradient.SmoothSafety(bar, constraints.BONDED)
    values, d_positions, d_rest = smooth.value_and_gradients(positions)
    assert safety_gradient.charge(smooth, 5.0, values.max() + 0.1)(positions, rest)[0] == 0.0
    level, record = values - np.array([0.1, 0.0, 0.2]), {}
    total, g_positions, g_rest = safety_gradient.charge(smooth, 5.0, level, record)(positions, rest)
    assert total == pytest.approx(5.0 * (0.1 ** 2 + 0.2 ** 2)) and record["charge"] == total
    np.testing.assert_allclose(g_positions, 2 * 5.0 * (0.1 * d_positions[0] + 0.2 * d_positions[2]), rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(g_rest, 2 * 5.0 * (0.1 * d_rest[0] + 0.2 * d_rest[2]), rtol=1e-10, atol=1e-14)
    both = safety_gradient.add_costs(None, safety_gradient.measure_cost(smooth, 0), safety_gradient.measure_cost(smooth, 1, 2.0))
    assert both(positions, rest)[0] == pytest.approx(values[0] + 2.0 * values[1])
    assert safety_gradient.add_costs(None) is None


# ---- in the shape optimizer (Thrust 5, step 4) --------------------------------------------------

@pytest.mark.cuda
@pytest.mark.skipif(not __import__("diff_mat_char.geometry_design.tetmesh", fromlist=["x"]).FTETWILD.exists(),
                    reason="needs the fTetWild binary")
def test_with_the_option_the_optimizers_merit_charges_the_smooth_usages_it_differentiates():
    """Four evaluations on a quadratic 5 mm mesh with the charge starting at half of each limit,
    so that it is active from the first one. Every row's charge is the weight times the squared
    excess of the smooth usages; the merit is log det minus every cost, the charge among them;
    the smooth usages are not below the exact ones. Off, the rows carry no smooth usage."""
    import dataclasses

    from diff_mat_char.geometry_design import ffd
    from diff_mat_char.geometry_design import optimize_geometry as geometry

    backend = ffd.FreeFormDeformation()
    control = geometry.optimize.load_controls(geometry.optimize.DESIGN_PATH)["optimized"]
    options = geometry.Options(edge_length=5.0, quadratic=True, updates=3, evaluations=4, equal_volume=True,
                               safety_gradient=True, safety_target=0.5, limits=constraints.BONDED)
    assert geometry.Options().safety_gradient  # the default since the close of Thrust 5
    history = geometry.optimize_shape(backend, backend.bar(), control, options, log=lambda *_: None).history
    assert len(history) >= 2
    for row in history:
        smooth, exact = np.array(row["smooth_safety_use"]), np.array(row["safety_use"])
        assert np.all(smooth >= exact - 1e-9)
        charge = options.safety_gradient_weight * np.sum(np.maximum(smooth - 0.5, 0.0) ** 2)
        assert row["safety_cost"] == pytest.approx(charge, rel=1e-9) and charge > 0.0
        assert row["merit"] == pytest.approx(
            row["log_det"] - row["wrench_cost"] - row["stretch_cost"] - row["safety_cost"] - row["field_penalty"], abs=1e-9)
    off = geometry.optimize_shape(backend, backend.bar(), control, dataclasses.replace(options, safety_gradient=False, evaluations=1),
                                  log=lambda *_: None).history
    assert off[0]["smooth_safety_use"] is None


def test_a_measure_without_a_limit_is_switched_off(bar):
    """The bond treated as rigid (no peel or shear limit): those usages and their gradients are
    zero and finite, and the stretch is what it is with the limits in place."""
    positions = _frames(np.asarray(bar.rest_positions))
    rigid = safety_gradient.SmoothSafety(bar)  # constraints.LIMITS: no peel or shear limit
    bonded = safety_gradient.SmoothSafety(bar, dataclasses.replace(constraints.LIMITS, max_peel=0.65, max_shear=0.65))
    values, d_positions, d_rest = rigid.value_and_gradients(positions)
    assert np.all(np.isfinite(values)) and np.all(values[1:] == 0.0)
    assert not d_positions[1:].any() and not d_rest[1:].any()
    reference = bonded.value_and_gradients(positions)
    assert values[0] == pytest.approx(reference[0][0], rel=1e-12) and reference[0][1] > 0.0
    np.testing.assert_allclose(d_rest[0], reference[2][0], atol=1e-12)
    np.testing.assert_allclose(rigid.usage(positions), values, atol=1e-12)
