"""Thrust 4, step 11: the demonstration script (the parts that need no simulation)."""

import numpy as np

from diff_mat_char.geometry_design import constraints, demo, designs, safety
from diff_mat_char.geometry_design import optimize_geometry as geometry


def _assessment(**changes):
    values = dict(volume=1.0, mount=0.0, feature=8.0, bodies=1, usage=0.9, stretch=1.4, nonlocal_stretch=1.4, peel=0.5)
    values.update(changes)
    report = constraints.GeometryReport(mount_change=values["mount"], envelope_margin=1.0, volume_fraction=values["volume"],
                                        minimum_feature=values["feature"], bodies=values["bodies"], joins_faces=True,
                                        eikonal=0.0)
    safe = safety.Safety(stretch=values["nonlocal_stretch"], peel=values["peel"], shear=0.5, traction=0.6)
    return geometry.Assessment(30.0, np.eye(2), np.full(8, values["usage"]), values["stretch"], report, [], 100, safe)


def test_each_control_fails_for_its_own_defect_and_only_for_it():
    options = designs.OPTIONS
    assert all(demo.controls(_assessment(), options).values())
    for change, control in ((dict(volume=1.006), "volume"), (dict(volume=0.994), "volume"), (dict(mount=0.01), "mounts"),
                            (dict(feature=3.9), "geometry"), (dict(bodies=2), "geometry"), (dict(usage=1.001), "rig"),
                            (dict(stretch=1.501), "stretch"), (dict(nonlocal_stretch=1.501), "safety"),
                            (dict(peel=0.651), "safety")):
        passed = demo.controls(_assessment(**change), options)
        assert [key for key, ok in passed.items() if not ok] == [control], change


def _results(values: dict, failing=(), scatter=None):
    out = {"edge_length": 2.5, "meshes": 2, "designs": {}}
    for name, (low, high) in values.items():
        out["designs"][name] = {"label": name, "variables": 0, "mean": 0.5 * (low + high), "low": low, "high": high,
                                "sd": 0.01, "recorded": None if scatter is None else {"sd": scatter.get(name, 0.0)},
                                "controls": {key: not (name in failing and key == "stretch") for key in demo.CONTROLS}}
    return out


def test_a_design_beats_another_only_clear_of_its_meshes_and_inside_every_control():
    values = {demo.BAR_T1: (28.4, 28.5), demo.BAR_BEST: (30.59, 30.61), "ffd, joint": (31.45, 31.47),
              "sections, joint": (30.60, 31.3), "topology, shape": (30.55, 30.65), demo.CONTROL: (30.51, 30.55)}
    results = _results(values)
    assert demo.beats(results, "ffd, joint", demo.BAR_BEST)
    assert not demo.beats(results, "sections, joint", demo.BAR_BEST)  # its lowest mesh is under the bar's highest
    assert not demo.beats(results, "topology, shape", demo.BAR_BEST)
    assert demo.beats(results, "neural, joint", demo.BAR_BEST) is None  # not run
    assert not demo.beats(_results(values, failing=("ffd, joint",)), "ffd, joint", demo.BAR_BEST)
    # A margin inside the recorded mesh scatter is not a win: 30.62 to 30.66 against 30.61 with 0.04 on record.
    close = dict(values, **{"topology, shape": (30.62, 30.66)})
    assert demo.beats(_results(close), "topology, shape", demo.BAR_BEST)
    assert not demo.beats(_results(close, scatter={"topology, shape": 0.04}), "topology, shape", demo.BAR_BEST)
    assert demo.beats(_results(close, scatter={"topology, shape": 0.04, "ffd, joint": 0.005}), "ffd, joint", demo.BAR_BEST)
    # Two meshes that pass do not overrule a record that has the design outside a limit.
    marked = _results(values)
    marked["designs"]["ffd, joint"]["recorded_inside"] = False
    assert not demo.beats(marked, "ffd, joint", demo.BAR_BEST)
    assert "outside a limit on record" in demo.summarize(marked)
    verdicts = {claim: holds for claim, holds, _ in demo.claims(results)}
    assert verdicts["the joint design beats the bar under its best trajectory (ffd)"]
    assert not verdicts["the density design's solid beats the bar (shape)"]
    assert not any("neural" in claim for claim in verdicts)  # claims about designs that were not run are not made
    text = demo.summarize(results)
    assert "PASS  the joint design beats the bar under its best trajectory (ffd)" in text
    assert "FAIL  the density design's solid beats the bar (shape)" in text


def test_the_committed_designs_the_demonstration_names_exist():
    saved = designs.saved_designs()
    for name, _ in demo.ROWS:
        if not name.startswith("topology, joint"):  # present once step 9 has run for the joint field
            assert name in saved, name


def test_the_summary_names_the_primary_candidate_with_its_verdict_and_its_controls():
    values = {demo.BAR_BEST: (30.59, 30.61), designs.PRIMARY: (31.45, 31.47)}
    lines = demo.primary(_results(values))
    assert lines[0].startswith("Primary candidate:") and "PASS against the bar" in lines[0] and "+0.840" in lines[0]
    assert any("thinnest wall" in line and "PASS" in line for line in lines)  # from the committed export
    assert "FAIL against the bar" in demo.primary(_results(values, failing=(designs.PRIMARY,)))[0]
    assert demo.primary(_results({demo.BAR_BEST: (30.59, 30.61)})) == []
    assert "Primary candidate:" in demo.summarize(_results(values))
