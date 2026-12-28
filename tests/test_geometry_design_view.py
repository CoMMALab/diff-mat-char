"""The viewer: a closed surface through the mid-edge nodes, and a page that carries its data."""

import json
import re

import numpy as np

from diff_mat_char.geometry_design import element_audit, view


def _saved():
    rest, tets = element_audit.box(2, 1, 1, (2.0, 1.0, 1.0))
    positions = np.stack([rest * np.array([1.0, 1.0, 1.0 + 0.2 * k]) for k in range(3)]).astype(np.float32)
    base = np.where(rest[:, 0] < 1e-9)[0]
    moving = np.where(rest[:, 0] > 2.0 - 1e-9)[0]
    return {"rest": rest, "tets": tets, "positions": positions, "dt": 0.02, "keep_every": 1, "log_det": 30.0,
            "edge_length": 1.0, "usage": np.linspace(0.1, 0.6, 8), "wrenches": np.ones((2, 6)),
            "base_vertices": base, "moving_vertices": moving}


def test_the_surface_of_a_box_is_closed_and_uses_the_mid_edge_nodes():
    saved = _saved()
    triangles, lines = view.surface(saved["tets"])
    # 2 x 1 x 1 cubes: 10 unit squares of surface, 2 corner triangles each, 4 drawn triangles per face.
    assert triangles.shape == (10 * 2 * 4, 3)
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    assert np.all(count == 2)  # watertight
    area = 0.5 * np.linalg.norm(np.cross(saved["rest"][triangles[:, 1]] - saved["rest"][triangles[:, 0]],
                                         saved["rest"][triangles[:, 2]] - saved["rest"][triangles[:, 0]]), axis=1).sum()
    assert abs(area - 10.0) < 1e-12
    assert triangles.max() >= int(saved["tets"][:, :4].max()) + 1  # mid-edge nodes are drawn
    assert lines.shape[1] == 2


def test_the_node_fields_read_a_homogeneous_stretch():
    saved = _saved()
    largest, smallest = view.node_fields(saved["rest"], saved["tets"], saved["positions"])
    np.testing.assert_allclose(largest[2], 1.4, atol=1e-6)
    np.testing.assert_allclose(smallest[2], 1.0, atol=1e-6)


def test_the_page_is_self_contained_and_carries_every_frame():
    saved = _saved()
    html = view.page(saved, "a box")
    assert "http://" not in html and "https://" not in html  # nothing from the network
    data = json.loads(re.search(r"const D = (\{.*?\});\n", html, re.S).group(1))
    assert data["frames"] == 3 and data["title"] == "a box"
    assert len(data["wrenches"]) == 3 and data["wrenches"][0] == [0.0] * 6
    import base64

    assert len(base64.b64decode(data["positions"])) == 3 * data["nodes"] * 3 * 2
    assert abs(data["stretchTop"] - 1.4) < 1e-6
