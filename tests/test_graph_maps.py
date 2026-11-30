import numpy as np
import pytest

from eda_graphs import (
    CHANNELS,
    build_cell_graph,
    build_hypergraph,
    feature_stack,
    hpwl,
    pin_density_map,
    pin_position,
    read_verilog,
    rudy_map,
    to_arrays,
)
from eda_graphs.cli import main


def test_pin_positions_respect_orientation(design, lib):
    # u1 at (1,1) N: ZN offset (0.29, 0.7)
    assert pin_position(design, lib, "u1", "ZN") == pytest.approx((1.29, 1.7))
    # u2 at (5,1) FS (mirror in y): A1 offset (0.10, 0.6) -> (0.10, 1.4-0.6)
    assert pin_position(design, lib, "u2", "A1") == pytest.approx((5.10, 1.8))
    # u4 at (20,20) S (180°): A offset (0.09, 0.6) -> (0.38-0.09, 1.4-0.6)
    assert pin_position(design, lib, "u4", "A") == pytest.approx((20.29, 20.8))
    assert pin_position(design, lib, "PIN", "out1") == (50.0, 1.0)
    assert pin_position(design, lib, "u5", "A") is None  # unplaced


def test_hpwl_positive_and_lib_matters(design, lib):
    assert hpwl(design, lib) > 0
    assert hpwl(design, lib) != hpwl(design, None)


def test_clique_graph(design, lib):
    G = build_cell_graph(design, lib, model="clique")
    assert G.number_of_nodes() == 6 + 3  # 6 cells + 3 IO pins
    # in1 is a 3-pin net -> clique weight 1/2 per edge
    assert G["u1"]["u2"]["weight"] == pytest.approx(0.5 + 1.0)  # in1 + n1
    assert not G.has_edge("u5", "u1")
    assert G.nodes["ram0"]["is_macro"] == 1.0
    assert G.nodes["PIN:in1"]["is_io"] == 1.0


def test_star_graph_uses_driver(design, lib):
    G = build_cell_graph(design, lib, model="star")
    # n3 driven by u3.Q -> edges u3-u4 and u3-ram0, but no u4-ram0
    assert G.has_edge("u3", "u4") and G.has_edge("u3", "ram0")
    assert not G.has_edge("u4", "ram0")


def test_max_degree_filter(design, lib):
    G = build_cell_graph(design, lib, max_degree=2)
    assert not G.has_edge("u3", "ram0")  # n3 has degree 3


def test_hypergraph(design, lib):
    H = build_hypergraph(design, lib)
    assert H.nodes["NET:n3"]["kind"] == "net"
    assert set(H["NET:n3"]) == {"u3", "u4", "ram0"}
    assert "NET:n4" not in H  # single-pin net dropped


def test_to_arrays(design, lib):
    G = build_cell_graph(design, lib)
    names, X, ei, w = to_arrays(G)
    assert X.shape == (len(names), 9) and X.dtype == np.float32
    assert ei.shape[0] == 2 and ei.shape[1] == 2 * G.number_of_edges() == w.shape[0]
    assert ei.max() < len(names)


def test_rudy_total_wirelength(design, lib):
    rudy = rudy_map(design, lib, (10, 10))
    assert rudy.shape == (10, 10) and (rudy >= 0).all()
    # Integrating RUDY over the die ~ total HPWL (exact up to tiny-box padding)
    tile_area = (50 / 10) ** 2
    assert rudy.sum() * tile_area >= hpwl(design, lib) * 0.99


def test_pin_density_counts(design, lib):
    pd_ = pin_density_map(design, lib, (5, 5))
    placed_pins = sum(
        pin_position(design, lib, c, p) is not None
        for n in design.nets.values()
        for c, p in n.connections
    )
    assert pd_.sum() == placed_pins


def test_feature_stack(design, lib):
    stack = feature_stack(design, lib, (16, 16))
    assert stack.shape == (len(CHANNELS), 16, 16)
    macro = stack[CHANNELS.index("macro_mask")]
    # ram0 covers 20x20 um of a 50x50 die = 16% of area
    assert macro.sum() * (50 / 16) ** 2 == pytest.approx(400, rel=1e-6)


def test_verilog_to_graph(data_dir, lib):
    d = read_verilog(data_dir / "tiny.v").to_design()
    G = build_cell_graph(d, lib, model="star")
    assert G.has_edge("u1", "u2")


def test_cli(data_dir, tmp_path, capsys):
    lef = str(data_dir / "tiny.lef")
    assert main(["info", str(data_dir / "tiny.def"), "--lef", lef]) == 0
    assert '"components": 6' in capsys.readouterr().out
    out = tmp_path / "g.npz"
    assert main(["graph", str(data_dir / "tiny.def"), "--lef", lef, "-o", str(out)]) == 0
    assert np.load(out)["x"].shape[1] == 9
    out2 = tmp_path / "m.npz"
    assert (
        main(
            ["maps", str(data_dir / "tiny.def"), "--lef", lef, "--grid", "8", "8", "-o", str(out2)]
        )
        == 0
    )
    assert np.load(out2)["maps"].shape == (5, 8, 8)
    assert main(["info", str(data_dir / "tiny.v"), "--lef", lef]) == 0


def test_to_pyg(design, lib):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from eda_graphs import to_pyg

    data = to_pyg(build_cell_graph(design, lib))
    assert data.x.shape == (9, 9) and data.edge_index.dtype == torch.long
