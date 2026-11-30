import pytest

from eda_graphs import parse_verilog, read_verilog


def test_lef_macros(lib):
    assert set(lib.macros) == {"INV_X1", "NAND2_X1", "DFF_X1", "SRAM_8x8"}
    inv = lib["INV_X1"]
    assert (inv.width, inv.height) == (0.38, 1.4)
    assert inv.pins["A"].direction == "INPUT"
    assert inv.pins["ZN"].offset == pytest.approx((0.29, 0.7))
    assert inv.pins["VDD"].use == "POWER"
    assert lib["SRAM_8x8"].is_block and not inv.is_block
    assert lib.db_units_per_micron == 1000


def test_def_basic(design):
    assert design.name == "tiny"
    assert design.die_area == (0, 0, 50, 50)
    assert len(design.components) == 6
    u2 = design.components["u2"]
    assert u2.location == (5.0, 1.0) and u2.orient == "FS" and u2.status == "PLACED"
    assert design.components["ram0"].status == "FIXED"
    assert design.components["u5"].location is None
    assert design.pins["in1"].location == (0.0, 1.0)
    assert design.pins["out1"].direction == "OUTPUT"


def test_def_nets(design):
    assert "VDD" not in design.nets  # special nets are skipped
    assert design.nets["in1"].connections == [("PIN", "in1"), ("u1", "A"), ("u2", "A1")]
    assert design.nets["n3"].degree == 3  # routing geometry ignored
    assert design.nets["clk"].use == "CLOCK"
    s = design.summary()
    assert s["nets"] == 7 and s["max_net_degree"] == 3


def test_verilog(data_dir):
    nl = read_verilog(data_dir / "tiny.v")
    assert nl.module == "tiny"
    assert nl.inputs == ["in1", "clk", "bus[1]", "bus[0]"]
    assert set(nl.instances) == {"u1", "u2", "u3", "u4", "ram0"}
    assert nl.instances["u2"].connections == {"A1": "in1", "A2": "n1", "ZN": "n2"}
    assert "DOUT" not in nl.instances["ram0"].connections  # unconnected
    nets = nl.nets()
    assert sorted(nets["n3"]) == [("ram0", "ADDR"), ("u3", "Q"), ("u4", "A")]
    d = nl.to_design()
    assert len(d.components) == 5 and d.components["u1"].location is None


def test_verilog_select_top(data_dir):
    assert read_verilog(data_dir / "tiny.v", top="helper").module == "helper"
    with pytest.raises(ValueError):
        parse_verilog("// nothing here")
