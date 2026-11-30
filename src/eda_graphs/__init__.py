"""eda-graphs: turn LEF/DEF/Verilog into graphs and feature maps for ML-based VLSI design."""

from .def_parser import Component, Design, IOPin, Net, parse_def, read_def
from .geometry import cell_bbox, hpwl, net_bbox, pin_position
from .graph import DEFAULT_FEATURES, build_cell_graph, build_hypergraph, to_arrays, to_pyg
from .lef import LefLibrary, Macro, Pin, parse_lef, read_lef
from .maps import (
    CHANNELS,
    cell_density_map,
    feature_stack,
    pin_density_map,
    pin_rudy_map,
    rudy_map,
)
from .verilog import Netlist, parse_verilog, read_verilog

__version__ = "0.1.0"

__all__ = [
    "CHANNELS",
    "DEFAULT_FEATURES",
    "Component",
    "Design",
    "IOPin",
    "LefLibrary",
    "Macro",
    "Net",
    "Netlist",
    "Pin",
    "build_cell_graph",
    "build_hypergraph",
    "cell_bbox",
    "cell_density_map",
    "feature_stack",
    "hpwl",
    "net_bbox",
    "parse_def",
    "parse_lef",
    "parse_verilog",
    "pin_density_map",
    "pin_position",
    "pin_rudy_map",
    "read_def",
    "read_lef",
    "read_verilog",
    "rudy_map",
    "to_arrays",
    "to_pyg",
]
