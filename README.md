# eda-graphs

**Turn LEF / DEF / gate-level Verilog into graphs and feature maps for machine-learning-based VLSI design.**

[![CI](https://github.com/sanjana314/eda-graphs/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjana314/eda-graphs/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Almost every ML-for-EDA project (congestion prediction, timing estimation, macro placement, DRC hotspot detection) starts by writing the same glue code: parse the LEF and DEF, rebuild the netlist, compute pin positions with the right orientation, build a graph, rasterise RUDY. `eda-graphs` packages that glue as a small, tested, pure-Python library.

```
 cells.lef ┐                     ┌─ build_cell_graph()  → networkx → to_pyg() → GNN
 design.def├─ read_lef/read_def ─┤─ build_hypergraph()  → bipartite cell–net graph
 netlist.v ┘   read_verilog      └─ feature_stack()     → (C, H, W) maps → CNN
```

## Features

| | |
|---|---|
| **Parsers** | LEF (macros, pins, offsets, classes), DEF (die area, components, IO pins, nets; routing skipped), structural Verilog (buses, multiple modules) |
| **Geometry** | Absolute pin positions for all 8 DEF orientations, cell bounding boxes, net bounding boxes, HPWL |
| **Graphs** | Clique and star (driver→sink) cell graphs, bipartite hypergraph, high-fanout and power-net filtering, node features |
| **Export** | NumPy arrays (`x`, `edge_index`, `edge_weight`) or a PyTorch Geometric `Data` object |
| **Feature maps** | RUDY, pin-RUDY, pin density, cell density, macro mask, the standard CNN inputs from RouteNet and CircuitNet |
| **CLI** | `eda-graphs info / graph / maps` |

Core dependencies are only `numpy` and `networkx`. PyTorch is optional.

## Install

```bash
pip install eda-graphs            # once published to PyPI
pip install "eda-graphs[pyg]"     # with PyTorch Geometric export
# from source
pip install -e ".[dev]"
```

## Quick start

```python
from eda_graphs import read_lef, read_def, build_cell_graph, to_arrays, feature_stack, hpwl

lib = read_lef("tech.lef", "cells.lef")  # merge as many LEFs as you need
design = read_def("3_place.def")

print(design.summary(), hpwl(design, lib))

G = build_cell_graph(design, lib, model="clique", max_degree=64)
names, X, edge_index, edge_weight = to_arrays(G)  # ready for any GNN framework

maps = feature_stack(
    design, lib, shape=(64, 64)
)  # (5, 64, 64): rudy, pin_rudy, pin_density, cell_density, macro_mask
```

Pre-placement netlist:

```python
from eda_graphs import read_verilog, build_hypergraph

d = read_verilog("synth.v").to_design()
H = build_hypergraph(d, lib)
```

### CLI

```bash
eda-graphs info  design.def --lef tech.lef cells.lef
eda-graphs graph design.def --lef cells.lef --repr star -o graph.npz
eda-graphs maps  design.def --lef cells.lef --grid 64 64 -o maps.npz
```

## Using with OpenROAD-flow-scripts

1. Run a design through [OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts) (for example `gcd` on `nangate45`).
2. Point `read_def` at the placed DEF in `results/<platform>/<design>/base/` and `read_lef` at `platforms/<platform>/lef/*.lef`.
3. Run `examples/visualize_maps.py` to plot the maps, or `examples/train_congestion_gnn.py` for a GNN template.

## Conventions

- All coordinates are in **microns**.
- Map row 0 is the **bottom** of the die (DEF convention). Use `np.flipud` for image display.
- Unplaced cells become graph nodes with `placed=0` and are left out of maps.
- Nets with `USE POWER` or `USE GROUND`, and nets with fewer than 2 pins, are skipped.

## Limitations (v0.1)

- DEF `REGIONS`, `GROUPS`, `BLOCKAGES` and routing geometry are not parsed yet.
- Verilog `assign` statements and positional port connections are ignored.
- Pin offset uses the first `PORT RECT` (no polygons).

See [ROADMAP.md](ROADMAP.md).

## Contributing

Contributions are very welcome, especially parsers for more DEF sections, benchmark loaders and label extraction. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If this helps your research, please cite the repository (see `CITATION.cff`).

## License

MIT
