"""Command line interface: ``eda-graphs info|graph|maps``."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .def_parser import read_def
from .geometry import hpwl
from .graph import build_cell_graph, build_hypergraph, to_arrays
from .lef import read_lef
from .maps import CHANNELS, feature_stack
from .verilog import read_verilog


def _load(args):
    lib = read_lef(*args.lef) if args.lef else None
    if args.design.endswith((".v", ".sv")):
        design = read_verilog(args.design, top=getattr(args, "top", None)).to_design()
    else:
        design = read_def(args.design)
    return design, lib


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="eda-graphs", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("design", help="placed .def or mapped .v netlist")
        sp.add_argument("--lef", nargs="*", default=[], help="one or more LEF files")
        sp.add_argument("--top", help="top module (Verilog only)")

    info = sub.add_parser("info", help="print design statistics")
    common(info)

    g = sub.add_parser("graph", help="export a graph to .npz (X, edge_index, edge_weight)")
    common(g)
    g.add_argument("--repr", choices=["clique", "star", "hypergraph"], default="clique")
    g.add_argument("--max-degree", type=int, default=64)
    g.add_argument("-o", "--output", required=True)

    m = sub.add_parser("maps", help="export CNN feature maps to .npz")
    common(m)
    m.add_argument("--grid", type=int, nargs=2, default=[64, 64], metavar=("ROWS", "COLS"))
    m.add_argument("-o", "--output", required=True)

    args = p.parse_args(argv)
    design, lib = _load(args)

    if args.cmd == "info":
        s = design.summary()
        s["hpwl_um"] = round(hpwl(design, lib), 3)
        print(json.dumps(s, indent=2))
        return 0

    if args.cmd == "graph":
        if args.repr == "hypergraph":
            G = build_hypergraph(design, lib, max_degree=args.max_degree)
        else:
            G = build_cell_graph(design, lib, model=args.repr, max_degree=args.max_degree)
        names, X, ei, w = to_arrays(G)
        np.savez_compressed(
            args.output, x=X, edge_index=ei, edge_weight=w, node_names=np.array(names)
        )
        print(f"wrote {args.output}: {X.shape[0]} nodes, {ei.shape[1] // 2} edges")
        return 0

    if args.cmd == "maps":
        if lib is None:
            p.error("maps needs --lef for cell sizes")
        stack = feature_stack(design, lib, tuple(args.grid))
        np.savez_compressed(args.output, maps=stack, channels=np.array(CHANNELS))
        print(f"wrote {args.output}: maps {stack.shape} channels={list(CHANNELS)}")
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
