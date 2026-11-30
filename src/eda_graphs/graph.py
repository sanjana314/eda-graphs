"""Netlist → graph conversion for GNN-based EDA models.

Two standard representations:

* **Hypergraph / bipartite graph**: cell nodes and net nodes, an edge for
  every pin connection. Lossless, and preferred by recent work.
* **Cell graph**: nets expanded with the *clique* model (all pairs, weight
  1/(k-1)) or the *star* model (driver → each sink). Simple and fits any
  off-the-shelf GNN.

Both return :mod:`networkx` graphs with numeric node features attached, and
:func:`to_arrays` / :func:`to_pyg` export them for training.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import networkx as nx
import numpy as np

from .def_parser import Design
from .geometry import cell_size
from .lef import LefLibrary

DEFAULT_FEATURES: tuple[str, ...] = (
    "width", "height", "area", "x", "y", "n_pins", "is_macro", "is_io", "placed",
)  # fmt: skip
SKIP_NET_USES = ("POWER", "GROUND", "CLOCK_TREE_PLACEHOLDER")


def _node_features(design: Design, lib: LefLibrary | None, comp: str) -> dict[str, float]:
    c = design.components[comp]
    w, h = cell_size(design, lib, comp)
    m = lib.macros.get(c.macro) if lib else None
    x, y = c.location if c.location else (0.0, 0.0)
    return {
        "kind": "cell",
        "macro": c.macro,
        "width": w,
        "height": h,
        "area": w * h,
        "x": x + w / 2,
        "y": y + h / 2,
        "n_pins": float(len(m.pins)) if m else 0.0,
        "is_macro": float(bool(m and m.is_block)),
        "is_io": 0.0,
        "placed": float(c.location is not None),
    }


def _io_features(design: Design, pin: str) -> dict[str, Any]:
    io = design.pins[pin]
    x, y = io.location if io.location else (0.0, 0.0)
    return {
        "kind": "io",
        "macro": "",
        "width": 0.0,
        "height": 0.0,
        "area": 0.0,
        "x": x,
        "y": y,
        "n_pins": 1.0,
        "is_macro": 0.0,
        "is_io": 1.0,
        "placed": float(io.location is not None),
    }


def _io_node(pin: str) -> str:
    return f"PIN:{pin}"


def _usable_nets(design: Design, max_degree: int | None, skip_uses: Iterable[str]):
    skip = set(skip_uses)
    for net in design.nets.values():
        if net.use in skip or net.degree < 2:
            continue
        if max_degree is not None and net.degree > max_degree:
            continue  # very high-fanout nets (reset, scan enable) usually excluded
        yield net


def _add_nodes(G: nx.Graph, design: Design, lib: LefLibrary | None, include_io: bool) -> None:
    for comp in design.components:
        G.add_node(comp, **_node_features(design, lib, comp))
    if include_io:
        for pin in design.pins:
            G.add_node(_io_node(pin), **_io_features(design, pin))


def _endpoint(conn: tuple[str, str], include_io: bool) -> str | None:
    comp, pin = conn
    if comp == "PIN":
        return _io_node(pin) if include_io else None
    return comp


def build_hypergraph(
    design: Design,
    lib: LefLibrary | None = None,
    *,
    include_io: bool = True,
    max_degree: int | None = None,
    skip_uses: Iterable[str] = SKIP_NET_USES,
) -> nx.Graph:
    """Bipartite cell–net graph. Net nodes are named ``NET:<name>``."""
    G = nx.Graph(design=design.name, representation="hypergraph")
    _add_nodes(G, design, lib, include_io)
    for net in _usable_nets(design, max_degree, skip_uses):
        nid = f"NET:{net.name}"
        G.add_node(nid, kind="net", degree=float(net.degree), **{f: 0.0 for f in DEFAULT_FEATURES})
        G.nodes[nid]["n_pins"] = float(net.degree)
        for conn in net.connections:
            ep = _endpoint(conn, include_io)
            if ep is not None and ep in G:
                G.add_edge(ep, nid, pin=conn[1])
    return G


def _driver_index(net, design: Design, lib: LefLibrary | None) -> int:
    for k, (comp, pin) in enumerate(net.connections):
        if comp == "PIN":
            io = design.pins.get(pin)
            if io and io.direction.upper().startswith("INPUT"):
                return k
            continue
        c = design.components.get(comp)
        if lib and c and c.macro in lib:
            p = lib[c.macro].pins.get(pin)
            if p and p.direction.upper().startswith("OUTPUT"):
                return k
    return 0


def build_cell_graph(
    design: Design,
    lib: LefLibrary | None = None,
    *,
    model: str = "clique",
    include_io: bool = True,
    max_degree: int | None = 64,
    skip_uses: Iterable[str] = SKIP_NET_USES,
) -> nx.Graph:
    """Cell-to-cell graph using the clique or star net model.

    Edge attribute ``weight`` accumulates over parallel nets.
    """
    if model not in ("clique", "star"):
        raise ValueError("model must be 'clique' or 'star'")
    G = nx.Graph(design=design.name, representation=f"cell-{model}")
    _add_nodes(G, design, lib, include_io)

    def add(u: str, v: str, w: float) -> None:
        if u == v:
            return
        if G.has_edge(u, v):
            G[u][v]["weight"] += w
        else:
            G.add_edge(u, v, weight=w)

    for net in _usable_nets(design, max_degree, skip_uses):
        eps = [_endpoint(c, include_io) for c in net.connections]
        if model == "clique":
            nodes = [e for e in dict.fromkeys(eps) if e is not None and e in G]
            k = len(nodes)
            if k < 2:
                continue
            w = 1.0 / (k - 1)
            for a in range(k):
                for b in range(a + 1, k):
                    add(nodes[a], nodes[b], w)
        else:
            d = eps[_driver_index(net, design, lib)]
            if d is None or d not in G:
                continue
            for e in eps:
                if e is not None and e in G:
                    add(d, e, 1.0)
    return G


def to_arrays(
    G: nx.Graph, features: Sequence[str] = DEFAULT_FEATURES
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Export to NumPy: ``(node_names, X[N,F], edge_index[2,2E], edge_weight[2E])``.

    Edges are emitted in both directions, as PyG expects for undirected graphs.
    """
    names = list(G.nodes)
    idx = {n: i for i, n in enumerate(names)}
    X = np.array(
        [[float(G.nodes[n].get(f, 0.0)) for f in features] for n in names], dtype=np.float32
    ).reshape(len(names), len(features))
    src, dst, w = [], [], []
    for u, v, data in G.edges(data=True):
        wt = float(data.get("weight", 1.0))
        src += [idx[u], idx[v]]
        dst += [idx[v], idx[u]]
        w += [wt, wt]
    edge_index = np.array([src, dst], dtype=np.int64).reshape(2, -1)
    return names, X, edge_index, np.array(w, dtype=np.float32)


def to_pyg(G: nx.Graph, features: Sequence[str] = DEFAULT_FEATURES):
    """Export to a ``torch_geometric.data.Data`` object (requires ``eda-graphs[pyg]``)."""
    try:
        import torch
        from torch_geometric.data import Data
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("to_pyg needs PyTorch Geometric: pip install 'eda-graphs[pyg]'") from e
    names, X, ei, w = to_arrays(G, features)
    data = Data(
        x=torch.from_numpy(X),
        edge_index=torch.from_numpy(ei),
        edge_weight=torch.from_numpy(w),
    )
    data.node_names = names
    data.feature_names = list(features)
    return data
