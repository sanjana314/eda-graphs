"""Structural (gate-level) Verilog netlist reader.

Handles the subset that synthesis tools (Yosys, Genus, DC) write for mapped
netlists: port and wire declarations (including buses) and cell instances
with named port connections. Behavioural Verilog is out of scope.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path

from .def_parser import Component, Design, IOPin, Net

_DECL_RE = re.compile(r"^\s*(input|output|inout|wire)\s+(?:\[(\d+):(\d+)\]\s*)?(.+)$", re.S)
_INST_RE = re.compile(r"^\s*([\\\w$]+)\s+(?:#\s*\(.*?\)\s*)?([\\\w$\[\]\.]+)\s*\((.*)\)\s*$", re.S)
_CONN_RE = re.compile(r"\.([\w$]+)\s*\(\s*([^()]*?)\s*\)")


@dataclass
class Instance:
    name: str
    cell: str
    connections: dict[str, str] = field(default_factory=dict)  # pin -> net


@dataclass
class Netlist:
    module: str = ""
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    wires: list[str] = field(default_factory=list)
    instances: dict[str, Instance] = field(default_factory=dict)

    def nets(self) -> dict[str, list[tuple[str, str]]]:
        """net name -> [(instance, pin), ...]; top-level ports appear as ("PIN", port)."""
        out: dict[str, list[tuple[str, str]]] = {}
        for p in self.inputs + self.outputs:
            out.setdefault(p, []).append(("PIN", p))
        for inst in self.instances.values():
            for pin, net in inst.connections.items():
                out.setdefault(net, []).append((inst.name, pin))
        return out

    def to_design(self) -> Design:
        """Unplaced :class:`Design`, so the graph builders work on pre-placement netlists too."""
        d = Design(name=self.module)
        for inst in self.instances.values():
            d.components[inst.name] = Component(inst.name, inst.cell)
        for p in self.inputs:
            d.pins[p] = IOPin(p, net=p, direction="INPUT")
        for p in self.outputs:
            d.pins[p] = IOPin(p, net=p, direction="OUTPUT")
        for name, conns in self.nets().items():
            d.nets[name] = Net(name, conns)
        return d


def _expand(names: str, msb: str | None, lsb: str | None) -> list[str]:
    base = [x.strip() for x in names.split(",") if x.strip()]
    if msb is None:
        return base
    hi, lo = int(msb), int(lsb)
    step = -1 if hi >= lo else 1
    return [f"{b}[{k}]" for b in base for k in range(hi, lo + step, step)]


def parse_verilog(text: str, top: str | None = None) -> Netlist:
    """Parse a mapped netlist. If several modules exist, ``top`` picks one (default: last)."""
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    modules = re.findall(r"\bmodule\s+([\w$]+)\s*(?:\(.*?\))?\s*;(.*?)\bendmodule\b", text, re.S)
    if not modules:
        raise ValueError("no module found")
    if top is None:
        name, body = modules[-1]
    else:
        matches = [m for m in modules if m[0] == top]
        if not matches:
            raise ValueError(f"module {top!r} not found")
        name, body = matches[0]

    nl = Netlist(module=name)
    for stmt in body.split(";"):
        stmt = stmt.strip()
        if not stmt:
            continue
        m = _DECL_RE.match(stmt)
        if m:
            kind, msb, lsb, names = m.groups()
            names = re.sub(r"\b(reg|wire|logic)\b", "", names)
            target = {
                "input": nl.inputs,
                "output": nl.outputs,
                "inout": nl.inputs,
                "wire": nl.wires,
            }[kind]
            target.extend(_expand(names, msb, lsb))
            continue
        if stmt.startswith("assign"):
            continue
        m = _INST_RE.match(stmt)
        if m:
            cell, inst_name, conns = m.groups()
            inst = Instance(inst_name.lstrip("\\"), cell)
            for pin, net in _CONN_RE.findall(conns):
                if net:
                    inst.connections[pin] = net.replace(" ", "").lstrip("\\")
            nl.instances[inst.name] = inst
    return nl


def read_verilog(path: str | PathLike[str], top: str | None = None) -> Netlist:
    return parse_verilog(Path(path).read_text(), top=top)
