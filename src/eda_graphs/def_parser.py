"""Minimal DEF (Design Exchange Format) reader.

Parses DESIGN, UNITS, DIEAREA, COMPONENTS, PINS and NETS. That is enough to
rebuild a placed netlist for congestion/timing prediction. Coordinates are
converted from DEF database units to microns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path


@dataclass
class Component:
    name: str
    macro: str
    #: Lower-left corner in microns, or ``None`` if UNPLACED.
    location: tuple[float, float] | None = None
    orient: str = "N"
    status: str = "UNPLACED"  # PLACED | FIXED | COVER | UNPLACED


@dataclass
class IOPin:
    name: str
    net: str | None = None
    direction: str = "INOUT"
    location: tuple[float, float] | None = None


@dataclass
class Net:
    name: str
    #: (component name, pin name); component is "PIN" for top-level IO pins.
    connections: list[tuple[str, str]] = field(default_factory=list)
    use: str = "SIGNAL"

    @property
    def degree(self) -> int:
        return len(self.connections)


@dataclass
class Design:
    name: str = ""
    dbu_per_micron: int = 1000
    die_area: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # x1 y1 x2 y2, microns
    components: dict[str, Component] = field(default_factory=dict)
    pins: dict[str, IOPin] = field(default_factory=dict)
    nets: dict[str, Net] = field(default_factory=dict)

    @property
    def die_width(self) -> float:
        return self.die_area[2] - self.die_area[0]

    @property
    def die_height(self) -> float:
        return self.die_area[3] - self.die_area[1]

    def summary(self) -> dict[str, float | int | str]:
        degs = [n.degree for n in self.nets.values()]
        return {
            "design": self.name,
            "components": len(self.components),
            "io_pins": len(self.pins),
            "nets": len(self.nets),
            "avg_net_degree": round(sum(degs) / len(degs), 3) if degs else 0.0,
            "max_net_degree": max(degs, default=0),
            "die_um": f"{self.die_width:g} x {self.die_height:g}",
        }


def _tokens(text: str) -> list[str]:
    text = re.sub(r"#[^\n]*", "", text)
    text = text.replace("(", " ( ").replace(")", " ) ").replace(";", " ; ")
    return text.split()


def _until(toks: list[str], i: int, stop: str = ";") -> int:
    while toks[i] != stop:
        i += 1
    return i


def parse_def(text: str) -> Design:
    """Parse DEF source text."""
    toks = _tokens(text)
    d = Design()
    i, n = 0, len(toks)

    def um(v: str) -> float:
        return float(v) / d.dbu_per_micron

    while i < n:
        t = toks[i]
        if t == "DESIGN" and i + 1 < n:
            d.name = toks[i + 1]
            i += 2
        elif t == "UNITS" and toks[i + 1] == "DISTANCE":
            d.dbu_per_micron = int(float(toks[i + 3]))
            i += 4
        elif t == "DIEAREA":
            j = _until(toks, i)
            nums = [um(x) for x in toks[i + 1 : j] if x not in "()"]
            xs, ys = nums[0::2], nums[1::2]
            d.die_area = (min(xs), min(ys), max(xs), max(ys))
            i = j + 1
        elif t == "COMPONENTS" and toks[i + 2] == ";":
            i = _parse_components(toks, i + 3, d, um)
        elif t == "PINS" and toks[i + 2] == ";":
            i = _parse_pins(toks, i + 3, d, um)
        elif t in ("NETS", "SPECIALNETS") and toks[i + 2] == ";":
            i = _parse_nets(toks, i + 3, d, special=(t == "SPECIALNETS"))
        else:
            i += 1
    return d


def _parse_components(toks, i, d: Design, um) -> int:
    while toks[i] != "END":
        if toks[i] == "-":
            comp = Component(toks[i + 1], toks[i + 2])
            j = i + 3
            while toks[j] != ";":
                if toks[j] == "+" and toks[j + 1] in ("PLACED", "FIXED", "COVER"):
                    comp.status = toks[j + 1]
                    comp.location = (um(toks[j + 3]), um(toks[j + 4]))
                    comp.orient = toks[j + 6]
                    j += 7
                    continue
                j += 1
            d.components[comp.name] = comp
            i = j + 1
        else:
            i += 1
    return i + 2  # END COMPONENTS


def _parse_pins(toks, i, d: Design, um) -> int:
    while toks[i] != "END":
        if toks[i] == "-":
            pin = IOPin(toks[i + 1])
            j = i + 2
            while toks[j] != ";":
                if toks[j] == "+" and toks[j + 1] == "NET":
                    pin.net = toks[j + 2]
                elif toks[j] == "+" and toks[j + 1] == "DIRECTION":
                    pin.direction = toks[j + 2]
                elif toks[j] == "+" and toks[j + 1] in ("PLACED", "FIXED", "COVER"):
                    pin.location = (um(toks[j + 3]), um(toks[j + 4]))
                j += 1
            d.pins[pin.name] = pin
            i = j + 1
        else:
            i += 1
    return i + 2


def _parse_nets(toks, i, d: Design, special: bool) -> int:
    while toks[i] != "END":
        if toks[i] == "-":
            net = Net(toks[i + 1])
            j = i + 2
            while toks[j] != ";":
                if toks[j] == "(" and toks[j + 3] == ")":
                    net.connections.append((toks[j + 1], toks[j + 2]))
                    j += 4
                    continue
                if toks[j] == "+" and toks[j + 1] == "USE":
                    net.use = toks[j + 2]
                    j += 3
                    continue
                if toks[j] == "+" and toks[j + 1] in ("ROUTED", "FIXED", "COVER", "NOSHIELD"):
                    # Skip routing geometry up to the end of the net statement.
                    j = _until(toks, j)
                    continue
                j += 1
            if not special:
                d.nets[net.name] = net
            i = j + 1
        else:
            i += 1
    return i + 2


def read_def(path: str | PathLike[str]) -> Design:
    return parse_def(Path(path).read_text())
