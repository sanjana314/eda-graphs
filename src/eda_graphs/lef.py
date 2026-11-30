"""Minimal LEF (Library Exchange Format) reader.

Reads what ML-for-placement/routing work actually needs from a cell library:
macro sizes, classes, and pin directions/offsets. Routing-layer and via rules
are skipped. Units are microns, as in the LEF file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path


@dataclass
class Pin:
    name: str
    direction: str = "INOUT"
    use: str = "SIGNAL"
    #: Pin centre relative to the macro origin (microns), from the first PORT RECT.
    offset: tuple[float, float] | None = None


@dataclass
class Macro:
    name: str
    width: float = 0.0
    height: float = 0.0
    cls: str = "CORE"
    pins: dict[str, Pin] = field(default_factory=dict)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def is_block(self) -> bool:
        """True for hard macros (RAMs, IP blocks), not standard cells."""
        return self.cls.upper().startswith(("BLOCK", "RING", "PAD"))


@dataclass
class LefLibrary:
    macros: dict[str, Macro] = field(default_factory=dict)
    db_units_per_micron: int | None = None

    def __getitem__(self, name: str) -> Macro:
        return self.macros[name]

    def __contains__(self, name: str) -> bool:
        return name in self.macros

    def merge(self, other: LefLibrary) -> LefLibrary:
        """Combine libraries, e.g. tech LEF + std-cell LEF + macro LEFs."""
        self.macros.update(other.macros)
        self.db_units_per_micron = self.db_units_per_micron or other.db_units_per_micron
        return self


def _tokens(text: str) -> list[str]:
    text = re.sub(r"#[^\n]*", "", text)
    return text.replace(";", " ; ").split()


def parse_lef(text: str) -> LefLibrary:
    """Parse LEF source text."""
    toks = _tokens(text)
    lib = LefLibrary()
    i, n = 0, len(toks)
    macro: Macro | None = None
    pin: Pin | None = None
    in_port = False
    while i < n:
        t = toks[i]
        if t == "DATABASE" and i + 2 < n and toks[i + 1] == "MICRONS":
            lib.db_units_per_micron = int(float(toks[i + 2]))
            i += 3
            continue
        if t == "MACRO" and macro is None:
            macro = Macro(toks[i + 1])
            i += 2
            continue
        if macro is not None:
            if t == "END" and i + 1 < n and toks[i + 1] == macro.name and pin is None:
                lib.macros[macro.name] = macro
                macro = None
                i += 2
                continue
            if pin is None:
                if t == "CLASS":
                    j = i + 1
                    parts = []
                    while toks[j] != ";":
                        parts.append(toks[j])
                        j += 1
                    macro.cls = " ".join(parts)
                    i = j + 1
                    continue
                if t == "SIZE":
                    macro.width = float(toks[i + 1])
                    macro.height = float(toks[i + 3])
                    i += 5
                    continue
                if t == "PIN":
                    pin = Pin(toks[i + 1])
                    i += 2
                    continue
                if t == "OBS":  # skip obstruction block
                    while i < n and toks[i] != "END":
                        i += 1
                    i += 1
                    continue
            else:
                if t == "END" and i + 1 < n and toks[i + 1] == pin.name:
                    macro.pins[pin.name] = pin
                    pin = None
                    i += 2
                    continue
                if t == "DIRECTION":
                    pin.direction = toks[i + 1].upper()
                    i += 2
                    continue
                if t == "USE":
                    pin.use = toks[i + 1].upper()
                    i += 2
                    continue
                if t == "PORT":
                    in_port = True
                elif t == "END" and in_port:
                    in_port = False
                elif t == "RECT" and in_port and pin.offset is None:
                    x1, y1, x2, y2 = (float(v) for v in toks[i + 1 : i + 5])
                    pin.offset = ((x1 + x2) / 2, (y1 + y2) / 2)
                    i += 5
                    continue
        i += 1
    return lib


def read_lef(*paths: str | PathLike[str]) -> LefLibrary:
    """Read and merge one or more LEF files."""
    lib = LefLibrary()
    for p in paths:
        lib.merge(parse_lef(Path(p).read_text()))
    return lib
