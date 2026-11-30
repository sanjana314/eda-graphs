"""Placement geometry helpers: oriented cell boxes and absolute pin positions."""

from __future__ import annotations

from .def_parser import Design
from .lef import LefLibrary

# DEF orientation -> function (px, py, w, h) -> (x, y) inside the placed bbox.
_ORIENT = {
    "N": lambda px, py, w, h: (px, py),  # R0
    "S": lambda px, py, w, h: (w - px, h - py),  # R180
    "W": lambda px, py, w, h: (h - py, px),  # R90
    "E": lambda px, py, w, h: (py, w - px),  # R270
    "FN": lambda px, py, w, h: (w - px, py),  # MY
    "FS": lambda px, py, w, h: (px, h - py),  # MX
    "FW": lambda px, py, w, h: (py, px),  # MX + R90
    "FE": lambda px, py, w, h: (h - py, w - px),  # MY + R90
}


def cell_size(design: Design, lib: LefLibrary | None, comp: str) -> tuple[float, float]:
    """(width, height) of the *placed* cell, accounting for 90° rotations."""
    c = design.components[comp]
    if lib is None or c.macro not in lib:
        return (0.0, 0.0)
    m = lib[c.macro]
    if c.orient in ("E", "W", "FE", "FW"):
        return (m.height, m.width)
    return (m.width, m.height)


def cell_bbox(
    design: Design, lib: LefLibrary | None, comp: str
) -> tuple[float, float, float, float] | None:
    c = design.components[comp]
    if c.location is None:
        return None
    w, h = cell_size(design, lib, comp)
    x, y = c.location
    return (x, y, x + w, y + h)


def pin_position(
    design: Design, lib: LefLibrary | None, comp: str, pin: str
) -> tuple[float, float] | None:
    """Absolute (x, y) of a pin in microns, or ``None`` if unplaced.

    ``comp == "PIN"`` refers to a top-level IO pin. If the LEF pin geometry is
    unknown the cell centre is used, which is the common approximation.
    """
    if comp == "PIN":
        io = design.pins.get(pin)
        return io.location if io else None
    c = design.components.get(comp)
    if c is None or c.location is None:
        return None
    x, y = c.location
    if lib is None or c.macro not in lib:
        return (x, y)
    m = lib[c.macro]
    p = m.pins.get(pin)
    if p is None or p.offset is None:
        w, h = cell_size(design, lib, comp)
        return (x + w / 2, y + h / 2)
    dx, dy = _ORIENT.get(c.orient, _ORIENT["N"])(p.offset[0], p.offset[1], m.width, m.height)
    return (x + dx, y + dy)


def net_bbox(
    design: Design, lib: LefLibrary | None, net: str
) -> tuple[float, float, float, float] | None:
    pts = [pin_position(design, lib, c, p) for c, p in design.nets[net].connections]
    pts = [p for p in pts if p is not None]
    if len(pts) < 2:
        return None
    xs, ys = zip(*pts, strict=True)
    return (min(xs), min(ys), max(xs), max(ys))


def hpwl(design: Design, lib: LefLibrary | None = None) -> float:
    """Total half-perimeter wirelength (microns), the standard placement quality metric."""
    total = 0.0
    for name in design.nets:
        bb = net_bbox(design, lib, name)
        if bb:
            total += (bb[2] - bb[0]) + (bb[3] - bb[1])
    return total
