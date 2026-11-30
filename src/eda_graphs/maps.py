"""Grid feature maps for CNN-based congestion / DRC hotspot prediction.

Produces the image-like inputs used in work such as RouteNet and CircuitNet:

* **RUDY** (Rectangular Uniform wire DensitY): each net spreads (w+h)/(w*h)
  of wire uniformly over its bounding box. A cheap estimate of routing demand.
* **Pin RUDY**: RUDY counted only in the tiles that contain the net's pins.
* **Pin density**: pins per tile.
* **Cell density**: placement utilisation per tile.
* **Macro mask**: area covered by hard macros.

All maps have shape ``(rows, cols)``. Row 0 is the *bottom* of the die, which
matches DEF coordinates; flip with ``np.flipud`` for image display.
"""

from __future__ import annotations

import numpy as np

from .def_parser import Design
from .geometry import cell_bbox, pin_position
from .graph import SKIP_NET_USES
from .lef import LefLibrary

CHANNELS: tuple[str, ...] = ("rudy", "pin_rudy", "pin_density", "cell_density", "macro_mask")


class Grid:
    """Uniform tiling of the die area."""

    def __init__(self, design: Design, shape: tuple[int, int]) -> None:
        self.rows, self.cols = shape
        x1, y1, x2, y2 = design.die_area
        if x2 <= x1 or y2 <= y1:
            raise ValueError("design has no DIEAREA; cannot build grid maps")
        self.x0, self.y0 = x1, y1
        self.tw = (x2 - x1) / self.cols
        self.th = (y2 - y1) / self.rows
        self.x_edges = x1 + self.tw * np.arange(self.cols + 1)
        self.y_edges = y1 + self.th * np.arange(self.rows + 1)

    @property
    def tile_area(self) -> float:
        return self.tw * self.th

    def overlap(self, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
        """(rows, cols) overlap area of a rectangle with each tile."""
        ox = np.clip(np.minimum(x2, self.x_edges[1:]) - np.maximum(x1, self.x_edges[:-1]), 0, None)
        oy = np.clip(np.minimum(y2, self.y_edges[1:]) - np.maximum(y1, self.y_edges[:-1]), 0, None)
        return np.outer(oy, ox)

    def tile_of(self, x: float, y: float) -> tuple[int, int]:
        c = int(np.clip((x - self.x0) // self.tw, 0, self.cols - 1))
        r = int(np.clip((y - self.y0) // self.th, 0, self.rows - 1))
        return r, c


def _net_pins(design: Design, lib: LefLibrary | None):
    for net in design.nets.values():
        if net.use in SKIP_NET_USES:
            continue
        pts = [pin_position(design, lib, c, p) for c, p in net.connections]
        pts = [p for p in pts if p is not None]
        if len(pts) >= 2:
            yield np.asarray(pts, dtype=float)


def rudy_map(
    design: Design, lib: LefLibrary | None = None, shape: tuple[int, int] = (64, 64)
) -> np.ndarray:
    """RUDY routing-demand map (wire length per unit area)."""
    g = Grid(design, shape)
    out = np.zeros(shape)
    for pts in _net_pins(design, lib):
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        # Degenerate (flat) boxes would give infinite density: pad to one tile.
        if x2 - x1 < g.tw:
            cx = (x1 + x2) / 2
            x1, x2 = cx - g.tw / 2, cx + g.tw / 2
        if y2 - y1 < g.th:
            cy = (y1 + y2) / 2
            y1, y2 = cy - g.th / 2, cy + g.th / 2
        w, h = x2 - x1, y2 - y1
        out += g.overlap(x1, y1, x2, y2) * ((w + h) / (w * h))
    return out / g.tile_area


def pin_rudy_map(
    design: Design, lib: LefLibrary | None = None, shape: tuple[int, int] = (64, 64)
) -> np.ndarray:
    """Each pin's tile receives its net's RUDY density (pin-accessibility proxy)."""
    g = Grid(design, shape)
    out = np.zeros(shape)
    for pts in _net_pins(design, lib):
        w = max(np.ptp(pts[:, 0]), g.tw)
        h = max(np.ptp(pts[:, 1]), g.th)
        dens = (w + h) / (w * h)
        for x, y in pts:
            out[g.tile_of(x, y)] += dens
    return out


def pin_density_map(
    design: Design, lib: LefLibrary | None = None, shape: tuple[int, int] = (64, 64)
) -> np.ndarray:
    """Number of connected pins per tile."""
    g = Grid(design, shape)
    out = np.zeros(shape)
    for net in design.nets.values():
        if net.use in SKIP_NET_USES:
            continue
        for c, p in net.connections:
            pos = pin_position(design, lib, c, p)
            if pos is not None:
                out[g.tile_of(*pos)] += 1
    return out


def cell_density_map(
    design: Design,
    lib: LefLibrary,
    shape: tuple[int, int] = (64, 64),
    *,
    macros: bool | None = False,
) -> np.ndarray:
    """Fraction of each tile covered by cells.

    ``macros=False`` counts standard cells only, ``True`` hard macros only,
    ``None`` everything.
    """
    g = Grid(design, shape)
    out = np.zeros(shape)
    for name, comp in design.components.items():
        m = lib.macros.get(comp.macro)
        if m is None:
            continue
        if macros is not None and m.is_block != macros:
            continue
        bb = cell_bbox(design, lib, name)
        if bb:
            out += g.overlap(*bb)
    return out / g.tile_area


def feature_stack(
    design: Design,
    lib: LefLibrary,
    shape: tuple[int, int] = (64, 64),
    channels: tuple[str, ...] = CHANNELS,
) -> np.ndarray:
    """Stack maps into a ``(C, rows, cols)`` float32 tensor ready for a CNN."""
    fns = {
        "rudy": lambda: rudy_map(design, lib, shape),
        "pin_rudy": lambda: pin_rudy_map(design, lib, shape),
        "pin_density": lambda: pin_density_map(design, lib, shape),
        "cell_density": lambda: cell_density_map(design, lib, shape, macros=False),
        "macro_mask": lambda: np.clip(cell_density_map(design, lib, shape, macros=True), 0, 1),
    }
    unknown = set(channels) - set(fns)
    if unknown:
        raise ValueError(f"unknown channels: {sorted(unknown)}")
    return np.stack([fns[c]() for c in channels]).astype(np.float32)
