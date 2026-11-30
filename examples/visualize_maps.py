"""Plot CNN feature maps for a placed design.

    python examples/visualize_maps.py path/to/design.def path/to/cells.lef [more.lef ...]

With OpenROAD-flow-scripts, a placed DEF is at
results/<platform>/<design>/base/3_place.def (or similar) and the LEFs live
under platforms/<platform>/lef/.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eda_graphs import CHANNELS, feature_stack, hpwl, read_def, read_lef

design = read_def(sys.argv[1])
lib = read_lef(*sys.argv[2:])
print(design.summary(), "HPWL(um)=", round(hpwl(design, lib), 1))

stack = feature_stack(design, lib, (64, 64))
fig, axes = plt.subplots(1, len(CHANNELS), figsize=(4 * len(CHANNELS), 4))
for ax, name, img in zip(axes, CHANNELS, stack, strict=True):
    im = ax.imshow(np.flipud(img), cmap="inferno")
    ax.set_title(name)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig("feature_maps.png", dpi=150)
print("saved feature_maps.png")
