"""Template: train a GNN to predict per-cell congestion.

Requires: pip install "eda-graphs[pyg]"

Labels (y) usually come from a global router's congestion report, e.g.
OpenROAD `global_route -congestion_report_file`, mapped to the tiles each
cell occupies. This script shows the data plumbing; plug in your labels.
"""

import sys

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from eda_graphs import build_cell_graph, read_def, read_lef, rudy_map, to_pyg
from eda_graphs.maps import Grid

design = read_def(sys.argv[1])
lib = read_lef(*sys.argv[2:])
G = build_cell_graph(design, lib, model="clique", max_degree=64)
data = to_pyg(G)

# Placeholder label: RUDY at each cell's tile. Replace with real router congestion.
shape = (64, 64)
rudy = rudy_map(design, lib, shape)
grid = Grid(design, shape)
xi, yi = data.feature_names.index("x"), data.feature_names.index("y")
data.y = torch.tensor([rudy[grid.tile_of(float(x[xi]), float(x[yi]))] for x in data.x])

# Normalise features
data.x = (data.x - data.x.mean(0)) / (data.x.std(0) + 1e-6)


class Net(torch.nn.Module):
    def __init__(self, f_in: int, hidden: int = 64):
        super().__init__()
        self.c1, self.c2 = GCNConv(f_in, hidden), GCNConv(hidden, hidden)
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x, ei, w):
        x = F.relu(self.c1(x, ei, w))
        x = F.relu(self.c2(x, ei, w))
        return self.head(x).squeeze(-1)


model = Net(data.num_features)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for epoch in range(200):
    opt.zero_grad()
    loss = F.mse_loss(model(data.x, data.edge_index, data.edge_weight), data.y)
    loss.backward()
    opt.step()
    if epoch % 20 == 0:
        print(f"epoch {epoch:3d}  mse {loss.item():.4f}")
