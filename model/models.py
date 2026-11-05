import torch
import torch.nn as nn
from layers import SimpleGNNLayer

class RouterGNN(nn.Module):
    '''
    GNN that operates over a T-Graph representing a placed, but not routed circuit
    i.e. every node has a 2D co-ord associated with it
    goal is to predict edge weights
    '''
    def __init__(self, input_dim, hidden_dim, num_layers=2, edge_preds=5):
        super().__init__()
        self.layers = nn.ModuleList()
        # Stack of MPNNs
        self.layers.append(SimpleGNNLayer(input_dim, 0, hidden_dim))
        for _ in range(num_layers - 1):
            self.layers.append(SimpleGNNLayer(hidden_dim, 0, hidden_dim))

        # Edge prediction
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def edge_predictor(self, x, edge):
        x_i = x[edge[0]]
        x_j = x[edge[1]]

        # wirelength prediction
        return self.rho(torch.cat([x_i, x_j], dim=-1))

    def forward(self, x, edge_index, edge):
        # Pass through GNN layers
        for layer in self.layers:
            x = layer(x, edge_index)
            x = torch.relu(x)
        wl = self.edge_predictor(x, edge)
        return wl
