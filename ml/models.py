import torch
import torch.nn as nn
from layers import SimpleGNNLayer

class RouterGNN(nn.Module):
    '''
    GNN that operates over a T-Graph representing a placed, and partially routed circuit
    i.e. every node has a 2D co-ord associated with it
    goal is to predict edge weights
    '''
    def __init__(self, input_dim, edge_dim, hidden_dim, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        # Stack of MPNNs
        self.layers.append(SimpleGNNLayer(input_dim, edge_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.layers.append(SimpleGNNLayer(hidden_dim, edge_dim, hidden_dim))

        # Edge prediction
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def edge_predictor(self, pos, x, edge):
        x_i = x[edge[0]]
        x_j = x[edge[1]]

        return self.rho(torch.cat([x_i, x_j], dim=-1))

        src = pos[edge[0]]
        trg = pos[edge[1]]
        d = torch.abs(src - trg)

        pred = self.rho(torch.cat([x_i,x_j],dim=-1))
        return d[:,0]*pred[:,0] + d[:,1]*pred[:,1] + pred[:,2]

    def forward(self, x, edge_index, edge, edge_attr=None):
        # Pass through GNN layers
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)
            x = torch.relu(x)
        wl = self.edge_predictor(x[:,:2], x, edge)
        return wl
