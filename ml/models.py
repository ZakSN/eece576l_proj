import torch
import torch.nn as nn
from layers import SimpleGNNLayer
from layers import DownsampleCNN

class PlacerGNN(nn.Module):
    '''
    GNN that operates over a T-Graph representing a partially placed circuit
    placed nodes are labelled with a (2D) co-ord. unplaced nodes are labelled
    with the dummy co-ord (-1,-1). Goal is for the final node representation of
    the unplaced nodes to be the correct 2D co-ord.
    '''
    def __init__(self, input_dim, hidden_dim, num_layers, use_cnn=True, use_gnn=True):
        super().__init__()
        self.layers = nn.ModuleList()
        self.use_cnn = use_cnn
        self.use_gnn = use_gnn

        coord_dim = 2

        # stack of MPNNs (built regardless; skipped in forward when use_gnn=False)
        if num_layers == 1:
            self.layers.append(SimpleGNNLayer(input_dim, hidden_dim))
        else:
            self.layers.append(SimpleGNNLayer(input_dim, hidden_dim))
            for _ in range(num_layers - 2):
                self.layers.append(SimpleGNNLayer(hidden_dim, hidden_dim))
            self.layers.append(SimpleGNNLayer(hidden_dim, hidden_dim))

        if use_cnn:
            self.cnn = DownsampleCNN()
            rho_in = 133 + (hidden_dim if use_gnn else 0)
        else:
            rho_in = hidden_dim  # use_gnn must be True if use_cnn is False

        self.rho = nn.Sequential(
            nn.Linear(rho_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, coord_dim),
        )

    def forward(self, x, edge_index, cmap, batch):
        if self.use_gnn:
            for layer in self.layers:
                x = layer(x, edge_index)
                x = nn.functional.relu(x)
        if self.use_cnn:
            cmap = cmap.unsqueeze(1)
            ds = self.cnn.forward(cmap)
            ds = ds.flatten(start_dim=1)
            ds = ds[batch]
            pred = self.rho(ds if not self.use_gnn else torch.cat([ds, x], dim=-1))
        else:
            pred = self.rho(x)
        return pred

class RouterGNN(nn.Module):
    '''
    GNN that operates over a T-Graph representing a placed, and partially routed circuit
    i.e. every node has a 2D co-ord associated with it
    goal is to predict edge weights
    '''
    def __init__(self, input_dim, hidden_dim, num_layers=2, use_window=True, edge_dim=3):
        super().__init__()
        self.layers = nn.ModuleList()
        self.use_window = use_window
        self.edge_dim = edge_dim
        # Stack of MPNNs
        self.layers.append(SimpleGNNLayer(2, hidden_dim, edge_dim=edge_dim))
        for _ in range(num_layers - 1):
            self.layers.append(SimpleGNNLayer(hidden_dim, hidden_dim, edge_dim=edge_dim))

        # Edge prediction
        if use_window:
            rho_in = 2*(input_dim - 2) + 2*hidden_dim
        else:
            rho_in = 2*hidden_dim
        self.rho = nn.Sequential(
            nn.Linear(rho_in, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def edge_predictor(self, local_congestion_features, x, edge):
        x_i = x[edge[0]]
        x_j = x[edge[1]]

        if self.use_window:
            lcf_i = local_congestion_features[edge[0]]
            lcf_j = local_congestion_features[edge[1]]
            return self.rho(torch.cat([lcf_i, lcf_j, x_i, x_j], dim=-1))
        else:
            return self.rho(torch.cat([x_i, x_j], dim=-1))

    def forward(self, x, edge_index, edge, edge_attr=None):
        # Pass through GNN layers
        local_congestion_features = x[:,2:]
        x = x[:,:2]
        ea = edge_attr if self.edge_dim > 0 else None
        for layer in self.layers:
            x = layer(x, edge_index, ea)
            x = torch.relu(x)
        wl = self.edge_predictor(local_congestion_features, x, edge)
        return wl
