import torch
import torch.nn as nn
from layers import SimpleGNNLayer

class PlacerGNN(nn.Module):
    '''
    GNN that operates over a T-Graph representing a partially placed circuit
    placed nodes are labelled with a (2D) co-ord. unplaced nodes are labelled
    with the dummy co-ord (1,1). Goal is for the final node representation of
    the unplaced nodes to be the correct 2D co-ord.
    '''
    def __init__(self, coord_dim, hidden_dim, num_layers):
        super().__init__()
        self.layers = nn.ModuleList()
        # stack of MPNNs
        # input and output node feature size must be coord dim
        if num_layers == 1:
            self.layers.append(SimpleGNNLayer(coord_dim, 0, coord_dim))
        else:
            self.layers.append(SimpleGNNLayer(coord_dim, 0, hidden_dim))
            for _ in range(num_layers - 2):
                self.layers.append(SimpleGNNLayer(hidden_dim, 0, hidden_dim))
            self.layers.append(SimpleGNNLayer(hidden_dim, 0, coord_dim))

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:  # apply ReLU to all but last layer
                x = nn.functional.relu(x)
            else:  # last layer: use Softplus for non-negative output
                x = nn.functional.softplus(x)
        return x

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
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )

    def edge_predictor(self, x, edge):
        x_i = x[edge[0]]
        x_j = x[edge[1]]

        # wirelength prediction
        #p = self.rho(torch.cat([x_i, x_j], dim=-1))
        #return p.abs()
        return self.rho(torch.cat([x_i, x_j], dim=-1))

    def forward(self, x, edge_index, edge, edge_attr):
        # Pass through GNN layers
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr=edge_attr)
            x = torch.relu(x)
        wl = self.edge_predictor(x, edge)
        return wl
