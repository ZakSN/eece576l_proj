import torch
import torch.nn as nn
from layers import SimpleGNNLayer
from gcn import GCNLayer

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

class SimpleCNN2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.ReLU(),
            nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(16, 16)

    def forward(self, x):
        if x.dim() == 2:  # (H, W) -> (1, 1, H, W)
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:  # (B, H, W) -> (B, 1, H, W)
            x = x.unsqueeze(1)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return x#self.classifier(x).squeeze(-1)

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
        #self.layers.append(SimpleGNNLayer(input_dim, edge_dim, hidden_dim))
        self.layers.append(GCNLayer(input_dim, edge_dim, hidden_dim))
        for _ in range(num_layers - 1):
            #self.layers.append(SimpleGNNLayer(hidden_dim, edge_dim, hidden_dim))
            self.layers.append(GCNLayer(hidden_dim, edge_dim, hidden_dim))

        # Edge prediction
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),
            #nn.ReLU(),
            #nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
            #nn.Softplus()
        )

    def edge_predictor(self, pos, x, edge):
        x_i = x[edge[0]]
        x_j = x[edge[1]]

        # wirelength prediction
        #p = self.rho(torch.cat([x_i, x_j], dim=-1))
        #return p.abs()
        delta = torch.abs(pos[edge[0]] - pos[edge[1]])
        delta = delta.sum(1).unsqueeze(1)

        #print(g.shape)
        #g = gmap.sum()/(168*299)

        #print(pos[edge[0]].shape)

        #g = gmap.repeat(x_i.shape[0], 1)
        #src_bin = pos[edge[0]]
        #trg_bin = pos[edge[1]]

        #gmap = gmap.squeeze()
        #src_gmap = gmap[src_bin]
        #trg_gmap = gmap[trg_bin]
        r = self.rho(torch.cat([x_i, x_j], dim=-1))
        weight = torch.sigmoid(delta * 1).view(-1)
        pred = nn.functional.softplus(weight * r[:, 0]) + (1 - weight) * r[:, 1]
        return pred
        #return delta[:,0]*r[:,0] + delta[:,1]*r[:,1] + r[:,2]
        #return r[:,0]*1 + r[:,1]*3 + r[:,2]*5 + r[:,3]*10 + r[:,4]*12 + r[:,5]*14

    def forward(self, x, edge_index, edge_attr, edge):
        pos = x[:,:2]

        # Pass through GNN layers
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)
            x = torch.relu(x)
        wl = self.edge_predictor(pos, x, edge)
        return wl
