import torch
import torch.nn as nn
from layers import SimpleGNNLayer
from layers import GATLayer
from layers import DownsampleCNN

class PlacerGNN(nn.Module):
    '''
    GNN that operates over a T-Graph representing a partially placed circuit.
    Placed nodes are labelled with a (2D) co-ord; unplaced nodes carry (-1,-1).
    Goal: predict the correct 2D co-ord for each unplaced node.

    Args:
        input_dim:         width of node feature vectors (coords + type_hash + cmap window)
        hidden_dim:        GNN and MLP hidden width
        num_layers:        number of stacked GATLayers (default 2)
        learnable_unknown: replace -1,-1 with a learnable unknown_pos before layer 1
                           (ablation 2: set False to use fixed -1,-1 sentinel)
        use_is_placed:     append a 1/0 is_placed flag to the GNN input
                           (ablation 3: set False to omit the flag)
        use_mpnn:          use SimpleGNNLayer (MPNN) instead of GATLayer
                           (ablation 4: set True to compare against attention)
    '''
    def __init__(self, input_dim, hidden_dim, num_layers=2,
                 learnable_unknown=True, use_is_placed=True, use_mpnn=False):
        super().__init__()
        self.learnable_unknown = learnable_unknown
        self.use_is_placed     = use_is_placed

        if learnable_unknown:
            # Learnable substitute for the -1,-1 sentinel at layer 1.
            # Prevents out-of-range values corrupting messages while still
            # letting multi-hop signal propagate through u_node hidden states.
            self.unknown_pos = nn.Parameter(torch.zeros(2))

        LayerClass = SimpleGNNLayer if use_mpnn else GATLayer
        gnn_in = input_dim + (1 if use_is_placed else 0)

        self.layers = nn.ModuleList()
        self.layers.append(LayerClass(gnn_in, hidden_dim))
        for _ in range(num_layers - 1):
            self.layers.append(LayerClass(hidden_dim, hidden_dim))

        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x, edge_index):
        unplaced = (x[:, 0] == -1)                             # (N,) bool

        if self.learnable_unknown:
            unknown  = self.unknown_pos.unsqueeze(0).expand(x.shape[0], -1)
            coord_in = torch.where(unplaced.unsqueeze(1), unknown, x[:, :2])
        else:
            coord_in = x[:, :2]                                # pass -1,-1 as-is

        if self.use_is_placed:
            is_placed = (~unplaced).float().unsqueeze(1)       # (N, 1)
            x_gnn = torch.cat([coord_in, x[:, 2:], is_placed], dim=1)
        else:
            x_gnn = torch.cat([coord_in, x[:, 2:]], dim=1)

        for layer in self.layers:
            x_gnn = layer(x_gnn, edge_index)
            x_gnn = nn.functional.relu(x_gnn)

        return self.rho(x_gnn)


class RouterGNN(nn.Module):
    '''
    GNN that operates over a T-Graph representing a placed, and partially routed circuit
    i.e. every node has a 2D co-ord associated with it
    goal is to predict edge weights
    '''
    def __init__(self, input_dim, hidden_dim, num_layers=2, use_window=True, edge_dim=10):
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
