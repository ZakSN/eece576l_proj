import torch
import torch.nn as nn
from layers import SimpleGNNLayer
from layers import GATLayer
from layers import DownsampleCNN

class PlacerGNN(nn.Module):
    '''
    GNN that operates over a T-Graph representing a partially placed circuit
    placed nodes are labelled with a (2D) co-ord. unplaced nodes are labelled
    with the dummy co-ord (-1,-1). Goal is for the final node representation of
    the unplaced nodes to be the correct 2D co-ord.
    '''
    def __init__(self, input_dim, hidden_dim, num_layers, use_cnn=True, use_gnn=True,
                 gnn_passthrough=False, use_com=False):
        super().__init__()
        self.layers = nn.ModuleList()
        self.use_cnn = use_cnn
        self.use_gnn = use_gnn
        self.gnn_passthrough = gnn_passthrough  # skip GNN but still feed raw coords to rho
        self.use_com = use_com                  # replace CNN with deterministic CoM of placed nodes
        # Learnable substitute for the -1,-1 sentinel fed to unplaced nodes in
        # layer 1. Prevents arbitrary out-of-range values corrupting messages
        # while still letting multi-hop signal propagate through u_node hidden states.
        self.unknown_pos = nn.Parameter(torch.zeros(2))

        coord_dim = 2

        # stack of GAT layers (built regardless; skipped in forward when use_gnn=False)
        # First layer receives input_dim + 1 because forward appends is_placed flag.
        if num_layers == 1:
            self.layers.append(GATLayer(input_dim + 1, hidden_dim))
        else:
            self.layers.append(GATLayer(input_dim + 1, hidden_dim))
            for _ in range(num_layers - 2):
                self.layers.append(GATLayer(hidden_dim, hidden_dim))
            self.layers.append(GATLayer(hidden_dim, hidden_dim))

        if use_com:
            rho_in = 2 + input_dim              # CoM (2D) + raw node coords
        elif use_cnn:
            self.cnn = DownsampleCNN()
            if use_gnn:
                rho_in = 133 + hidden_dim       # CNN + GNN embeddings
            elif gnn_passthrough:
                rho_in = 133 + input_dim        # CNN + raw node coords
            else:
                rho_in = 133                    # CNN only
        else:
            rho_in = hidden_dim                 # GNN only (use_gnn must be True)

        self.rho = nn.Sequential(
            nn.Linear(rho_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, coord_dim),
        )

    def _center_of_mass(self, x_orig, batch):
        """Per-graph mean of placed-node coordinates. Placed nodes have x[:,0] != -1."""
        num_graphs = int(batch.max().item()) + 1
        coords = x_orig[:, :2]                                 # first 2 dims are always x,y
        placed = (coords[:, 0] != -1).float().unsqueeze(1)    # (N, 1)
        placed_coords = coords * placed                        # zero out unplaced nodes
        com = torch.zeros(num_graphs, 2, device=x_orig.device)
        cnt = torch.zeros(num_graphs, 1, device=x_orig.device)
        com.scatter_add_(0, batch.unsqueeze(1).expand(-1, 2), placed_coords)
        cnt.scatter_add_(0, batch.unsqueeze(1), placed)
        return com / cnt.clamp(min=1)  # (G, 2)

    def forward(self, x, edge_index, cmap, batch, full_com=None):
        x_orig = x  # keep -1 sentinel intact for CoM detection and passthrough paths
        if self.use_gnn:
            # Replace -1,-1 sentinel with learned unknown_pos so layer-1 messages
            # from unplaced nodes carry a consistent optimisable signal rather than
            # an arbitrary out-of-range value. torch.where keeps gradients flowing
            # to unknown_pos for all unplaced nodes simultaneously.
            unplaced  = (x[:, 0] == -1)
            unknown   = self.unknown_pos.unsqueeze(0).expand(x.shape[0], -1)
            coord_in  = torch.where(unplaced.unsqueeze(1), unknown, x[:, :2])
            is_placed = (~unplaced).float().unsqueeze(1)   # (N, 1)  1=placed 0=unplaced
            x = torch.cat([coord_in, x[:, 2:], is_placed], dim=1)
            for layer in self.layers:
                x = layer(x, edge_index)
                x = nn.functional.relu(x)
        if self.use_com:
            # Prefer pre-computed global CoM (shape (B,2) from dataloader);
            # fall back to on-the-fly computation when calling on a full graph.
            if full_com is not None:
                com = full_com[batch]           # (N, 2)
            else:
                com = self._center_of_mass(x_orig, batch)[batch]
            pred = self.rho(torch.cat([com, x_orig], dim=-1))
        elif self.use_cnn:
            cmap = cmap.unsqueeze(1)
            ds = self.cnn.forward(cmap)
            ds = ds.flatten(start_dim=1)
            ds = ds[batch]
            if self.use_gnn:
                pred = self.rho(torch.cat([ds, x], dim=-1))
            elif self.gnn_passthrough:
                pred = self.rho(torch.cat([ds, x_orig], dim=-1))
            else:
                pred = self.rho(ds)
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
