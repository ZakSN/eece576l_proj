import torch
import torch.nn as nn
from layers import SimpleGNNLayer, GCNLayer, GATLayer, DownsampleCNN


def _make_layer(layer_type, in_dim, out_dim):
    if layer_type == 'gat':
        return GATLayer(in_dim, out_dim)
    elif layer_type == 'gcn':
        return GCNLayer(in_dim, out_dim)
    elif layer_type == 'mpnn':
        return SimpleGNNLayer(in_dim, out_dim)
    else:
        raise ValueError(f"Unknown layer_type '{layer_type}'. Choose gat / gcn / mpnn.")


class PlacerGNN(nn.Module):
    '''
    GNN that operates over a T-Graph representing a partially placed circuit.
    Placed nodes are labelled with a (2D) co-ord; unplaced nodes carry (-1,-1).
    Goal: predict the correct 2D co-ord for each unplaced node.

    Args:
        input_dim:         width of node feature vectors (coords + type_hash + cmap window)
        hidden_dim:        GNN and MLP hidden width
        num_layers:        number of stacked GNN layers (default 2)
        learnable_unknown: replace -1,-1 with a learnable unknown_pos before layer 1
        use_is_placed:     append a 1/0 is_placed flag to the GNN input
        layer_type:        message-passing layer — 'gat' (default) | 'gcn' | 'mpnn'
    '''
    def __init__(self, input_dim, hidden_dim, num_layers=2,
                 learnable_unknown=True, use_is_placed=True, use_window=True,
                 hop_init=False, layer_type='gat'):
        super().__init__()
        self.learnable_unknown = learnable_unknown
        self.use_is_placed     = use_is_placed
        self.use_window        = use_window
        self.hop_init          = hop_init

        if learnable_unknown and not hop_init:
            # Learnable substitute for the unplaced sentinel at layer 1.
            # Prevents out-of-range values corrupting messages while still
            # letting multi-hop signal propagate through u_node hidden states.
            # Not needed when hop_init=True (1-hop mean is used instead).
            self.unknown_pos = nn.Parameter(torch.zeros(2))

        # With use_window=False, drop congestion-window columns (3+); keep
        # only coords (2) + type_hash (1).  input_dim is always the full width
        # so the same DataLoader works for both settings.
        gnn_in = input_dim if use_window else 3
        gnn_in += (1 if use_is_placed else 0)

        self.layers = nn.ModuleList()
        self.layers.append(_make_layer(layer_type, gnn_in, hidden_dim))
        for _ in range(num_layers - 1):
            self.layers.append(_make_layer(layer_type, hidden_dim, hidden_dim))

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
        # Sentinel after coord normalisation is -5.0; use threshold to detect.
        unplaced = (x[:, 0] < -4.0)                           # (N,) bool

        if self.hop_init:
            # Initialise each unplaced node's coordinate to the mean of its
            # 1-hop placed neighbours (undirected).  Falls back to 0.0
            # (normalised per-graph mean) when no placed neighbours exist.
            placed = ~unplaced
            src = torch.cat([edge_index[0], edge_index[1]])
            dst = torch.cat([edge_index[1], edge_index[0]])
            placed_src  = placed[src]
            p_src, p_dst = src[placed_src], dst[placed_src]
            N = x.shape[0]
            coord_sum = torch.zeros(N, 2, dtype=x.dtype, device=x.device)
            coord_sum.scatter_add_(0, p_dst.unsqueeze(1).expand(-1, 2),
                                   x[p_src, :2])
            count = torch.zeros(N, dtype=x.dtype, device=x.device)
            count.scatter_add_(0, p_dst,
                               torch.ones(p_src.shape[0], dtype=x.dtype,
                                          device=x.device))
            hop_mean = coord_sum / count.clamp(min=1).unsqueeze(1)
            coord_in = torch.where(unplaced.unsqueeze(1), hop_mean, x[:, :2])
        elif self.learnable_unknown:
            unknown  = self.unknown_pos.unsqueeze(0).expand(x.shape[0], -1)
            coord_in = torch.where(unplaced.unsqueeze(1), unknown, x[:, :2])
        else:
            coord_in = x[:, :2]

        # type_hash only (col 2) when windows are off; type_hash + windows otherwise
        feat = x[:, 2:] if self.use_window else x[:, 2:3]

        if self.use_is_placed:
            is_placed = (~unplaced).float().unsqueeze(1)       # (N, 1)
            x_gnn = torch.cat([coord_in, feat, is_placed], dim=1)
        else:
            x_gnn = torch.cat([coord_in, feat], dim=1)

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
    def __init__(self, input_dim, hidden_dim, num_layers=2, use_window=True, edge_dim=10,
                 layer_type='gat'):
        super().__init__()
        self.layers = nn.ModuleList()
        self.use_window = use_window
        self.edge_dim = edge_dim
        # Node features fed into the GNN: full input (coords + type_hash + windows)
        # when use_window=True, coordinates only when False.
        gnn_in = input_dim if use_window else 2
        self.layers.append(_make_layer(layer_type, gnn_in, hidden_dim))
        for _ in range(num_layers - 1):
            self.layers.append(_make_layer(layer_type, hidden_dim, hidden_dim))

        # Edge prediction MLP: [h_i || h_j || target_edge_attr]
        rho_in = 2 * hidden_dim + edge_dim
        self.rho = nn.Sequential(
            nn.Linear(rho_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def edge_predictor(self, x, edge, target_edge_attr=None):
        h_i = x[edge[0]]
        h_j = x[edge[1]]
        if target_edge_attr is not None and self.edge_dim > 0:
            return self.rho(torch.cat([h_i, h_j, target_edge_attr], dim=-1))
        return self.rho(torch.cat([h_i, h_j], dim=-1))

    def forward(self, x, edge_index, edge, edge_attr=None, target_edge_attr=None):
        gnn_x = x if self.use_window else x[:, :2]
        for layer in self.layers:
            gnn_x = layer(gnn_x, edge_index)
            gnn_x = torch.relu(gnn_x)
        return self.edge_predictor(gnn_x, edge, target_edge_attr)
