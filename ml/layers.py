import torch
import torch.nn as nn
import torch_geometric
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops
from torch_geometric.utils import softmax as pyg_softmax

class SimpleGNNLayer(MessagePassing):
    """
    Vanilla MPNN
    Based on Code from Qwen-Coder-Next
    """

    def __init__(self, node_dim, hidden_dim, edge_dim=0):
        """
        Args:
            node_dim (int): dimension of node feature vectors x_i
            hidden_dim (int): internal dimension used in MLPs U and M
            edge_dim (int): dimension of edge feature vectors e_{i,j} (0 = no edge features)
        """
        super().__init__(aggr='add')

        # Message Function
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Update Function
        self.update_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x, edge_index, edge_attr=None):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr=None):
        # PyG automatically infers x_i, x_j
        if edge_attr is not None:
            msg_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        else:
            msg_input = torch.cat([x_i, x_j], dim=-1)
        return self.message_mlp(msg_input)

    def update(self, aggr_out, x):
        combined = torch.cat([x, aggr_out], dim=-1)
        return self.update_mlp(combined)

class DownsampleCNN(nn.Module):
    """Takes a [N, 1, H, W] tensor. First two downsampling stages are mean-pooling,
    last two are conv layers. Final output has 1 channel."""

    def __init__(self):
        super().__init__()
        # Adaptive pool to a fixed spatial size so that the subsequent convs
        # always produce 7x19 = 133 features regardless of cmap dimensions
        # (cmap size varies between site-space and tile-space coordinates).
        self.pool = nn.AdaptiveAvgPool2d((26, 74))  # any HxW -> 26x74
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # 26x74 -> 13x37
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, stride=2, padding=1), # 13x37 -> 7x19
        )

    def forward(self, x):
        # x: [N, 1, H, W]  (e.g. [N, 1, 107, 299])
        x = self.pool(x)
        return self.net(x)  # [N, 1, 7, 19]


class GATLayer(MessagePassing):
    """Single-head Graph Attention Layer (Veličković et al. 2018).

    Drop-in replacement for SimpleGNNLayer when edge features are not needed.
    Accepts edge_dim and edge_attr for interface compatibility but ignores them.

    Self-loops are added inside forward so each node can attend to itself,
    giving it a direct path to preserve its own state across layers.
    """

    def __init__(self, node_dim, hidden_dim, edge_dim=0):
        super().__init__(aggr='add')
        self.W    = nn.Linear(node_dim, hidden_dim, bias=False)
        self.attn = nn.Linear(2 * hidden_dim, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x, edge_index, edge_attr=None):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        h = self.W(x)                                           # (N, hidden_dim)
        src, dst = edge_index
        # Concatenate [h_destination || h_source] per edge, matching eq 4.16
        e     = self.leaky_relu(self.attn(torch.cat([h[dst], h[src]], dim=-1)))
        alpha = pyg_softmax(e, dst, num_nodes=x.size(0))       # (E, 1) per in-edge
        return self.propagate(edge_index, h=h, alpha=alpha)

    def message(self, h_j, alpha):
        # h_j: source node projected features (E, hidden_dim)
        # alpha: softmax-normalised attention weight (E, 1)
        return alpha * h_j

    def update(self, aggr_out):
        return aggr_out                                         # (N, hidden_dim)


if __name__ == "__main__":
    x = torch.randn(1, 107, 299, 1)          # your tensor, batched: [N, H, W, C]
    x = x.permute(0, 3, 1, 2)               # -> [N, C, H, W] = [1, 1, 107, 299]

    model = DownsampleCNN()
    y = model(x)
    y = y.permute(0, 2, 3, 1)               # -> [N, H', W', C'] = [1, 7, 19, 1]

    print("input shape :", x.shape)         # [1, 1, 107, 299]
    print("output shape:", y.shape)         # [1, 7, 19, 1]
