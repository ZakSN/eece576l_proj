import torch
import torch.nn as nn
import torch_geometric
from torch_geometric.nn import MessagePassing

class SimpleGNNLayer(MessagePassing):
    """
    Vanilla MPNN
    Based on Code from Qwen-Coder-Next
    """

    def __init__(self, node_dim, edge_dim, hidden_dim):
        """
        Args:
            node_dim (int): dimension of node feature vectors x_i
            edge_dim (int): dimension of edge feature vectors e_{i,j}
            hidden_dim (int): internal dimension used in MLPs U and M
        """
        super().__init__(aggr='add')
        #super().__init__(aggr='multiply')

        # Message Function
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            #nn.ReLU(),
            #nn.Linear(hidden_dim, hidden_dim),
            #nn.ReLU(),
            #nn.Linear(hidden_dim, hidden_dim),
        )

        # Update Function
        self.update_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x, edge_index, edge_attr=None):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr=None):
        # PyG automatically infers x_i, x_j, e_ij
        if edge_attr != None:
            msg_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        else:

            def polar(i,j):
                x_src = i[:,:2]
                x_trg = j[:,:2]
                #print(x_src.shape, x_trg.shape)

                # Compute displacement vector from src to trg
                delta = x_trg - x_src  # shape: (N, 2)

                # Compute Euclidean distance (r)
                r = torch.norm(delta, dim=1)  # shape: (N,)

                # Compute angle (theta) using atan2
                # atan2(y, x) gives angle from positive x-axis
                theta = torch.atan2(delta[:, 1], delta[:, 0])  # shape: (N,)

                # Stack r and theta to get (N, 2)
                v_st = torch.stack([r, theta], dim=1)

                return torch.cat([v_st, i[:,2:]], dim=-1)
            #x_i_out = polar(x_i, x_j)
            #x_j_out = polar(x_j, x_i)
            #msg_input = torch.cat([x_i_out, x_j_out], dim=-1)
            msg_input = torch.cat([x_i, x_j], dim=-1)
        return self.message_mlp(msg_input)

    def update(self, aggr_out, x):
        combined = torch.cat([x, aggr_out], dim=-1)
        return self.update_mlp(combined)

