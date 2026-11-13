import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree


class GCNLayer(MessagePassing):
    """Graph Convolutional Network layer with edge features support."""
    
    def __init__(self, node_dim, edge_dim, hidden_dim, node_dim_index=0):
        """
        Initialize GCN layer.
        
        Args:
            node_dim: Dimension of input node features
            edge_dim: Dimension of input edge features
            hidden_dim: Dimension of output hidden features
            node_dim_index: Index of the node dimension in the input tensor (default: 0)
        """
        # Initialize PyG's MessagePassing with the node dimension index
        super().__init__(aggr='add', node_dim=node_dim_index)
        
        # Store feature dimensions (not to be confused with PyG's self.node_dim which is the dimension INDEX)
        self._node_feature_dim = node_dim
        self._edge_dim = edge_dim
        self._hidden_dim = hidden_dim
        
        # Linear transformation for node features
        self.node_lin = nn.Linear(node_dim, hidden_dim, bias=False)
        
        # Linear transformation for edge features
        if edge_dim > 0:
            self.edge_lin = nn.Linear(edge_dim, hidden_dim, bias=False)
            self._edge_dim = edge_dim
        else:
            self.edge_lin = None
            self._edge_dim = 0
            
        # Bias term
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        self.hidden_dim = hidden_dim
        
        # Reset parameters
        self.reset_parameters()
    
    def reset_parameters(self):
        """Reset parameters using Xavier uniform initialization."""
        nn.init.xavier_uniform_(self.node_lin.weight)
        if self.edge_lin is not None:
            nn.init.xavier_uniform_(self.edge_lin.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, x, edge_index, edge_attr=None):
        """
        Forward pass of the GCN layer.
        
        Args:
            x: Node feature matrix of shape [num_nodes, node_dim]
            edge_index: Edge index matrix of shape [2, num_edges]
            edge_attr: Edge feature matrix of shape [num_edges, edge_dim] (optional)
            
        Returns:
            Updated node embeddings of shape [num_nodes, hidden_dim]
        """
        # Validate input shapes
        if x.dim() != 2:
            raise ValueError(f"Expected x to have 2 dimensions, got {x.dim()}")
        
        # Normalize edge_attr to 2D if 1D
        if edge_attr is not None and edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(-1)
        
        # Store original edge count
        original_num_edges = edge_index.size(1)
        
        # Add self-loops to the adjacency matrix
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        
        # Expand edge_attr to include self-loops (with zero attributes)
        if edge_attr is not None:
            num_self_loops = edge_index.size(1) - original_num_edges
            if num_self_loops > 0:
                device = edge_attr.device
                self_loop_attrs = torch.zeros(num_self_loops, edge_attr.size(1), dtype=edge_attr.dtype, device=device)
                edge_attr = torch.cat([edge_attr, self_loop_attrs], dim=0)
        
        # Compute normalization coefficients
        row, col = edge_index
        deg = degree(row, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        
        # Propagate messages through the graph
        # Pass edge_attr as keyword argument to message() function
        size = (x.size(0), x.size(0))
        return self.propagate(edge_index, x=x, edge_attr=edge_attr, norm=norm, size=size)
    
    def message(self, x_j, edge_attr=None, norm=None):
        """
        Compute messages from neighbor nodes.
        
        Args:
            x_j: Node features of shape [num_edges, node_dim]
            edge_attr: Edge features of shape [num_edges, edge_dim] (optional)
            norm: Normalization coefficients of shape [num_edges]
            
        Returns:
            Messages of shape [num_edges, hidden_dim]
        """
        # Transform node features
        x_j = self.node_lin(x_j)
        
        # Add edge features if provided
        if self.edge_lin is not None and edge_attr is not None:
            x_j = x_j + self.edge_lin(edge_attr)
        
        # Apply normalization
        if norm is not None:
            return norm.view(-1, 1) * x_j
        return x_j
    
    def update(self, aggr_out):
        """
        Update node embeddings after aggregation.
        
        Args:
            aggr_out: Aggregated messages of shape [num_nodes, hidden_dim]
            
        Returns:
            Updated node embeddings of shape [num_nodes, hidden_dim]
        """
        return aggr_out + self.bias
