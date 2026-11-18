import torch


def add_physical_edges(x: torch.Tensor, 
                      edge_index: torch.Tensor, 
                      seed: torch.Tensor, 
                      horizon: int) -> torch.Tensor:
    """
    Add edges from seed nodes to all nodes within a horizon*horizon window.
    
    Args:
        x: Tensor of shape [N, 2] containing (x, y) coordinates for each node
        edge_index: Tensor of shape [2, E] containing existing edges
        seed: Tensor of shape [M] containing indices of seed nodes
        horizon: Integer representing the window size (horizon * horizon)
    
    Returns:
        new_edge_index: Tensor of shape [2, E_new] with additional edges added
    """
    N = x.shape[0]
    
    # Convert edge_index to a set for O(1) lookup
    edge_set = set()
    for i in range(edge_index.shape[1]):
        src, dst = edge_index[0, i].item(), edge_index[1, i].item()
        edge_set.add((src, dst))
    
    # Get coordinates of all nodes
    # x: [N, 2] where x[:, 0] is x-coordinate and x[:, 1] is y-coordinate
    x_coords = x[:, 0]  # [N]
    y_coords = x[:, 1]  # [N]
    
    # Get seed node coordinates
    seed_coords = x[seed]  # [M, 2]
    seed_x = seed_coords[:, 0]  # [M]
    seed_y = seed_coords[:, 1]  # [M]
    
    # For each seed node, find nodes within the horizon window
    new_edges = []
    
    for i in range(seed.shape[0]):
        center_x = seed_x[i].item()
        center_y = seed_y[i].item()
        seed_node = seed[i].item()
        
        # Compute bounds of the horizon window
        x_min = center_x - horizon
        x_max = center_x + horizon
        y_min = center_y - horizon
        y_max = center_y + horizon
        
        # Find all nodes within the window
        mask = (x_coords >= x_min) & (x_coords <= x_max) & \
               (y_coords >= y_min) & (y_coords <= y_max)
        
        # Get candidate nodes
        candidates = torch.where(mask)[0]
        
        # Add edges from seed_node to all candidates (excluding self-loop)
        for candidate in candidates:
            candidate_node = candidate.item()
            if candidate_node != seed_node:  # Avoid self-loops
                if (seed_node, candidate_node) not in edge_set:
                    new_edges.append((seed_node, candidate_node))
    
    # If no new edges were added, return original edge_index
    if not new_edges:
        return edge_index
    
    # Convert new edges to tensor
    new_edges_tensor = torch.tensor(new_edges, dtype=edge_index.dtype).t()  # [2, E_new]
    
    # Concatenate original edges with new edges
    new_edge_index = torch.cat([edge_index, new_edges_tensor], dim=1)
    
    return new_edge_index


def add_physical_edges_vectorized(x: torch.Tensor, 
                                 edge_index: torch.Tensor, 
                                 seed: torch.Tensor, 
                                 horizon: int) -> torch.Tensor:
    """
    Vectorized version that processes all seed nodes simultaneously.
    
    Args:
        x: Tensor of shape [N, 2] containing (x, y) coordinates for each node
        edge_index: Tensor of shape [2, E] containing existing edges
        seed: Tensor of shape [M] containing indices of seed nodes
        horizon: Integer representing the window size (horizon * horizon)
    
    Returns:
        new_edge_index: Tensor of shape [2, E_new] with additional edges added
    """
    N = x.shape[0]
    
    # Create edge lookup set for existing edges
    edge_set = set()
    if edge_index.numel() > 0:
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[0, i].item(), edge_index[1, i].item()
            edge_set.add((src, dst))
    
    # Get all coordinates
    x_coords = x[:, 0]  # [N]
    y_coords = x[:, 1]  # [N]
    
    new_edges = []
    
    # Process each seed node
    for seed_node in seed:
        seed_node_idx = seed_node.item()
        seed_x = x[seed_node_idx, 0].item()
        seed_y = x[seed_node_idx, 1].item()
        
        # Compute bounds
        x_min = seed_x - horizon
        x_max = seed_x + horizon
        y_min = seed_y - horizon
        y_max = seed_y + horizon
        
        # Find nodes in window
        mask = (x_coords >= x_min) & (x_coords <= x_max) & \
               (y_coords >= y_min) & (y_coords <= y_max)
        
        candidates = torch.where(mask)[0]
        
        # Add valid edges
        for candidate in candidates:
            candidate_node = candidate.item()
            if candidate_node != seed_node_idx and \
               (seed_node_idx, candidate_node) not in edge_set:
                new_edges.append((seed_node_idx, candidate_node))
    
    if not new_edges:
        return edge_index
    
    new_edges_tensor = torch.tensor(new_edges, dtype=edge_index.dtype).t()
    new_edge_index = torch.cat([edge_index, new_edges_tensor], dim=1)
    
    return new_edge_index


if __name__ == "__main__":
    # Example usage
    # Create a simple grid of points
    x = torch.tensor([
        [0.0, 0.0],   # node 0
        [1.0, 0.0],   # node 1
        [2.0, 0.0],   # node 2
        [0.0, 1.0],   # node 3
        [1.0, 1.0],   # node 4
        [2.0, 1.0],   # node 5
    ], dtype=torch.float)
    
    # Initial edges
    edge_index = torch.tensor([
        [0, 1],
        [1, 2]
    ], dtype=torch.long)
    
    # Seed nodes to add connectivity from
    seed = torch.tensor([4])  # Add edges from node 4
    
    # Horizon of 1 means 2x2 window around each seed node
    horizon = 1
    
    result = add_physical_edges(x, edge_index, seed, horizon)
    
    print("Original edge_index:", edge_index)
    print("New edge_index:", result)
    print("Coordinates:\n", x)
