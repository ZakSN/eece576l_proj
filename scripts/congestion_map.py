import torch
#import torchvision.transforms as T
import numpy as np
from PIL import Image

def pointwise_congestion_map(x, edge_index, MAX_X, MAX_Y):
    '''
    Compute a pointwise congestion map
    '''
    # get node degrees:
    num_nodes = x.shape[0] #edge_index.max().item() + 1
    node_degrees = torch.bincount(edge_index.view(-1), minlength=num_nodes)

    if x.shape[1] > 2:
        pos = x[:,:2]
    else: pos = x

    pos = pos.to(torch.int)

    # weighted count
    linear_idx = pos[:, 0] * MAX_Y + pos[:, 1]
    counts = torch.bincount(linear_idx, weights=node_degrees, minlength=MAX_X * MAX_Y)
    congestion_map = counts.view(MAX_X, MAX_Y).to(dtype=x.dtype)

    return congestion_map

def rectangle_congestion_map(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    MAX_X: int,
    MAX_Y: int,
) -> torch.Tensor:
    """
    Compute a rectangle congestion map based on node coordinates and edge connectivity.
    Uses cumulative sum for efficient rectangle accumulation.

    Args:
        x: Tensor of shape [N, 2] containing (x, y) coordinates for each node
        edge_index: Tensor of shape [2, E] containing edge connectivity (node pairs)
        MAX_X: Maximum X dimension of the congestion map
        MAX_Y: Maximum Y dimension of the congestion map
        write_image: If True, write the congestion map as an image

    Returns:
        congestion_map: Tensor of shape [MAX_X, MAX_Y] with congestion values
    """
    device = x.device

    # Initialize difference map to zeros
    diff_map = torch.zeros(MAX_X + 2, MAX_Y + 2, dtype=torch.float32, device=device)

    # Get coordinates for all edges at once
    node_i = edge_index[0]  # shape [E]
    node_j = edge_index[1]  # shape [E]

    x1 = x[node_i, 0]  # shape [E]
    y1 = x[node_i, 1]  # shape [E]
    x2 = x[node_j, 0]  # shape [E]
    y2 = x[node_j, 1]  # shape [E]

    # Compute rectangle bounds for all edges
    x_min = torch.minimum(x1, x2).long()  # shape [E]
    x_max = torch.maximum(x1, x2).long()  # shape [E]
    y_min = torch.minimum(y1, y2).long()  # shape [E]
    y_max = torch.maximum(y1, y2).long()  # shape [E]

    # Clamp to map boundaries (with buffer for difference map)
    x_min = torch.clamp(x_min, 0, MAX_X - 1)
    x_max = torch.clamp(x_max, 0, MAX_X - 1)
    y_min = torch.clamp(y_min, 0, MAX_Y - 1)
    y_max = torch.clamp(y_max, 0, MAX_Y - 1)

    # Use difference array technique for rectangle addition
    # For each rectangle, add 1 at (x_min, y_min) and subtract at boundaries
    E = edge_index.shape[1]

    # Add 1 at top-left corner
    diff_map.index_put_(
        (x_min, y_min),
        torch.ones(E, device=device),
        accumulate=True
    )

    # Subtract 1 at right boundary (x_max + 1, y_min)
    right_x = x_max + 1
    valid_right = right_x < MAX_X + 2
    diff_map.index_put_(
        (right_x[valid_right], y_min[valid_right]),
        -torch.ones(valid_right.sum(), device=device),
        accumulate=True
    )

    # Subtract 1 at bottom boundary (x_min, y_max + 1)
    bottom_y = y_max + 1
    valid_bottom = bottom_y < MAX_Y + 2
    diff_map.index_put_(
        (x_min[valid_bottom], bottom_y[valid_bottom]),
        -torch.ones(valid_bottom.sum(), device=device),
        accumulate=True
    )

    # Add 1 at bottom-right corner (x_max + 1, y_max + 1)
    right_x2 = x_max + 1
    bottom_y2 = y_max + 1
    valid_both = (right_x2 < MAX_X + 2) & (bottom_y2 < MAX_Y + 2)
    diff_map.index_put_(
        (right_x2[valid_both], bottom_y2[valid_both]),
        torch.ones(valid_both.sum(), device=device),
        accumulate=True
    )

    # Compute 2D cumulative sum to get the congestion map
    # First along Y axis
    cumsum_y = torch.cumsum(diff_map, dim=1)
    # Then along X axis
    congestion_map = torch.cumsum(cumsum_y, dim=0)[:MAX_X, :MAX_Y]

    return congestion_map

def compute_rectangle_sums(congestion_map, x_src, x_trg):
    """
    Compute the sum of congestion values over rectangular regions.

    Args:
       congestion_map: Tensor of shape [MAX_X, MAX_Y]
       x_src: Tensor of shape [N, 2] containing source coordinates [x1, y1]
       x_trg: Tensor of shape [N, 2] containing target coordinates [x2, y2]

    Returns:
       congestion: Tensor of shape [N, 1] with sum for each rectangle
    """
    N = x_src.shape[0]
    device = congestion_map.device

    # Sort coordinates to get proper rectangle boundaries
    x1 = torch.min(x_src[:, 0], x_trg[:, 0]).long()
    y1 = torch.min(x_src[:, 1], x_trg[:, 1]).long()
    x2 = torch.max(x_src[:, 0], x_trg[:, 0]).long()
    y2 = torch.max(x_src[:, 1], x_trg[:, 1]).long()

    # Create integral image (summed area table)
    # integral[i,j] = sum of elements from (0,0) to (i-1,j-1)
    MAX_X, MAX_Y = congestion_map.shape
    integral = torch.zeros(MAX_X + 1, MAX_Y + 1, device=device)
    integral[1:, 1:] = congestion_map.cumsum(dim=0).cumsum(dim=1)

    # Compute rectangle sums using integral image
    # sum = integral[x2+1, y2+1] - integral[x1, y2+1] - integral[x2+1, y1] + integral[x1, y1]
    region_sum = (integral[x2 + 1, y2 + 1] -
                  integral[x1, y2 + 1] -
                  integral[x2 + 1, y1] +
                  integral[x1, y1])

    return region_sum.unsqueeze(1)

def save_congestion_map(congestion_map, name):
    # Move to CPU for image processing
    cong_np = congestion_map.cpu().numpy()
    if cong_np.max() > cong_np.min():
        cong_normalized = (cong_np - cong_np.min()) / (cong_np.max() - cong_np.min())
    else:
        cong_normalized = np.zeros_like(cong_np)
    cong_image = (cong_normalized * 255).astype(np.uint8)

    # Create and save image
    img = Image.fromarray(cong_image, mode='L')
    img.save(name)

