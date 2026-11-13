import torch
import torch.nn.functional as F

def extract_windows(congestion_map: torch.Tensor, pos: torch.Tensor, M: int) -> torch.Tensor:
    """
    Extract M*M windows centered at given positions with zero padding.
    
    Args:
        congestion_map: Tensor of shape (MAX_X, MAX_Y)
        pos: Tensor of shape (N, 2) containing (x, y) coordinates
        M: Window size (should be odd for symmetric centering)
    
    Returns:
        l_feature: Tensor of shape (N, M*M) containing the flattened windows
    """
    if M % 2 == 0:
        raise ValueError("M must be odd for symmetric window centering")
    
    pad = M // 2
    padded_map = F.pad(congestion_map.unsqueeze(0).unsqueeze(0), 
                      (pad, pad, pad, pad), mode='constant', value=0)[0, 0]
    
    # Get the top-left corners for each window
    x_coords = pos[:, 0] - pad
    y_coords = pos[:, 1] - pad
    
    # Create meshgrid for the window offsets
    offsets = torch.arange(M)
    xx, yy = torch.meshgrid(offsets, offsets, indexing='ij')
    
    # Add to coordinates
    window_x = x_coords.unsqueeze(-1).unsqueeze(-1) + xx.unsqueeze(0)
    window_y = y_coords.unsqueeze(-1).unsqueeze(-1) + yy.unsqueeze(0)
    
    # Clamp to valid range for indexing (will get zeros from padding)
    window_x = window_x.clamp(0, padded_map.shape[0] - 1)
    window_y = window_y.clamp(0, padded_map.shape[1] - 1)
    
    # Extract values
    l_feature = padded_map[window_x, window_y]
    
    return l_feature.flatten(start_dim=1)
