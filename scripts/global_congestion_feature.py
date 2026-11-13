import torch
import os


def write_tensor_to_image(tensor: torch.Tensor, path: str, normalize: bool = True):
    """
    Writes a 2D tensor to a grayscale image file.
    
    Args:
        tensor: 2D tensor to write
        path: Path to save the image
        normalize: Whether to normalize tensor values to [0, 255]
    """
    try:
        from PIL import Image
        import numpy as np
        
        # Convert to numpy
        arr = tensor.cpu().numpy()
        
        # Normalize to [0, 255] if needed
        if normalize:
            arr_min, arr_max = arr.min(), arr.max()
            if arr_max - arr_min > 0:
                arr = (arr - arr_min) / (arr_max - arr_min) * 255
            else:
                arr = arr * 255
        
        # Convert to uint8
        arr = arr.astype(np.uint8)
        
        # Create and save image
        img = Image.fromarray(arr, mode='L')
        img.save(path)
    except ImportError:
        print(f"PIL not available, skipping image write to {path}")


def compute_global_congestion_features(
    congestion_map: torch.Tensor,
    pos: torch.Tensor,
    M: int,
    write_image: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes average-pooled features from congestion map and extracts features
    at specified positions.

    Args:
        congestion_map: Tensor of shape (MAX_X, MAX_Y)
        pos: Tensor of shape (N, 2) containing (x, y) coordinates
        M: Number of regions in each dimension (output will be M x M)
        write_image: If True, writes congestion_map and pool to grayscale images

    Returns:
        pool: Tensor of shape (M, M) containing average values per region
        features: Tensor of shape (N, M*M-1) where features[i,:] contains
                  all regions except the one containing pos[i]
    """
    # Get dimensions
    MAX_X, MAX_Y = congestion_map.shape

    # Compute region size in original coordinates
    region_x_size = MAX_X / M
    region_y_size = MAX_Y / M

    # Initialize pool tensor
    pool = torch.zeros(M, M)

    # Compute average for each region
    for i in range(M):
        for j in range(M):
            # Get the coordinate range for this region
            x_start = int(region_x_size * i)
            x_end = int(region_x_size * (i + 1))
            y_start = int(region_y_size * j)
            y_end = int(region_y_size * (j + 1))

            # Handle potential rounding issues at boundaries
            if i == M - 1:
                x_end = MAX_X
            if j == M - 1:
                y_end = MAX_Y

            # Extract region and compute mean
            region = congestion_map[x_start:x_end, y_start:y_end]
            pool[i, j] = region.mean()

    # Optionally write images
    if write_image:
        # Get base directory and filenames
        base_dir = os.path.dirname(os.path.abspath(__file__))
        congestion_path = os.path.join(base_dir, "congestion_map.png")
        pool_path = os.path.join(base_dir, "pool.png")
        
        # Write congestion map
        write_tensor_to_image(congestion_map, congestion_path)
        
        # Upscale pool to same resolution as congestion_map and write
        pool_upscaled = torch.kron(pool, torch.ones(MAX_X // M, MAX_Y // M))
        write_tensor_to_image(pool_upscaled, pool_path)

    # Compute all regions flattened: [0, 1, 2, ..., M*M-1]
    all_region_indices = torch.arange(M * M)
    
    # For each region r, compute the feature vector (all regions except r)
    # We'll use a cyclic permutation: start from r+1 and wrap around
    feature_lookup = torch.zeros(M * M, M * M - 1, dtype=pool.dtype)
    for r in range(M * M):
        # Get all indices except r
        other_indices = torch.cat([all_region_indices[:r], all_region_indices[r+1:]])
        # Get corresponding pool values
        feature_lookup[r] = pool.view(-1)[other_indices]

    # For each position, find which region it belongs to and get its feature vector
    pos_x_indices = (pos[:, 0] / region_x_size).long().clamp(0, M - 1)
    pos_y_indices = (pos[:, 1] / region_y_size).long().clamp(0, M - 1)
    
    # Convert to flat region indices
    pos_region_indices = pos_x_indices * M + pos_y_indices

    # Get the feature vector for each position's region
    features = feature_lookup[pos_region_indices]

    return pool, features


def compute_global_congestion_features_fast(
    congestion_map: torch.Tensor,
    pos: torch.Tensor,
    M: int,
    write_image: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Optimized version using tensor operations instead of loops.
    
    Args:
        congestion_map: Tensor of shape (MAX_X, MAX_Y)
        pos: Tensor of shape (N, 2) containing (x, y) coordinates
        M: Number of regions in each dimension
        write_image: If True, writes congestion_map and pool to grayscale images

    Returns:
        pool: Tensor of shape (M, M) containing average values per region
        features: Tensor of shape (N, M*M-1) with feature vectors for each position
    """
    MAX_X, MAX_Y = congestion_map.shape

    # Compute region sizes
    region_x_size = MAX_X / M
    region_y_size = MAX_Y / M

    # Create region index grid for each pixel
    x_coords = torch.arange(MAX_X).unsqueeze(1).expand(-1, MAX_Y)
    y_coords = torch.arange(MAX_Y).expand(MAX_X, -1)
    
    region_x = (x_coords / region_x_size).long().clamp(0, M - 1)
    region_y = (y_coords / region_y_size).long().clamp(0, M - 1)

    # Flatten everything for aggregation
    flat_congestion = congestion_map.flatten()
    flat_region_x = region_x.flatten()
    flat_region_y = region_y.flatten()
    flat_region_idx = flat_region_x * M + flat_region_y

    # Compute sums and counts for each region using scatter_add
    pool_flat = torch.zeros(M * M, dtype=congestion_map.dtype).scatter_add(
        0, flat_region_idx, flat_congestion
    )
    counts = torch.zeros(M * M, dtype=torch.long).scatter_add(
        0, flat_region_idx, torch.ones_like(flat_region_idx)
    )
    
    # Compute mean
    pool_flat = pool_flat / counts.clamp(min=1)
    pool_flat[counts == 0] = 0
    pool = pool_flat.view(M, M)

    # Optionally write images
    if write_image:
        # Get base directory and filenames
        base_dir = os.path.dirname(os.path.abspath(__file__))
        congestion_path = os.path.join(base_dir, "congestion_map.png")
        pool_path = os.path.join(base_dir, "pool.png")
        
        # Write congestion map
        write_tensor_to_image(congestion_map, congestion_path)
        
        # Upscale pool to same resolution as congestion_map and write
        pool_upscaled = torch.kron(pool, torch.ones(MAX_X // M, MAX_Y // M))
        write_tensor_to_image(pool_upscaled, pool_path)

    # Pre-compute feature lookup table: for each region r, 
    # feature_lookup[r] = all regions except r
    all_region_indices = torch.arange(M * M)
    feature_lookup = torch.zeros(M * M, M * M - 1, dtype=pool.dtype)
    for r in range(M * M):
        other_indices = torch.cat([all_region_indices[:r], all_region_indices[r+1:]])
        feature_lookup[r] = pool.view(-1)[other_indices]

    # For each position, get its region and corresponding feature vector
    pos_x_indices = (pos[:, 0] / region_x_size).long().clamp(0, M - 1)
    pos_y_indices = (pos[:, 1] / region_y_size).long().clamp(0, M - 1)
    pos_region_indices = pos_x_indices * M + pos_y_indices

    features = feature_lookup[pos_region_indices]

    return pool, features
