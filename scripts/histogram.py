import torch

def print_ascii_histogram(tensor: torch.Tensor, num_bins: int = 20, bar_width: int = 50):
    """
    Print an ASCII histogram of a [E,1] tensor.
    
    Args:
        tensor: PyTorch tensor of shape [E,1]
        num_bins: Number of histogram bins
        bar_width: Maximum width of histogram bars in characters
    """
    # Ensure tensor is 2D [E,1]
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(1)
    elif tensor.dim() > 2 or tensor.shape[1] != 1:
        raise ValueError(f"Expected tensor of shape [E,1], got {tensor.shape}")
    
    # Flatten and convert to numpy-like operations using torch
    data = tensor.flatten()
    
    if data.numel() == 0:
        print("Empty tensor")
        return
    
    # Compute histogram using torch
    min_val = data.min().item()
    max_val = data.max().item()
    
    if min_val == max_val:
        # All values are the same
        print(f"All values are {min_val}")
        print(f"Count: {data.numel()}")
        return
    
    # Create bins
    bin_edges = torch.linspace(min_val, max_val, num_bins + 1)
    bin_width = bin_edges[1] - bin_edges[0]
    
    # Compute bin indices for each value
    bin_indices = ((data - min_val) / bin_width).long().clamp(0, num_bins - 1)
    
    # Count values in each bin (vectorized)
    hist = torch.zeros(num_bins, dtype=torch.long)
    for idx in bin_indices:
        hist[idx] += 1
    
    # Find max count for scaling
    max_count = hist.max().item()
    
    # Print histogram
    print(f"Histogram (n={data.numel()}, bins={num_bins})")
    print(f"Range: [{min_val:.4f}, {max_val:.4f}]")
    print("-" * 60)
    
    for i in range(num_bins):
        bin_start = bin_edges[i].item()
        bin_end = bin_edges[i + 1].item()
        count = hist[i].item()
        
        # Scale bar width
        if max_count > 0:
            bar_len = int((count / max_count) * bar_width)
        else:
            bar_len = 0
        
        bar = "█" * bar_len
        print(f"{bin_start:8.4f} - {bin_end:8.4f} | {bar} ({count})")
    
    print("-" * 60)


# Example usage
if __name__ == "__main__":
    # Test with sample data
    torch.manual_seed(42)
    test_tensor = torch.randn(1000, 1)
    print_ascii_histogram(test_tensor)
    
    print("\n" + "="*60 + "\n")
    
    # Test with uniform data
    test_tensor2 = torch.rand(500, 1)
    print_ascii_histogram(test_tensor2, num_bins=10)
