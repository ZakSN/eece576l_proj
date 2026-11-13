import torch

# Lookup table mapping input X values to output X values
# Lines with "(no site)" are mapped to 0
lookup_table = {
    0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4,
    8: 0,  # (no site) -> 0
    9: 5, 10: 6, 11: 7, 12: 8, 13: 9, 14: 9, 15: 10, 16: 11,
    17: 12, 18: 12, 19: 0,  # (no site) -> 0
    20: 13, 21: 14, 22: 15, 23: 23, 24: 16, 25: 17, 26: 17, 27: 18,
    28: 18, 29: 19, 30: 20, 31: 21, 32: 21, 33: 0,  # (no site) -> 0
    34: 22, 35: 23, 36: 24, 37: 24, 38: 25, 39: 26, 40: 27, 41: 27,
    42: 28, 43: 29, 44: 29, 45: 30, 46: 30, 47: 0,  # (no site) -> 0
    48: 31, 49: 32, 50: 33, 51: 34, 52: 34, 53: 35, 54: 35, 55: 36,
    56: 37, 57: 37, 58: 38, 59: 39, 60: 40, 61: 40, 62: 0,  # (no site) -> 0
    63: 41, 64: 42, 65: 43, 66: 44, 67: 44, 68: 45, 69: 45, 70: 46,
    71: 46, 72: 47, 73: 47, 74: 48, 75: 48, 76: 49, 77: 49, 78: 0,  # (no site) -> 0
    79: 50, 80: 51, 81: 52, 82: 52, 83: 53, 84: 54, 85: 54, 86: 55,
    87: 56, 88: 57, 89: 57, 90: 0,  # (no site) -> 0
    91: 58, 92: 59, 93: 60, 94: 60, 95: 61, 96: 62, 97: 63, 98: 63,
    99: 64, 100: 65, 101: 65, 102: 66, 103: 66, 104: 0,  # (no site) -> 0
    105: 67, 106: 68, 107: 69, 108: 70, 109: 70, 110: 71, 111: 71, 112: 72,
    113: 73, 114: 73, 115: 74, 116: 75, 117: 76, 118: 76, 119: 0,  # (no site) -> 0
    120: 77, 121: 78, 122: 79, 123: 80, 124: 80, 125: 81, 126: 81, 127: 82,
    128: 82, 129: 83, 130: 83, 131: 84, 132: 84, 133: 85, 134: 85, 135: 0,  # (no site) -> 0
    136: 86, 137: 87, 138: 88, 139: 88, 140: 89, 141: 90, 142: 91, 143: 91,
    144: 92, 145: 92, 146: 93, 147: 93, 148: 94, 149: 94, 150: 0,  # (no site) -> 0
    151: 95, 152: 96, 153: 97, 154: 97, 155: 98, 156: 99, 157: 100, 158: 101,
    159: 101, 160: 102, 161: 0,  # (no site) -> 0
    162: 103, 163: 104, 164: 104, 165: 105, 166: 106, 167: 106, 168: 107
}

def sitetotile(tensor: torch.Tensor, type_code: int) -> torch.Tensor:
    """
    Transform tensor elements based on lookup table.
    
    Args:
        tensor: Input tensor of shape [N, 3] where first two columns are X,Y coords
                and third column is type code
        type_code: Integer type code to check against third column
    
    Returns:
        Tensor of same shape where elements with T != type_code have their X
        coordinate transformed via lookup table
    """
    # Make a copy to avoid modifying the original
    result = tensor.clone()
    
    # Find elements where type code doesn't match
    mask = result[:, 2] != type_code
    
    # Apply lookup table transformation to X coordinates where mask is True
    x_coords = result[:, 0].long()
    
    # Vectorized lookup using torch.Tensor.apply_ or direct indexing
    # Create a tensor of X values and look them up
    lookup_tensor = torch.zeros(169)  # Max X value we see is 168
    for x, y in lookup_table.items():
        lookup_tensor[x] = y
    
    # Move lookup tensor to same device as input
    lookup_tensor = lookup_tensor.to(tensor.device)
    
    # Apply lookup for masked elements
    result[mask, 0] = lookup_tensor[x_coords[mask]]
    
    return result
