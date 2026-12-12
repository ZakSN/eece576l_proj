import numpy as np
import torch
import torch_geometric
import os
import argparse

class TGraph:
    def __init__(self, graph):
        print(f"\rLoading Graph From {graph}", end='', flush=True)
        self.load_graph(graph)
        self.graph = graph

    def load_graph(self, graph):
        graph = os.path.abspath(graph)

        with np.load(graph) as f:
            # csr_array adjacency matrix components
            self.adj_data = f["adj_data"]
            self.adj_indx = f["adj_indices"]
            self.adj_iptr = f["adj_indptr"]
            self.adj_shape=tuple(f["adj_shape"])

            # node features
            self.x = torch.as_tensor(f["node_features"], dtype=torch.float32)

            # unlabelled edges
            self.u_edges = torch.as_tensor(f["u_edges"], dtype=torch.long).reshape(-1, 2)

            # unlabelled nodes
            self.u_nodes = torch.as_tensor(f["u_nodes"], dtype=torch.long)

        # reformat from csr_array adj mat to edge list
        sources = np.repeat(np.arange(self.adj_shape[0]), np.diff(self.adj_iptr))
        self.edge_index = torch.tensor(np.stack((sources, self.adj_indx)), dtype=torch.long)
        self.edge_weights = torch.tensor(self.adj_data, dtype=torch.float)

        if self.u_edges.shape[0] == 0:
            print("\t Warning:",os.path.basename(graph),"has no u_edges")
        if self.edge_index.shape[1] == 0:
            print("\t Critical:",os.path.basename(graph),"has no edge_index. Bailing out.")
            return
        self.base_edges, self.other_edges = self.get_edge_indices()
        if self.other_edges.shape[0] == self.edge_index.shape[1]:
            print("\t",os.path.basename(graph)," may be a Base Compile with no unlabelled elements")
            self.u_nodes = torch.zeros(0, dtype=torch.long)
            self.u_edges = torch.zeros((0, 2), dtype=torch.long)
        else:
            assert self.base_edges.shape[0] == self.u_edges.shape[0]

        # Column layout: [site_x, site_y, site_type_hash]
        # Normalise coordinates by subtracting per-axis min; normalise the
        # type hash (int16, range 0-32766) to [0, 1].
        # coord_min is derived from placed nodes only to avoid leaking true
        # coordinates of unplaced nodes into the edge boundary-crossing features.
        coords = self.x[:, :2]
        placed_mask = torch.ones(coords.shape[0], dtype=torch.bool)
        if self.u_nodes.shape[0] > 0:
            placed_mask[self.u_nodes] = False
        placed_coords = coords[placed_mask] if placed_mask.any() else coords
        mins = placed_coords.min(dim=0).values
        self.coord_min = mins          # absolute (x, y) of the graph's origin, for dataprep
        type_hash = self.x[:, 2:3] / 32767.0
        self.x = torch.cat([coords - mins, type_hash], dim=1)  # (N, 3)

    def get_edge_indices(self):
        # The dataset stores u_edges as a list of (a -> b) edges
        # A more useful format is just the indices of the edge in the edge_index
        # u_edges is a subset of edge_index, so edge_index.max() is always sufficient.
        # Avoids OverflowError from garbage floats in the empty-u_edges fallback.
        max_node = int(self.edge_index.max())
        ei = self.edge_index  # already torch.long from load_graph
        ue = torch.as_tensor(self.u_edges, dtype=torch.long)
        keys_edge_list = ei[0] * (max_node + 1) + ei[1]
        keys_target = ue[:, 0] * (max_node + 1) + ue[:, 1]
        mask = np.isin(keys_edge_list, keys_target)
        indices = np.where(mask)[0]

        E = int(self.edge_index.shape[1])
        all_edges = torch.arange(E)

        base_edges = torch.as_tensor(indices, dtype=torch.long)
        other_edges  = all_edges[~torch.isin(all_edges, base_edges)]

        return base_edges, other_edges

    # mapping of site X co-ord to Tile Y co-ord
    # extracted from Vivado/XCVU3P Y0
    # possibly varies with Y, but we'll assume this is good enough for now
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

    def sitetotile(self, tensor, type_code):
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
        result = tensor.clone()
        mask = result[:, 2] != type_code
        x_coords = result[:, 0].long()
        lookup_tensor = torch.zeros(169)  # Max X value we see is 168
        for x, y in self.lookup_table.items():
            lookup_tensor[x] = y
        lookup_tensor = lookup_tensor.to(tensor.device)
        result[mask, 0] = lookup_tensor[x_coords[mask]]

        return result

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

def main(print_histo=True):
    parser = argparse.ArgumentParser(description="Read entire dataset's worth of npz files, and report some statistics (does not build graph in memory)")
    parser.add_argument("graph_files", type=str, nargs='+', help="Path to the graph NPZ files")
    args = parser.parse_args()

    graphs = []
    base_edges = []
    other_edges = []
    for gf in args.graph_files:
        T = TGraph(gf)
        if T.edge_index.shape[1] > 0:
            graphs.append(T)
            base_edges.append(T.edge_weights[T.base_edges])
            other_edges.append(T.edge_weights[T.other_edges])
    if print_histo:
        base_edges = torch.cat(base_edges, dim=-1)
        other_edges = torch.cat(other_edges, dim=-1)
        print("Distribution of Unlabelled edge weights")
        print_ascii_histogram(base_edges)
        # Printing distrib of labelled edge weights is pretty slow
        #print("Distribution of Labelled edge weights")
        #print_ascii_histogram(other_edges)

    return graphs

if __name__ == "__main__":
    main()
