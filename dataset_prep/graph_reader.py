#!/usr/bin/env python3
import sys
import numpy as np
import networkx as nx
from scipy.sparse import csr_array

def main():
    if len(sys.argv) != 2:
        sys.exit(f"Usage: {sys.argv[0]} <graph.npz>")

    with np.load(sys.argv[1]) as f:
        adj = csr_array(
            (f["adj_data"], f["adj_indices"], f["adj_indptr"]),
            shape=tuple(f["adj_shape"]),
        )
        node_features = f["node_features"]

    G = nx.from_scipy_sparse_array(adj, create_using=nx.DiGraph)

    # Attach each node's feature vector as a node attribute.
    for i, features in enumerate(node_features):
        G.nodes[i]["features"] = features

    print(f"Loaded graph with {G.number_of_nodes()} nodes "
          f"and {G.number_of_edges()} edges")

    # Use G for further processing.
    return G

if __name__ == "__main__":
    G = main()
