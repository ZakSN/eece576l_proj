#!/usr/bin/env python3
import sys
import argparse
import numpy as np
import networkx as nx
from scipy.sparse import csr_array

def main():
    parser = argparse.ArgumentParser(description="Load a graph from an NPZ file.")
    parser.add_argument("graph_file", help="Path to the graph NPZ file.")
    parser.add_argument("--remove-weights", action="store_true", help="Remove weights from edges in u_edges.")
    args = parser.parse_args()

    with np.load(args.graph_file) as f:
        adj = csr_array(
            (f["adj_data"], f["adj_indices"], f["adj_indptr"]),
            shape=tuple(f["adj_shape"]),
        )
        node_features = f["node_features"]
        u_edges = f["u_edges"]

    G = nx.from_scipy_sparse_array(adj, create_using=nx.DiGraph)

    # Attach each node's feature vector as a node attribute.
    for i, features in enumerate(node_features):
        G.nodes[i]["features"] = features

    edges_removed = 0
    if args.remove_weights:
        for u, v in u_edges:
            if G.has_edge(u, v):
                G[u][v]['weight'] = 1
                edges_removed += 1

    print(f"Loaded graph with {G.number_of_nodes()} nodes "
          f"and {G.number_of_edges()} edges")

    if args.remove_weights:
        print(f"Removed weights from {edges_removed} edges")

    # Use G for further processing.
    return G

if __name__ == "__main__":
    G = main()
