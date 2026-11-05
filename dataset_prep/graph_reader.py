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
    parser.add_argument("--remove-nodes", action="store_true", help="Remove node placement features of nodes in u_nodes")
    args = parser.parse_args()

    with np.load(args.graph_file) as f:
        adj = csr_array(
            (f["adj_data"], f["adj_indices"], f["adj_indptr"]),
            shape=tuple(f["adj_shape"]),
        )
        node_features = f["node_features"]
        u_edges = f["u_edges"]
        u_nodes = f["u_nodes"]

    G = nx.from_scipy_sparse_array(adj, create_using=nx.DiGraph)

    # Attach each node's feature vector as a node attribute.
    nodes_removed = 0
    for i, features in enumerate(node_features):
        if (args.remove_nodes) and (i in u_nodes):
            G.nodes[i]["features"] = np.array([-1,-1])
            nodes_removed += 1
        else:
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
    if args.remove_nodes:
        print(f"Removed positions from {nodes_removed} nodes")

    # Use G for further processing.
    return G

if __name__ == "__main__":
    G = main()
