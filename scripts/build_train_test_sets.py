import tgraph
import numpy as np

import torch

def main(graphs, convert_to_dataset, train=0.8, validate=0.1, **kwargs):
    test = 1.0 - (train + validate)
    if test <= 0.0:
        raise ValueError(f"Bad Split: {train} + {validate} + {test} = 1.0")

    # Remove graphs with no base edges
    # TODO: could be used if augment is set to True
    cleaned = []
    for g in graphs:
        if len(g.base_edges) > 1:
            cleaned.append(g)
    graphs = cleaned

    n = len(graphs)
    indices = np.arange(n)
    np.random.shuffle(indices)

    train_end = int(n * train)
    val_end = int(n * (train + validate))

    train_list = [graphs[i] for i in indices[:train_end]]
    val_list   = [graphs[i] for i in indices[train_end:val_end]]
    test_list  = [graphs[i] for i in indices[val_end:]]

    batch_size = int(len(train_list)/3)
    print("Batch Size:",batch_size)

    train_set = convert_to_dataset(train_list, batch_size, True, **kwargs)
    val_set   = convert_to_dataset(val_list, len(val_list), False, **kwargs)
    test_set = convert_to_dataset(test_list, len(test_list), False, **kwargs)

    def dataset_stats(d):
        edge_count = lambda dataset: sum([len(y.edge_index[0,:]) for y in dataset])
        node_count = lambda dataset: sum([torch.unique(y.edge_index).numel() for y in dataset])
        return "| Edges "+str(edge_count(d))+" | Nodes "+str(node_count(d))
    print()
    print("Training Graphs:  ",len(train_set.dataset),dataset_stats(train_set))
    print("Validation Graphs:",len(val_set.dataset),dataset_stats(val_set))
    print("Test Graphs:      ",len(test_set.dataset),dataset_stats(test_set))

    return train_set, val_set, test_set
