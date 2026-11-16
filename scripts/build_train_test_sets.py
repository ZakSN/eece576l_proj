import tgraph
import numpy as np

import torch_geometric
from torch_geometric.loader import DataLoader

def convert_to_dataset(datalist, batch_size, shuffle, augment):
    dataset = []
    for datapoint in datalist:
        x = datapoint.x
        edge_index = datapoint.edge_index
        edge_attr = None
        if augment:
            edge = datapoint.edge_index
            y = datapoint.edge_weights
        else:
            edge = datapoint.u_edges.T
            y = datapoint.edge_weights[datapoint.base_edges]
        d = torch_geometric.data.Data(
            x=x,
            edge=edge.T,
            edge_attr=edge_attr,
            edge_index=edge_index,
            y=y
        )
        dataset.append(d)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def main(graphs, train=0.8, validate=0.1, test=0.1, augment=False):
    full = train + validate + test
    if full != 1.0:
        raise ValueError(f"Bad Split: {train} + {validate} + {test} = {full}")
   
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

    train_set = convert_to_dataset(train_list, 50, True, augment)
    val_set   = convert_to_dataset(val_list, len(val_list), False, augment)
    test_set = convert_to_dataset(test_list, len(test_list), False, augment)

    edge_count = lambda dataset: sum([len(y.y) for y in dataset])
    print("Training Graphs:  ",len(train_set.dataset),"Edges",edge_count(train_set))
    print("Validation Graphs:",len(val_set.dataset),"Edges",edge_count(val_set))
    print("Test Graphs:      ",len(test_set.dataset),"Edges",edge_count(test_set))

    return train_set, val_set, test_set

if __name__ == "__main__":
    graphs = tgraph.main(print_histo=False)
    main(graphs, augment=False)
