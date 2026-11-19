import tgraph
import numpy as np

import torch
import torch_geometric
from torch_geometric.loader import DataLoader
from torch_geometric.utils._subgraph import k_hop_subgraph

import congestion_map
from add_physical_edges import add_physical_edges
from local_congestion_feature import extract_windows

def compute_edge_attr(x, edge_index, write_image=False):
    '''
    Compute edge attributes
    '''
    # XVU3P Arch. constants
    MAX_X = 168
    MAX_Y = 299

    edge_attr = []

    pointwise = congestion_map.pointwise_congestion_map(x, edge_index, MAX_X, MAX_Y)
    if write_image:
        congestion_map.save_congestion_map(pointwise, 'pointwise.png')

    rectangle = congestion_map.rectangle_congestion_map(x, edge_index, MAX_X, MAX_Y)
    if write_image:
        congestion_map.save_congestion_map(rectangle, 'rectangle.png')

    summed = pointwise + rectangle
    if write_image:
        congestion_map.save_congestion_map(summed, 'summed.png')

    if x.shape[1] > 2:
        x_src = x[:,:2][edge_index[0]]
        x_trg = x[:,:2][edge_index[1]]
    else:
        x_src = x[edge_index[0]]
        x_trg = x[edge_index[1]]

    rectangle_sums = congestion_map.compute_rectangle_sums(summed, x_src, x_trg)

    edge_attr.append(rectangle_sums)

    manhattan = torch.abs(x_trg - x_src) # horizontal and vertical distance
    edge_attr.append(manhattan)

    # horizontal discontinuities from XCVU3P
    io = torch.tensor([35,71])
    uram = torch.tensor([25,42,61,78])

    left = torch.min(x_src[:, 0], x_trg[:, 0])
    right = torch.max(x_src[:, 0], x_trg[:, 0])

    discont_vals = torch.cat([io,uram])

    cond = (discont_vals.unsqueeze(0) > left.unsqueeze(1)) & \
           (discont_vals.unsqueeze(0) < right.unsqueeze(1))

    count = cond.sum(dim=1, keepdim=True)

    edge_attr.append(cond)

    return torch.cat(edge_attr, dim=-1), summed

def compute_node_features(x, congestion_map):
    # congestion windows
    K = 5
    if x.shape[1] > 2:
        f = extract_windows(congestion_map, x[:,:2].type(torch.int32), K)
    else:
        f = extract_windows(congestion_map, x.type(torch.int32), K)
    return torch.cat([x, f], dim=-1)
    '''
    # type_code to one_hot
    if x.shape[1] > 2:
        return torch.cat([x[:,:2],torch.nn.functional.one_hot(x[:,2].to(torch.int64),num_classes=5)],dim=-1)
    else:
        return x
    '''


def subsample_graph(k_hop, x, edge, edge_attr, edge_index):
    '''
    Compute the subgraph reachable from edge in k hops
    '''
    if k_hop == None:
        return x, edge, edge_attr, edge_index

    # Nodes to expand from
    seed = torch.unique(edge.flatten())

    # subsample the graph
    subset, new_edge_index, mapping, edge_mask = k_hop_subgraph(
        node_idx=seed,
        num_hops=k_hop,
        edge_index=edge_index,
        relabel_nodes=True
    )

    # subsample nodes
    new_x = x[subset]

    # use the node mapping transform node labels in edges
    # XXX: probably not the best way to write this...
    src_list = []
    trg_list = []
    for e in edge.split(1, dim=1):
        new_src = mapping[(seed == e[0]).nonzero().squeeze().item()]
        new_trg = mapping[(seed == e[1]).nonzero().squeeze().item()]
        src_list.append(new_src)
        trg_list.append(new_trg)
    new_src = torch.stack(src_list)
    new_trg = torch.stack(trg_list)
    new_edge = torch.stack([new_src, new_trg],dim=0)

    new_edge_attr = edge_attr[edge_mask]

    subset_max_node = len(x)
    assert (new_edge >=0 ).all() and (new_edge <= subset_max_node).all(), "new_edge must be in range [0,{subset_max_node}], but got [{edge.min().item()},{edge.max.item()}]"

    return new_x, new_edge, new_edge_attr, new_edge_index

def add_physical_edges_w(x, edge_index, edge, horizon):
    '''
    Add edges between seed nodes and physicall adjacent, but eletrically unconnected
    nodes
    '''

    if x.shape[1] > 2:
        x = x[:,:2]

    seed = torch.unique(edge.flatten())

    return add_physical_edges(x, edge_index, seed, horizon)

class GraphData(torch_geometric.data.Data):
    """
    Data object whose 'edge' attribute (target edges, one row per target edge,
    shape (E,2)) holds node indices. PyG's DataLoader only auto-increments
    attributes whose name contains 'index' (e.g. edge_index) when batching;
    plain 'edge' is concatenated without any per-graph offset, so target edges
    of every graph after the first in a batch would remain local indices and
    index into the wrong graph's node embeddings. __inc__ overrides the
    increment for 'edge' so it is offset by num_nodes per graph, like edge_index.
    """
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'edge':
            num_nodes = self.num_nodes
            if num_nodes is None:
                raise RuntimeError("Cannot resolve num_nodes for 'edge'")
            return num_nodes
        return super().__inc__(key, value, *args, **kwargs)


def convert_to_dataset(datalist, batch_size, shuffle, augment, k_hop, aug_frac=0.25):
    '''
    Pipeline of optimizations and transformations to apply to all graphs
    returns a DataLoader
    '''
    dataset = []
    for datapoint_idx, datapoint in enumerate(datalist):
        completion = str(int((datapoint_idx/len(datalist))*100))+'%'
        print(completion,"Converting",datapoint.graph,"to datapoint", end='\r', flush=True)
        x = datapoint.x
        edge_index = datapoint.edge_index
        edge_attr = torch.empty(datapoint.edge_weights.shape)

        # augment the dataset (use edges outside of u_edges)
        if augment:
            indices = torch.randperm(int(edge_index.shape[1]*aug_frac))
            edge = datapoint.edge_index[:,indices]
            y = datapoint.edge_weights[indices]
        else:
            edge = datapoint.edge_index[:,datapoint.base_edges]
            y = datapoint.edge_weights[datapoint.base_edges]

        # add connections:
        #edge_index = add_physical_edges_w(x, edge_index, edge, k_hop)

        edge_attr, cmap = compute_edge_attr(x, edge_index, write_image=False)
        x = compute_node_features(x, cmap)

        # subsample the graph
        x, edge, edge_attr, edge_index = subsample_graph(k_hop,
                                                         x,
                                                         edge,
                                                         edge_attr,
                                                         edge_index
                                                        )

        #d = torch_geometric.data.Data(
        d = GraphData(
            x=x,
            edge=edge.T,
            edge_attr=edge_attr,
            edge_index=edge_index,
            y=y
        )
        dataset.append(d)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def main(graphs, train=0.8, validate=0.1, test=0.1, augment=False, k_hop=None):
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

    batch_size = int(len(train_list)/3)
    print("Batch Size:",batch_size)

    train_set = convert_to_dataset(train_list, batch_size, True, augment, k_hop)
    val_set   = convert_to_dataset(val_list, len(val_list), False, augment, k_hop)
    test_set = convert_to_dataset(test_list, len(test_list), False, augment, k_hop)

    edge_count = lambda dataset: sum([len(y.y) for y in dataset])
    print()
    print("Training Graphs:  ",len(train_set.dataset),"Edges",edge_count(train_set))
    print("Validation Graphs:",len(val_set.dataset),"Edges",edge_count(val_set))
    print("Test Graphs:      ",len(test_set.dataset),"Edges",edge_count(test_set))

    return train_set, val_set, test_set

if __name__ == "__main__":
    graphs = tgraph.main(print_histo=False)
    main(graphs, augment=False)
