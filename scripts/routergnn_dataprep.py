import torch
import torch_geometric
from torch_geometric.loader import DataLoader
from torch_geometric.utils._subgraph import k_hop_subgraph

import congestion_map
from local_congestion_feature import extract_windows

def compute_cmap(x, edge_index):
    '''
    Compute the summed congestion map used for global and local features
    '''
    # XVU3P Arch. constants (site grid: 169 columns x 300 rows)
    MAX_X = 168
    MAX_Y = 299

    pointwise = congestion_map.pointwise_congestion_map(x, edge_index, MAX_X, MAX_Y)
    rectangle = congestion_map.rectangle_congestion_map(x, edge_index, MAX_X, MAX_Y)
    return pointwise + rectangle

def compute_node_features(x, congestion_map, K):
    pos = x[:, :2]
    # extract windows with integer coords before normalizing
    f = extract_windows(torch.log1p(congestion_map), pos.type(torch.int32), K)
    # normalize position to (0, 1) for GNN input
    maxs = pos.max(dim=0).values.clamp(min=1)
    pos_norm = pos / maxs
    return torch.cat([pos_norm, f], dim=-1)

def subsample_graph(k_hop, x, edge, edge_index):
    '''
    Compute the subgraph reachable from edge in k hops
    '''
    if k_hop == None:
        return x, edge, edge_index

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

    subset_max_node = len(x)
    assert (new_edge >=0 ).all() and (new_edge <= subset_max_node).all(), "new_edge must be in range [0,{subset_max_node}], but got [{edge.min().item()},{edge.max.item()}]"

    return new_x, new_edge, new_edge_index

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

def convert_to_dataset(datalist, batch_size, shuffle, **kwargs):
    '''
    Pipeline of optimizations and transformations to apply to all graphs
    returns a DataLoader
    '''
    augment   = kwargs.get('augment', False)
    K         = kwargs.get('K', 5)
    k_hop     = kwargs.get('k_hop', None)
    aug_frac  = kwargs.get('aug_frac', 0.25)
    max_edges = kwargs.get('max_edges', 100)
    dataset = []
    for datapoint_idx, datapoint in enumerate(datalist):
        completion = str(int((datapoint_idx/len(datalist))*100))+'%'
        print(completion,"Converting",datapoint.graph,"to datapoint", end='\r', flush=True)
        x = datapoint.x
        edge_index = datapoint.edge_index

        # augment the dataset (use edges outside of u_edges)
        if augment:
            indices = torch.randperm(int(edge_index.shape[1]*aug_frac))
            edge = datapoint.edge_index[:,indices]
            y = datapoint.edge_weights[indices]
        else:
            edge = datapoint.edge_index[:,datapoint.base_edges]
            y = datapoint.edge_weights[datapoint.base_edges]

        # compute features once for the full graph
        cmap = compute_cmap(x, edge_index)
        x_feat = compute_node_features(x, cmap, K)

        # compute k-hop subgraph once around ALL target edges, then reuse
        # it for every chunk (avoids one graph traversal per chunk)
        if k_hop is not None:
            seed = torch.unique(edge)
            subset, edge_index_c, _, _ = k_hop_subgraph(
                node_idx=seed,
                num_hops=k_hop,
                edge_index=edge_index,
                relabel_nodes=True,
            )
            x_c = x_feat[subset]
            # build a lookup from original node index -> subgraph index
            orig_to_new = torch.full((edge_index.max().item() + 1,), -1,
                                     dtype=torch.long)
            orig_to_new[subset] = torch.arange(len(subset), dtype=torch.long)
        else:
            x_c = x_feat
            edge_index_c = edge_index
            orig_to_new = None

        # shuffle then split target edges into chunks of max_edges so that
        # all edges are used and large graphs produce multiple training examples
        perm = torch.randperm(y.shape[0])
        edge_chunks = edge[:, perm].split(max_edges, dim=1)
        y_chunks    = y[perm].split(max_edges)

        for edge_chunk, y_chunk in zip(edge_chunks, y_chunks):
            # remap target edge node indices into the subgraph's index space
            edge_c = orig_to_new[edge_chunk] if orig_to_new is not None else edge_chunk
            n = y_chunk.shape[0]
            weight = torch.full((n,), 1.0 / max(n, 1))
            d = GraphData(
                x=x_c,
                edge=edge_c.T,
                edge_index=edge_index_c,
                y=y_chunk,
                weight=weight,
            )
            dataset.append(d)
    print()
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

