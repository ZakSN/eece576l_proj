import os
import torch
import torch_geometric
from torch_geometric.loader import DataLoader
from torch_geometric.utils._subgraph import k_hop_subgraph
from torch.utils.data import WeightedRandomSampler
from collections import Counter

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

# XVU3P vertical clock-region / IO discontinuities (absolute site-column coords).
# Each boundary gets its own binary feature so the model can learn a separate
# penalty weight per gap (gap sizes differ, so a count would lose information).
_DISC_BOUNDARIES = [7, 25, 54, 64, 95, 121, 156]

def compute_edge_attr(x, edge_index, cmap, coord_min_x=0.0):
    '''
    Compute per-edge features:
      - log1p(rectangle congestion sum) (1D)
      - Manhattan distance dx, dy (2D)
      - per-boundary crossing flags (7D) — one bit per XVU3P discontinuity
    Returns tensor of shape (E, 10).
    coord_min_x is the absolute x-offset subtracted during TGraph normalisation,
    needed to recover absolute column coordinates for the boundary checks.
    '''
    x_coords = x[:, :2]
    x_src = x_coords[edge_index[0]]
    x_trg = x_coords[edge_index[1]]

    rectangle_sums = torch.log1p(congestion_map.compute_rectangle_sums(cmap, x_src, x_trg))
    manhattan = torch.abs(x_trg - x_src)

    if _DISC_BOUNDARIES:
        xa = x_src[:, 0] + coord_min_x
        xb = x_trg[:, 0] + coord_min_x
        crossing_flags = torch.stack([
            ((xa <= b) & (xb > b)) | ((xb <= b) & (xa > b))
            for b in _DISC_BOUNDARIES
        ], dim=1).float()  # (E, len(_DISC_BOUNDARIES))
        return torch.cat([rectangle_sums, manhattan, crossing_flags], dim=-1)

    return torch.cat([rectangle_sums, manhattan], dim=-1)  # (E, 3)

def compute_node_features(x, congestion_map, K):
    # congestion windows
    if x.shape[1] > 2:
        f = extract_windows(congestion_map, x[:,:2].type(torch.int32), K)
    else:
        f = extract_windows(congestion_map, x.type(torch.int32), K)
    return torch.cat([x, f], dim=-1)

def subsample_graph(k_hop, x, edge, edge_index, edge_attr=None):
    '''
    Compute the subgraph reachable from edge in k hops
    '''
    if k_hop == None:
        return x, edge, edge_index, edge_attr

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

    # subsample edge attributes
    new_edge_attr = edge_attr[edge_mask] if edge_attr is not None else None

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

    return new_x, new_edge, new_edge_index, new_edge_attr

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
    augment  = kwargs.get('augment', False)
    K        = kwargs.get('K', 5)
    k_hop    = kwargs.get('k_hop', None)
    aug_frac = kwargs.get('aug_frac', 0.25)
    dataset  = []
    families = []   # parallel list: graph-family name per dataset entry
    for datapoint_idx, datapoint in enumerate(datalist):
        completion = str(int((datapoint_idx/len(datalist))*100))+'%'
        print(completion,"Converting",datapoint.graph,"to datapoint", end='\r', flush=True)
        if datapoint.u_edges.shape[0] == 0:
            continue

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

        coord_min_x = float(getattr(datapoint, 'coord_min', torch.zeros(2))[0])
        cmap = compute_cmap(x, edge_index)
        edge_attr = compute_edge_attr(x, edge_index, cmap, coord_min_x=coord_min_x)
        # Edge features for the target edges only (used in rho MLP).
        # Computed before node features are appended to x and before subsampling,
        # but coordinate values are unchanged by both so the result is identical.
        target_edge_attr = compute_edge_attr(x, edge, cmap, coord_min_x=coord_min_x)
        x = compute_node_features(x, cmap, K)

        # subsample the graph
        x, edge, edge_index, edge_attr = subsample_graph(k_hop,
                                                          x,
                                                          edge,
                                                          edge_index,
                                                          edge_attr)

        # Per-graph target normalisation so edge weights are comparable across
        # graph families (vortex delays are ~3-5x larger than small benchmarks).
        # Statistics are derived from labelled (non-base) edges to avoid leaking
        # ground-truth target information into the normalisation parameters.
        labelled_w = datapoint.edge_weights[datapoint.other_edges]
        y_mean = labelled_w.mean()
        y_std  = labelled_w.std().nan_to_num(nan=1.0).clamp(min=1e-3)
        y_norm = (y - y_mean) / y_std
        # Expand scalars to per-edge tensors so DataLoader can batch them.
        y_mean_e = torch.full((y.shape[0],), y_mean.item())
        y_std_e  = torch.full((y.shape[0],), y_std.item())

        d = GraphData(
            x=x,
            edge=edge.T,
            edge_index=edge_index,
            edge_attr=edge_attr,
            target_edge_attr=target_edge_attr,
            y=y_norm,
            y_raw=y,
            y_mean=y_mean_e,
            y_std=y_std_e,
        )
        dataset.append(d)
        # Family = alphabetic prefix before the first digit, e.g. 'zipcpu', 'vortex'
        stem   = os.path.splitext(os.path.basename(datapoint.graph))[0]
        family = stem.split('_')[0]
        families.append(family)

    print()

    if shuffle:
        # Weighted sampler: every family contributes equally regardless of
        # how many files it has.  Weight = 1 / (# graphs in this family).
        family_counts = Counter(families)
        weights = torch.tensor(
            [1.0 / family_counts[f] for f in families], dtype=torch.float
        )
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset),
                                        replacement=True)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    else:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)

