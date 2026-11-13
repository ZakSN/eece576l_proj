import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
from torch_geometric.utils._subgraph import k_hop_subgraph
import os
from global_congestion_feature import compute_global_congestion_features_fast
from local_congestion_feature import extract_windows
from congestion_map import compute_congestion_map
from sitetotile import sitetotile

class TGraph:
    '''
    Class to represent a timing graph

    loads it from a file and transforms it into an edge list representation
    '''
    def __init__(self, graph):
        self.graph = os.path.abspath(graph)
        self.load_graph()

    def load_graph(self):
        graph = self.graph
        with np.load(graph) as f:
            # csr_array adjacency matrix components
            self.adj_data = f["adj_data"]
            self.adj_indx = f["adj_indices"]
            self.adj_iptr = f["adj_indptr"]
            self.adj_shape=tuple(f["adj_shape"])

            # node features
            self.x = torch.tensor(f["node_features"], dtype=torch.float32)

            # unlabelled edges
            self.u_edges = f["u_edges"]

            # unlabelled nodes
            self.u_nodes = f["u_nodes"]

        # reformat from csr_array adj mat to edge list
        sources = np.repeat(np.arange(self.adj_shape[0]), np.diff(self.adj_iptr))
        self.edge_index = torch.tensor(np.stack((sources, self.adj_indx)), dtype=torch.long)
        self.edge_weights = torch.tensor(self.adj_data, dtype=torch.float)

def build_placement_examples(tgraph, augmentation_number=0):
    '''
    Turn a tgraph into one or more placement examples

    Returns:
    - a list of [agumentation_number] placement examples
    - the base placement example
    '''

    # XXX: all Data objects returned by this function should share
    # 1. edge_list
    # 2. true node labels
    # is this the case??

    # In the augmented examples how many nodes should be de-labelled?
    # XXX: for now we set it to equal the base example
    # XXX: should u_nodes in the augmented examples be clustered somehow?
    augment_u_node = tgraph.u_node.shape[0]

    max_node = tgraph.x.shape[0]

    # Convert u_nodes to a set for fast lookup
    u_set = set(tgraph.u_nodes)

    # Identify valid (non-u) nodes
    valid_nodes = [i for i in range(max_node) if i not in u_set]
    n_valid = len(valid_nodes)

    if n_valid < augmentation_number * augment_u_node:
        raise ValueError(f"Not enough nodes to support desired augmentation: need {augmentation_number * augment_u_node}, but only {n_valid} available.")

    # Shuffle valid nodes once
    rng = np.random.default_rng()
    rng.shuffle(valid_nodes)

    # Split into augmentation_number disjoint chunks of size augment_u_node
    selected = []
    for i in range(augmentation_number):
        start = i * augment_u_node
        end = start + augment_u_node
        augment_nodes = valid_nodes[start:end]
        selected.append(torch.tensor(augment_nodes, dtype=torch.long))

    def build_data_obj(node_mask):
        x_i = tgraph.x.clone()
        x_i[selected[i]] = torch.full((1, 2), fill_value=-1, dtype=trgraph.x.dtype, device=tgraph.x.device)
        d = torch_geometric.data.Data(
            x=x_i,
            edge_index=tgraph.edge_index,
            node_mask=node_mask,
            y=tgraph.x
        )
        return d

    augmentation_list = []
    for i in range(augmentation_number):
        d = build_data_obj(selected[i])
        augmentation_list.append(d)

    base = build_data_obj(tgraph.u_nodes)

    return augmentation_list, base

def build_routing_examples(tgraph, aug_mult=10, train_val_split=0.9, k_hop=None, subsample_test=False):
    '''
    Turn a tgraph into routing (wirelength) examples

    Returns:
    - a routing example with augmentation_number edge <-> wl pairs
    - a routing example with all of the edge <-> wl pairs described in u_nodes
    '''
    print("Building Routing Example From",tgraph.graph)
    if len(tgraph.u_edges) <= 1:
        #XXX some graphs have no u_edges, skip for now
        return None, None, None

    pos_fix_x = sitetotile(tgraph.x, 3)
    pooled_x, congestion_map = congestion_pooling(pos_fix_x[:,:2], tgraph.edge_index)
    pooled_x = torch.cat([pooled_x, pos_fix_x[:,2:]], dim=-1)

    # figure out the indices of the u_edges
    # Qwen Code...
    max_node = int(max(tgraph.edge_index.max(), tgraph.u_edges.max()))
    keys_edge_list = tgraph.edge_index[0] * (max_node + 1) + tgraph.edge_index[1]
    keys_target = tgraph.u_edges[:, 0] * (max_node + 1) + tgraph.u_edges[:, 1]

    mask = np.isin(keys_edge_list, keys_target)
    indices = np.where(mask)[0]


    E = int(tgraph.edge_index.shape[1])
    all_edges = torch.arange(E)

    base_edges = torch.as_tensor(indices, dtype=torch.long)
    other_edges  = all_edges[~torch.isin(all_edges, base_edges)]

    #global_congestion_map = compute_congestion_map(tgraph.x, tgraph.edge_index, 168, 299, write_image=False)

    x_src = pos_fix_x[:,:2][tgraph.edge_index[0]]
    x_trg = pos_fix_x[:,:2][tgraph.edge_index[1]]
    d_st = torch.linalg.norm(x_src - x_trg, dim=1, keepdim=True)

    m_st = torch.abs(x_trg - x_src)#.sum(1).unsqueeze(1)

    w_st = tgraph.edge_weights.clone()
    w_st[base_edges] = -1
    w_st = w_st.unsqueeze(1)

    p_st = torch.ones(w_st.shape)
    p_st[base_edges] = 0

    c_st = compute_rectangle_sums(congestion_map, x_src, x_trg)

    d_st = torch.cat([m_st, c_st], dim=-1)

    def build_data_obj(ei, k_hop=None):
        edges = tgraph.edge_index[:,ei]
        if k_hop != None:
            edge_index, x, edges, edge_attr = compute_k_hop_subgraph_from_edges(
                                       k_hop,
                                       pooled_x,
                                       tgraph.edge_index,
                                       edges,
                                       d_st)
        else:
            x = pooled_x
            edge_index = tgraph.edge_index
            edge_attr = d_st
        d = torch_geometric.data.Data(
            x=x,
            edge=edges.T,
            edge_attr=edge_attr,
            edge_index=edge_index,
            y=tgraph.edge_weights[ei]
        )
        return d

    r_other_edges = other_edges[torch.randperm(len(other_edges))]
    if len(base_edges)*aug_mult < len(r_other_edges):
        r_other_edges = r_other_edges[:len(base_edges)*aug_mult]

    training_num = int(len(r_other_edges)*train_val_split)

    r_train_edges = r_other_edges[:training_num]
    r_validate_edges = r_other_edges[training_num:]

    train    = build_data_obj(r_train_edges, k_hop=k_hop)
    validate = build_data_obj(r_validate_edges, k_hop=k_hop)
    if not subsample_test:
        test = build_data_obj(base_edges)
    else:
        test = build_data_obj(base_edges, k_hop=k_hop)

    return train, validate, test

def compute_k_hop_subgraph_from_edges(k_hop, x, edge_index, edges, edge_attrs):
    '''
    For the graph described by edge_index, compute the subgraph reachable in k
    hops from the nodes in the list edges.

    Returns:
    - edge_index of subgraph with relabelled nodes
    - subset of node features associated with subgraph
    - list of edges with new node labels
    -
    '''
    # the seed nodes are all of the unique nodes in edges
    seed = torch.unique(edges.flatten())

    # PyG builtin to compute k_hop_subgraph
    subset, new_edge_index, mapping, edge_mask = k_hop_subgraph(
        node_idx=seed,
        num_hops=k_hop,
        edge_index=edge_index,
        relabel_nodes=True
    )
    # Subsample node features
    new_x = x[subset]

    # use the node mapping transform node labels in edges
    # XXX: probably not the best way to write this...
    src_list = []
    trg_list = []
    for e in edges.split(1, dim=1):
        new_src = mapping[(seed == e[0]).nonzero().squeeze().item()]
        new_trg = mapping[(seed == e[1]).nonzero().squeeze().item()]
        src_list.append(new_src)
        trg_list.append(new_trg)
    new_src = torch.stack(src_list)
    new_trg = torch.stack(trg_list)
    new_edges = torch.stack([new_src, new_trg],dim=0)

    new_edge_attrs = edge_attrs[edge_mask]

    subset_max_node = len(x)
    assert (new_edges >=0 ).all() and (new_edges <= subset_max_node).all(), "new_edges must be in range [0,{subset_max_node}], but got [{edges.min().item()},{edges.max.item()}]"

    return new_edge_index, new_x, new_edges, new_edge_attrs

def congestion_pooling(x, edge_index):
    MAX_X = 168
    MAX_Y = 299
    pos = x.int()
    maxs = pos.max(dim=0).values
    assert maxs[0] >= 0 and maxs[0] <= MAX_X, f"node X outside of xcvu3p range: {maxs[0]}"
    assert maxs[1] >= 0 and maxs[1] <= MAX_Y, f"node Y outside of xcvu3p range: {maxs[1]}"

    # normalize pos to (0,0)
    mins = pos.min(dim=0).values
    pos = pos - mins

    # build congestion_map
    # congestion_map[x,y] = sum{deg(N_i)} forall nodes N_i with position feature (x,y)
    '''
    linear_idx = pos[:, 0] * MAX_Y + pos[:, 1]
    counts = torch.bincount(linear_idx, minlength=MAX_X * MAX_Y)
    congestion_map = counts.view(MAX_X, MAX_Y)
    '''

    # get node degrees:
    num_nodes = x.shape[0] #edge_index.max().item() + 1
    node_degrees = torch.bincount(edge_index.view(-1), minlength=num_nodes)

    # weighted count
    linear_idx = pos[:, 0] * MAX_Y + pos[:, 1]
    counts = torch.bincount(linear_idx, weights=node_degrees, minlength=MAX_X * MAX_Y)
    congestion_map = counts.view(MAX_X, MAX_Y).to(dtype=x.dtype)

    congestion_map += compute_congestion_map(pos, edge_index, MAX_X, MAX_Y, write_image=True)
    congestion_map = torch.exp(0.001*congestion_map)
    '''
    # global features:
    pool, g_features = compute_global_congestion_features_fast(
        congestion_map,
        pos,
        M=3,
        #write_image=True
    )
    print(pool)
    print(g_features.shape)
    print(pos[75,:], g_features[75,:])
    print(pos[1038,:], g_features[1038,:])
    exit()
    '''
    # sum pooling w/o downsample:
    '''
    K = 3
    pad = K // 3
    kernel = torch.ones(1,1,K,K, dtype=congestion_map.dtype)
    pooled = F.conv2d(congestion_map.unsqueeze(0).unsqueeze(0), kernel, padding=pad)[0,0]

    congestion_values = pooled[pos[:, 0], pos[:, 1]]
    x = torch.cat([x, congestion_values.unsqueeze(1)], dim=1)  # reassign
    '''

    '''
    features = []
    kernel_sizes = [3,5]
    for K in kernel_sizes:
        pad = K // 2
        kernel = torch.ones(1, 1, K, K,
                            dtype=congestion_map.dtype,
                            device=congestion_map.device)
        pooled = F.conv2d(congestion_map.unsqueeze(0).unsqueeze(0),
                          kernel, padding=pad)[0, 0]
        features.append((pooled[pos[:, 0], pos[:, 1]]).unsqueeze(0).T)
    '''

    features = [extract_windows(congestion_map, pos, M=11)]

    '''
    print(features[0:5,:])
    exit()
    '''

    #x = torch.cat([x] + features + [g_features], dim=1)
    x = torch.cat([x] + features, dim=1)
    #x = torch.cat(features, dim=1)
    #x = torch.cat(features + [g_features], dim=1)

    '''
    print(x.shape)
    print(x[75,:])
    print(x[123,:])
    print(x[1432,:])
    '''

    return x, congestion_map

def compute_rectangle_sums(congestion_map, x_src, x_trg):
    """
    Compute the sum of congestion values over rectangular regions.

    Args:
       congestion_map: Tensor of shape [MAX_X, MAX_Y]
       x_src: Tensor of shape [N, 2] containing source coordinates [x1, y1]
       x_trg: Tensor of shape [N, 2] containing target coordinates [x2, y2]

    Returns:
       congestion: Tensor of shape [N, 1] with sum for each rectangle
    """
    N = x_src.shape[0]
    device = congestion_map.device

    # Sort coordinates to get proper rectangle boundaries
    x1 = torch.min(x_src[:, 0], x_trg[:, 0]).long()
    y1 = torch.min(x_src[:, 1], x_trg[:, 1]).long()
    x2 = torch.max(x_src[:, 0], x_trg[:, 0]).long()
    y2 = torch.max(x_src[:, 1], x_trg[:, 1]).long()

    # Create integral image (summed area table)
    # integral[i,j] = sum of elements from (0,0) to (i-1,j-1)
    MAX_X, MAX_Y = congestion_map.shape
    integral = torch.zeros(MAX_X + 1, MAX_Y + 1, device=device)
    integral[1:, 1:] = congestion_map.cumsum(dim=0).cumsum(dim=1)

    # Compute rectangle sums using integral image
    # sum = integral[x2+1, y2+1] - integral[x1, y2+1] - integral[x2+1, y1] + integral[x1, y1]
    region_sum = (integral[x2 + 1, y2 + 1] -
                  integral[x1, y2 + 1] -
                  integral[x2 + 1, y1] +
                  integral[x1, y1])

    return region_sum.unsqueeze(1)

'''
tgraph = TGraph("../graphs/regex_coprocessor_6_1.npz")
aug_e, base_e = build_routing_examples(tgraph, 1000)
print("Augmentation examples:",len(aug_e))
print("Base examples:",len(base_e))
'''
