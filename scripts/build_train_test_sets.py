import numpy as np
import torch
import torch_geometric
from torch_geometric.utils._subgraph import k_hop_subgraph
import os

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

    # remove absolute location information from tgraph:
    #mins = tgraph.x.min(dim=0).values
    #tgraph.x = tgraph.x - mins
    means = tgraph.x.mean(dim=0)
    tgraph.x = tgraph.x - means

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

    def build_data_obj(ei, k_hop=None):
        edges = tgraph.edge_index[:,ei]
        if k_hop != None:
            edge_index, x, edges = compute_k_hop_subgraph_from_edges(
                                       k_hop,
                                       tgraph.x,
                                       tgraph.edge_index,
                                       edges)
        else:
            x = tgraph.x
            edge_index = tgraph.edge_index
        d = torch_geometric.data.Data(
            x=x,
            edge=edges.T,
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

def compute_k_hop_subgraph_from_edges(k_hop, x, edge_index, edges):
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
    subset, new_edge_index, mapping, _ = k_hop_subgraph(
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

    subset_max_node = len(x)
    assert (new_edges >=0 ).all() and (new_edges <= subset_max_node).all(), "new_edges must be in range [0,{subset_max_node}], but got [{edges.min().item()},{edges.max.item()}]"

    return new_edge_index, new_x, new_edges

'''
tgraph = TGraph("../graphs/regex_coprocessor_6_1.npz")
aug_e, base_e = build_routing_examples(tgraph, 1000)
print("Augmentation examples:",len(aug_e))
print("Base examples:",len(base_e))
'''
