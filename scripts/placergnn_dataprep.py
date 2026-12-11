import torch
import torch_geometric
from torch_geometric.loader import DataLoader
from torch_geometric.utils._subgraph import k_hop_subgraph

from routergnn_dataprep import compute_node_features
import congestion_map

def subsample_graph(k_hop, x, edge_index, u_nodes):
    if k_hop == None:
        return x, edge_index, u_nodes, None

    subset, new_edge_index, mapping, _ = k_hop_subgraph(
        node_idx=u_nodes,
        num_hops=k_hop,
        edge_index=edge_index,
        relabel_nodes=True
    )

    new_x = x[subset]

    new_u_nodes = mapping

    return new_x, new_edge_index, new_u_nodes, subset

class GraphData(torch_geometric.data.Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'u_nodes':
            num_nodes = self.num_nodes
            if num_nodes is None:
                raise RuntimeError("Cannot resolve num_nodes for 'u_nodes'")
            return num_nodes
        return super().__inc__(key, value, *args, **kwargs)

def convert_to_dataset(datalist, batch_size, shuffle, **kwargs):
    k_hop = kwargs.get('k_hop', None)
    K     = kwargs.get('K', 5)
    dataset = []
    for datapoint_idx, datapoint in enumerate(datalist):
        completion = str(int((datapoint_idx/len(datalist))*100))+'%'
        print(completion,"Converting",datapoint.graph,"to datapoint", end='\r', flush=True)

        if datapoint.u_nodes.shape[0] == 0:
            continue

        x = datapoint.x.clone()
        x[datapoint.u_nodes, :2] = torch.tensor([-1,-1],dtype=torch.float)
        edge_index = datapoint.edge_index
        u_nodes = datapoint.u_nodes
        y = datapoint.x[:, :2]  # predict coordinates only, not type hash

        MAX_X = 168
        MAX_Y = 299
        zeromask = datapoint.x.clone()
        zeromask[datapoint.u_nodes, :2] = torch.tensor([MAX_X,MAX_Y],dtype=torch.float)
        cmap = congestion_map.pointwise_congestion_map(zeromask, edge_index, MAX_X+1, MAX_Y+1)
        cmap = cmap[0:MAX_X,0:MAX_Y]

        # Append K×K local congestion windows to each node's features.
        # Uses x (unplaced nodes at -1,-1), NOT zeromask positions, so true
        # coordinates of unplaced nodes are never used for window centering.
        x = compute_node_features(x, cmap, K)   # (N, 3 + K*K)

        # Bidirectional edge index for subgraph extraction so that u_nodes with
        # only outgoing timing edges still reach placed neighbours.
        edge_index_bidi = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        x, edge_index_bidi, u_nodes, subset = subsample_graph(k_hop, x, edge_index_bidi, u_nodes)
        edge_index = edge_index_bidi

        # y must live in the same (subsampled) node space as x and u_nodes,
        # otherwise batch.y[batch.u_nodes] indexes into the wrong rows
        if subset is not None:
            y = y[subset]

        # Per-graph coordinate normalisation (mirrors RouterGNN's per-graph y
        # normalisation).  Window features are already appended above and use
        # raw coordinates for cmap indexing — only the coord columns (0,1) are
        # changed here.  Placed nodes are identified by the -1,-1 sentinel so
        # this does not depend on the is_placed feature.
        placed_mask = x[:, 0] != -1
        coord_mean  = x[placed_mask, :2].mean(dim=0)
        coord_std   = x[placed_mask, :2].std(dim=0).nan_to_num(nan=1.0).clamp(min=1e-3)

        x = x.clone()
        x[placed_mask,  :2] = (x[placed_mask, :2] - coord_mean) / coord_std
        x[~placed_mask, :2] = -5.0   # fixed out-of-range sentinel in normalised space

        y_norm = (y - coord_mean) / coord_std   # (N, 2)

        # Expand to per-node tensors so DataLoader can batch them correctly,
        # matching the pattern used for y_mean_e / y_std_e in routergnn_dataprep.
        N = x.shape[0]
        coord_mean_n = coord_mean.unsqueeze(0).expand(N, -1).contiguous()  # (N, 2)
        coord_std_n  = coord_std.unsqueeze(0).expand(N, -1).contiguous()   # (N, 2)

        d = GraphData(
            x=x,
            edge_index=edge_index,
            u_nodes=u_nodes,
            y=y_norm,
            coord_mean=coord_mean_n,
            coord_std=coord_std_n,
        )
        dataset.append(d)
    print()
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
