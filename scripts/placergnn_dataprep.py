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

        # Full-graph CoM of placed nodes, computed before subsampling so it
        # always reflects the global placement context (not just the subgraph).
        placed_mask = x[:, 0] != -1
        full_com = x[placed_mask, :2].mean(dim=0) if placed_mask.any() else torch.zeros(2)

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

        d = GraphData(
            x=x,
            edge_index=edge_index,
            u_nodes=u_nodes,
            cmap=cmap.unsqueeze(0),
            full_com=full_com.unsqueeze(0),  # (1, 2) → (B, 2) after batching
            y=y
        )
        dataset.append(d)
    print()
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
