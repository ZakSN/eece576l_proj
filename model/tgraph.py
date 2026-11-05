import numpy as np
import torch
import torch_geometric
import os

class TGraph:
    def __init__(self, graph, train_test_split=0.8):
        self.load_graph(graph)
        self.build_train_test_set(train_test_split)


    def load_graph(self, graph):
        graph = os.path.abspath(graph)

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

        # reformat from csr_array adj mat to edge list
        sources = np.repeat(np.arange(self.adj_shape[0]), np.diff(self.adj_iptr))
        self.edge_index = torch.tensor(np.stack((sources, self.adj_indx)), dtype=torch.long)
        self.edge_weights = torch.tensor(self.adj_data, dtype=torch.float)

    def build_train_test_set(self, train_test_split):
        # figure out the indices of the u_edges
        # Qwen Code...
        max_node = int(max(self.edge_index.max(), self.u_edges.max()))
        keys_edge_list = self.edge_index[0] * (max_node + 1) + self.edge_index[1]
        keys_target = self.u_edges[:, 0] * (max_node + 1) + self.u_edges[:, 1]

        mask = np.isin(keys_edge_list, keys_target)
        indices = np.where(mask)[0]

        # figure out the size of the train and test sets
        E = int(self.edge_index.shape[1])
        train_num = int(E * train_test_split)
        test_num = int(E - train_num)

        train_edge_mask = torch.full((E,), True, dtype=torch.bool)

        if test_num < indices.shape[0]:
            # some unlabelled edges go in train set
            train_edge_mask[indices[0:test_num]] = False
        else:
            # all unlabelled edges (and some randoms) got in test set
            additional_test = test_num - indices.shape[0]

            all_vals = torch.arange(E)

            forbidden = torch.as_tensor(indices, dtype=torch.long)
            allowed = all_vals[~torch.isin(all_vals, forbidden)]
            random_vals = allowed[torch.randperm(len(allowed))[:additional_test]]
            test = torch.cat([random_vals, forbidden], dim=-1)
            train_edge_mask[test] = False

        #print(train_num, test_num, E)
        #print(train_edge_mask.sum().item(), (~train_edge_mask).sum().item())

        self.data = torch_geometric.data.Data(
            x=self.x,
            edge_index=self.edge_index,
            train_edge_mask=train_edge_mask,
            y=self.edge_weights
        )
