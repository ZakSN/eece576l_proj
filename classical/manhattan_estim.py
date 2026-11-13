import torch

'''
This module contains a simple manhattan distance-based wirelength estimator.

Its input is the node feature tensor x and edge_index tensor representing
graph connections. Its output is a tensor of manhattan distances for each edge
in edge.
'''

def two_pin_manhattan_wl_pred(x, edge_index, edge, verbose=False, **kwargs):
    x = x[:,0:1]
    src = edge[0]
    trg = edge[1]

    src_pos = x[src][:]
    trg_pos = x[trg][:]

    delta = torch.abs(src_pos - trg_pos)
    manhattan = delta.sum(1)

    if verbose:
        print("edges:\n",edge_index[0:5])
        print("src_pos:\n",src_pos[0:5])
        print("trg_pos:\n",trg_pos[0:5])
        print("manhattan:\n",manhattan[0:5])

    return manhattan

