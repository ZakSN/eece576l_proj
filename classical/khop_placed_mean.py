import torch

"""
2-hop placed-neighbour mean baseline for PlacerGNN.

For each unplaced node, predicts its coordinate as the mean of its placed
k-hop (default k=2) neighbours in the timing graph (treated as undirected).
Falls back to 0.0 in normalised space (= per-graph mean after denormalisation)
when no placed neighbours are reachable within k hops.

The input x uses placergnn_dataprep's normalised coordinates: placed nodes have
normalised coords in roughly [-2, 3]; unplaced nodes carry the fixed sentinel
-5.0.  Predictions are returned in the same normalised space so that
placergnn_training.evaluate() can denormalise them uniformly.

Interface mirrors PlacerGNN.forward so it can be passed directly to evaluate().
"""

_UNPLACED_SENTINEL = -5.0
_PLACED_THRESHOLD  = -4.0   # any x[:,0] > this threshold is a placed node


def khop_placed_mean_pred(x, edge_index, k=2, **kwargs):
    """Return (N, 2) coordinate predictions for every node.

    Placed nodes are returned as-is.  Unplaced nodes receive the mean of
    their placed k-hop neighbours, or 0.0 (normalised per-graph mean) if
    none are reachable.

    Args:
        x           : (N, F) node features; cols 0–1 are (normalised) coords
        edge_index  : (2, E) directed edge tensor
        k           : number of hops (default 2)
    """
    N           = x.shape[0]
    placed_mask = x[:, 0] > _PLACED_THRESHOLD  # (N,) bool

    # Build undirected adjacency list from directed edge_index
    adj = [[] for _ in range(N)]
    for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        adj[u].append(v)
        adj[v].append(u)

    # Fallback: 0.0 in normalised space = per-graph mean coordinate
    fallback = torch.zeros(2, dtype=x.dtype)

    preds = x[:, :2].clone()   # placed nodes keep their own coords

    for u in range(N):
        if placed_mask[u]:
            continue

        # BFS to collect all nodes within k hops
        visited  = {u}
        frontier = {u}
        for _ in range(k):
            nxt = {v for n in frontier for v in adj[n]} - visited
            visited |= nxt
            frontier = nxt

        placed_nbrs = [n for n in visited if n != u and placed_mask[n].item()]
        preds[u] = x[placed_nbrs, :2].mean(dim=0) if placed_nbrs else fallback

    return preds


def make_khop_pred(k):
    """Return a callable with the PlacerGNN.forward signature fixed at hop k."""
    def _pred(x, edge_index, **kwargs):
        return khop_placed_mean_pred(x, edge_index, k=k, **kwargs)
    _pred.__name__ = f"{k}_hop_placed_mean_pred"
    return _pred
