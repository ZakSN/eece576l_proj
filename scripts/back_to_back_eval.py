"""
back_to_back_eval.py — end-to-end two-stage pipeline evaluation.

Default mode (GNN):
  Stage 1 (PlacerGNN) predicts coordinates for unplaced nodes.
  Stage 2 (RouterGNN) predicts weights for unlabelled edges, using the
           predicted coordinates from Stage 1 as input.

Classical mode (--classical):
  Stage 1 is replaced by the k-hop placed-neighbour mean heuristic.
  Stage 2 is RouterGNN (trained normally on true coordinates).
  Produces three tables (k=1,2,3) plus a fourth table using the oracle-best
  k-hop placement paired with Manhattan wirelength routing.

The two models are trained independently on the same stratified split.
Only the predicted coordinates from Stage 1 flow into Stage 2 at
evaluation time — no other state is shared.

Usage:
    python scripts/back_to_back_eval.py <graph_files...> [--epochs N] [--seed S]
    python scripts/back_to_back_eval.py <graph_files...> --classical [...]
"""

import os
import sys
import argparse

import numpy as np
import torch
import networkx as nx

_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)

sys.path.insert(0, os.path.join(_ROOT, 'ml'))
from models import PlacerGNN, RouterGNN
sys.path.pop(0)

sys.path.insert(0, _DIR)
import tgraph
import congestion_map
from routergnn_dataprep import compute_cmap, compute_node_features, compute_edge_attr
from data_split import stratified_split, print_split_counts, family_of
from config import (
    HIDDEN_DIM, WINDOW_K,
    MAX_X, MAX_Y,
    PLACER_LR, PLACER_EPOCHS,
    ROUTER_LR, ROUTER_K_HOP, ROUTER_EDGE_DIM,
)
import placergnn_training
import routergnn_training


# ── Shared helpers ────────────────────────────────────────────────────────────

def _classical_placement(T, k):
    """Return x_completed with unplaced nodes filled by k-hop placed-mean coords.

    Works in raw coordinate space — no normalisation required.
    Falls back to the per-graph placed-node mean when no placed neighbours
    exist within k hops.
    """
    x       = T.x
    u_set   = set(T.u_nodes.tolist())
    p_set   = set(range(x.shape[0])) - u_set

    adj = [[] for _ in range(x.shape[0])]
    for u, v in zip(T.edge_index[0].tolist(), T.edge_index[1].tolist()):
        adj[u].append(v)
        adj[v].append(u)

    fallback    = x[list(p_set), :2].mean(dim=0)
    x_completed = x.clone()

    for u in T.u_nodes.tolist():
        visited, frontier = {u}, {u}
        for _ in range(k):
            nxt = {v for n in frontier for v in adj[n]} - visited
            visited |= nxt
            frontier = nxt
        nbrs = list(visited & p_set)
        pred = x[nbrs, :2].mean(dim=0) if nbrs else fallback
        x_completed[u, 0] = pred[0].clamp(0, MAX_X)
        x_completed[u, 1] = pred[1].clamp(0, MAX_Y)

    return x_completed


@torch.no_grad()
def _route_gnn(router, T, x_completed):
    """Run RouterGNN on a completed graph; return per-base-edge wirelength tensor."""
    cmap_rt           = compute_cmap(x_completed, T.edge_index)
    x_r               = compute_node_features(x_completed, cmap_rt, WINDOW_K)
    edge_attr_r       = compute_edge_attr(x_completed, T.edge_index, cmap_rt)
    target_edge_index = T.edge_index[:, T.base_edges]
    coord_min_x       = float(getattr(T, 'coord_min', torch.zeros(2))[0])
    target_edge_attr_r = compute_edge_attr(x_completed, target_edge_index,
                                           cmap_rt, coord_min_x=coord_min_x)
    # Use labelled edge statistics for denormalisation — same convention as
    # routergnn_dataprep — to avoid leaking true target values at inference time.
    labelled_w = T.edge_weights[T.other_edges]
    wl_mean = labelled_w.mean()
    wl_std  = labelled_w.std().nan_to_num(nan=1.0).clamp(min=1e-3)

    wl = router(x=x_r, edge_index=T.edge_index,
                edge=target_edge_index,
                edge_attr=edge_attr_r,
                target_edge_attr=target_edge_attr_r)
    return routergnn_training.denorm_clamp(wl, wl_std, wl_mean)


def _route_manhattan(T, x_completed):
    """Manhattan wirelength for each base edge; return tensor (E_base,)."""
    coords = x_completed[:, :2]
    tei    = T.edge_index[:, T.base_edges]
    return (coords[tei[0]] - coords[tei[1]]).abs().sum(dim=1)


def _lp_result(T, wl):
    """Build LP result dict from a wirelength tensor for the base edges of T."""
    N       = T.x.shape[0]
    weights = T.edge_weights.clone()
    weights[T.base_edges] = wl.view(-1)

    pred_edge_pairs = set(zip(
        T.edge_index[0][T.base_edges].tolist(),
        T.edge_index[1][T.base_edges].tolist()))

    src = T.edge_index[0].tolist()
    dst = T.edge_index[1].tolist()

    def build_nx(w_list):
        G = nx.DiGraph()
        G.add_nodes_from(range(N))
        G.add_edges_from([(u, v, {'weight': float(w)})
                          for u, v, w in zip(src, dst, w_list)])
        return G

    G_pred = build_nx(weights.tolist())
    path   = nx.dag_longest_path(G_pred, weight='weight')
    edges  = list(zip(path[:-1], path[1:]))
    pred_lp        = sum(G_pred[u][v]['weight'] for u, v in edges)
    has_pred_edges = any((u, v) in pred_edge_pairs for u, v in edges)

    G_true   = build_nx(T.edge_weights.tolist())
    path_t   = nx.dag_longest_path(G_true, weight='weight')
    edges_t  = list(zip(path_t[:-1], path_t[1:]))
    true_lp  = sum(G_true[u][v]['weight'] for u, v in edges_t)
    true_has = any((u, v) in pred_edge_pairs for u, v in edges_t)

    return {
        'family':                  family_of(T.graph),
        'true_lp':                 true_lp,
        'pred_lp':                 pred_lp,
        'pred_lp_has_pred_edges':  has_pred_edges,
        'true_lp_has_pred_edges':  true_has,
    }


def _skip(T):
    return (T.edge_index.shape[1] == 0
            or T.u_edges.shape[0]  == 0
            or T.u_nodes.shape[0]  == 0)


# ── Evaluation modes ──────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_backtoback(placer, router, graphs):
    """PlacerGNN → RouterGNN pipeline evaluation."""
    placer.eval()
    router.eval()
    results, n_skipped = [], 0

    for T in graphs:
        if _skip(T):
            n_skipped += 1
            continue

        x_true = T.x

        # Stage 1: masked input → PlacerGNN → denormalise
        x_in = x_true.clone()
        x_in[T.u_nodes, :2] = -1.0

        zeromask = x_true.clone()
        zeromask[T.u_nodes, :2] = torch.tensor([MAX_X, MAX_Y], dtype=torch.float)
        cmap_pl = congestion_map.pointwise_congestion_map(
            zeromask, T.edge_index, MAX_X + 1, MAX_Y + 1)
        cmap_pl = cmap_pl[0:MAX_X, 0:MAX_Y]

        x_in_w = compute_node_features(x_in, cmap_pl, WINDOW_K)

        pl_mask    = x_in_w[:, 0] != -1
        coord_mean = x_in_w[pl_mask, :2].mean(dim=0)
        coord_std  = x_in_w[pl_mask, :2].std(dim=0).nan_to_num(nan=1.0).clamp(min=1e-3)
        x_in_w = x_in_w.clone()
        x_in_w[pl_mask,  :2] = (x_in_w[pl_mask, :2] - coord_mean) / coord_std
        x_in_w[~pl_mask, :2] = -5.0

        pred_coords = placer(x=x_in_w, edge_index=T.edge_index)[T.u_nodes]
        pred_coords = pred_coords * coord_std + coord_mean
        pred_coords[:, 0] = pred_coords[:, 0].clamp(0, MAX_X)
        pred_coords[:, 1] = pred_coords[:, 1].clamp(0, MAX_Y)

        x_completed = x_true.clone()
        x_completed[T.u_nodes, :2] = pred_coords

        # Stage 2: RouterGNN
        wl = _route_gnn(router, T, x_completed)
        results.append(_lp_result(T, wl))
        print(f"\r  evaluating {os.path.basename(T.graph)}", end='\r', flush=True)

    print()
    if n_skipped:
        print(f"  skipped {n_skipped} graph(s) with no unlabelled edges/nodes")
    return results


@torch.no_grad()
def evaluate_classical_gnn(k, router, graphs):
    """k-hop classical placement → RouterGNN routing."""
    router.eval()
    results, n_skipped = [], 0

    for T in graphs:
        if _skip(T):
            n_skipped += 1
            continue
        x_completed = _classical_placement(T, k)
        wl = _route_gnn(router, T, x_completed)
        results.append(_lp_result(T, wl))
        print(f"\r  evaluating {os.path.basename(T.graph)}", end='\r', flush=True)

    print()
    if n_skipped:
        print(f"  skipped {n_skipped} graph(s) with no unlabelled edges/nodes")
    return results


def evaluate_oracle_manhattan(graphs):
    """Oracle-best k-hop placement (k ∈ {1,2,3}) paired with Manhattan routing.

    For each graph, picks the k whose predicted LP is closest to the true LP.
    This is an oracle upper bound: the best classical placement achievable
    with Manhattan routing.
    """
    results, n_skipped = [], 0

    for T in graphs:
        if _skip(T):
            n_skipped += 1
            continue

        best = None
        for k in [1, 2, 3]:
            x_completed = _classical_placement(T, k)
            wl          = _route_manhattan(T, x_completed)
            r           = _lp_result(T, wl)
            if best is None or abs(r['pred_lp'] - r['true_lp']) < abs(best['pred_lp'] - best['true_lp']):
                best = r
        results.append(best)
        print(f"\r  evaluating {os.path.basename(T.graph)}", end='\r', flush=True)

    print()
    if n_skipped:
        print(f"  skipped {n_skipped} graph(s) with no unlabelled edges/nodes")
    return results


# ── Reporting ─────────────────────────────────────────────────────────────────

def _r2(pred, true):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if len(pred) < 2 or np.var(pred) == 0 or np.var(true) == 0:
        return None
    return float(np.corrcoef(pred, true)[0, 1] ** 2)


def _quadrants(rows):
    """Return (A1, A2, B1, B2) counts for a list of result dicts.

    A = true LP passes through a predicted edge
    B = true LP does not pass through a predicted edge
    1 = pred LP passes through a predicted edge
    2 = pred LP does not pass through a predicted edge

    Model is correct on A1 (true positive) and B2 (true negative).
    """
    A1 = sum(1 for r in rows if     r['true_lp_has_pred_edges'] and     r['pred_lp_has_pred_edges'])
    A2 = sum(1 for r in rows if     r['true_lp_has_pred_edges'] and not r['pred_lp_has_pred_edges'])
    B1 = sum(1 for r in rows if not r['true_lp_has_pred_edges'] and     r['pred_lp_has_pred_edges'])
    B2 = sum(1 for r in rows if not r['true_lp_has_pred_edges'] and not r['pred_lp_has_pred_edges'])
    return A1, A2, B1, B2


def _balanced_acc(A1, A2, B1, B2):
    tpr = A1 / (A1 + A2) if (A1 + A2) > 0 else None   # sensitivity
    tnr = B2 / (B2 + B1) if (B2 + B1) > 0 else None   # specificity
    if tpr is None or tnr is None:
        return None
    return 50.0 * (tpr + tnr)                          # as a percentage


def _table_row(label, rows):
    n          = len(rows)
    r2_all     = _r2([r['pred_lp'] for r in rows], [r['true_lp'] for r in rows])
    A1, A2, B1, B2 = _quadrants(rows)
    bal_acc    = _balanced_acc(A1, A2, B1, B2)
    a1_rows    = [r for r in rows if r['true_lp_has_pred_edges'] and r['pred_lp_has_pred_edges']]
    r2_a1      = _r2([r['pred_lp'] for r in a1_rows], [r['true_lp'] for r in a1_rows])
    fmt        = lambda v: ' n/a' if v is None else f"{v:.3f}"
    fmtpct     = lambda v: '   n/a' if v is None else f"{v:5.1f}%"
    return (f"{label:<14} {n:>4} "
            f"{A1:>4} {A2:>4} {B1:>4} {B2:>4} "
            f"{fmtpct(bal_acc):>8} "
            f"{fmt(r2_all):>8} {fmt(r2_a1):>8}")


def report_table(results, title=""):
    families = sorted(set(r['family'] for r in results))
    if title:
        print(f"\n{title}")
    print()
    # Header — two rows to keep it readable
    print(f"{'':14} {'':4}  {'--critical path--':^19}  {'':8}  {'-- R² --':^17}")
    print(f"{'Graph Family':<14} {'N':>4}  "
          f"{'A1':>4} {'A2':>4} {'B1':>4} {'B2':>4}  "
          f"{'Bal.Acc':>8}  "
          f"{'all':>8} {'A1only':>8}")
    sep = '-' * 72
    print(sep)
    for fam in families:
        print(_table_row(fam, [r for r in results if r['family'] == fam]))
    print(sep)
    print(_table_row('ALL', results))
    print()
    print("  A = true LP has pred edge | B = true LP has no pred edge")
    print("  1 = pred LP has pred edge | 2 = pred LP has no pred edge")
    print("  Bal.Acc = 50*(TPR+TNR)  |  R²(A1) = R² restricted to true positives")


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('graph_files', nargs='+',
                        help='Paths to T-graph .npz files')
    parser.add_argument('--epochs', type=int, default=PLACER_EPOCHS,
                        help='Training epochs per stage (default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='Split/init seed (default: %(default)s)')
    parser.add_argument('--hidden-dim', type=int, default=HIDDEN_DIM)
    parser.add_argument('--classical', action='store_true',
                        help='Replace PlacerGNN with k-hop classical placement '
                             'and produce four comparison tables.')
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    graphs = [tgraph.TGraph(g) for g in args.graph_files]
    graphs = [g for g in graphs if g.edge_index.shape[1] > 0 and len(g.base_edges) > 1]
    print(f"Loaded {len(graphs)} usable graphs\n")

    train_graphs, val_graphs, test_graphs = stratified_split(graphs, seed=args.seed)
    print("Train split:");  print_split_counts(train_graphs)
    print("Val split:");    print_split_counts(val_graphs)
    print("Test split:");   print_split_counts(test_graphs)

    # Train RouterGNN (always)
    print("\n=== Training RouterGNN ===")
    train_loader_r, _, _ = routergnn_training.make_loaders_from_split(
        train_graphs, val_graphs, test_graphs)
    router = RouterGNN(input_dim=3 + WINDOW_K ** 2, hidden_dim=args.hidden_dim,
                       num_layers=ROUTER_K_HOP, edge_dim=ROUTER_EDGE_DIM)
    feat_idx = list(range(ROUTER_EDGE_DIM))
    routergnn_training.train(router, train_loader_r, epochs=args.epochs,
                             lr=ROUTER_LR, feat_idx=feat_idx, verbose=True)

    if args.classical:
        print("\n=== Classical placement + RouterGNN routing (test split) ===")
        for k in [1, 2, 3]:
            print(f"\n  Running k={k}...")
            results = evaluate_classical_gnn(k, router, test_graphs)
            report_table(results, title=f"Table {k}: {k}-hop placement + RouterGNN")

        print("\n  Running oracle-best k + Manhattan...")
        results = evaluate_oracle_manhattan(test_graphs)
        report_table(results,
                     title="Table 4: Oracle-best k-hop placement + Manhattan routing")

    else:
        # Train PlacerGNN
        print("\n=== Training PlacerGNN ===")
        train_loader_p, _, _ = placergnn_training.make_loaders_from_split(
            train_graphs, val_graphs, test_graphs)
        placer = PlacerGNN(input_dim=3 + WINDOW_K ** 2, hidden_dim=args.hidden_dim,
                           num_layers=2)
        placergnn_training.train(placer, train_loader_p,
                                 epochs=args.epochs, lr=PLACER_LR, verbose=True)

        print("\n=== Back-to-back evaluation (test split) ===")
        results = evaluate_backtoback(placer, router, test_graphs)
        report_table(results, title="PlacerGNN + RouterGNN")


if __name__ == '__main__':
    main()
