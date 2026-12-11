"""
back_to_back_eval.py — end-to-end two-stage pipeline evaluation.

Stage 1 (PlacerGNN) predicts coordinates for unplaced nodes.
Stage 2 (RouterGNN) predicts weights for unlabelled edges, using the
         predicted coordinates from Stage 1 as input.

The two models are trained independently on the same stratified split.
Only the predicted coordinates from Stage 1 flow into Stage 2 at
evaluation time — no other state is shared.

Usage:
    python scripts/back_to_back_eval.py <graph_files...> [--epochs N] [--seed S]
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
    ROUTER_LR, ROUTER_K_HOP,
)
import placergnn_training
import routergnn_training


# ── Back-to-back evaluation ───────────────────────────────────────────────

@torch.no_grad()
def evaluate_backtoback(placer, router, graphs):
    """Run PlacerGNN then RouterGNN on each graph in sequence.

    PlacerGNN predicts coordinates for unplaced nodes; those predicted
    coordinates (and only those) are substituted into the graph before
    RouterGNN runs.

    Returns a list of dicts {family, true_lp, pred_lp, pred_lp_has_pred_edges}.
    """
    placer.eval()
    router.eval()
    results   = []
    n_skipped = 0

    for T in graphs:
        if (T.edge_index.shape[1] == 0
                or T.u_edges.shape[0] == 0
                or T.u_nodes.shape[0] == 0):
            n_skipped += 1
            continue

        x_true = T.x
        N      = x_true.shape[0]

        # Stage 1: build masked input (unplaced nodes at -1,-1) and run placer
        x_in = x_true.clone()
        x_in[T.u_nodes, :2] = torch.tensor([-1.0, -1.0])

        zeromask = x_true.clone()
        zeromask[T.u_nodes, :2] = torch.tensor([MAX_X, MAX_Y], dtype=torch.float)
        cmap_pl = congestion_map.pointwise_congestion_map(
            zeromask, T.edge_index, MAX_X + 1, MAX_Y + 1)
        cmap_pl = cmap_pl[0:MAX_X, 0:MAX_Y]

        x_in_w = compute_node_features(x_in, cmap_pl, WINDOW_K)

        # Normalise coordinate columns to match placergnn_dataprep's transform.
        # Window features (computed above from raw coords) are left unchanged.
        pl_mask    = x_in_w[:, 0] != -1
        coord_mean = x_in_w[pl_mask, :2].mean(dim=0)
        coord_std  = x_in_w[pl_mask, :2].std(dim=0).nan_to_num(nan=1.0).clamp(min=1e-3)
        x_in_w = x_in_w.clone()
        x_in_w[pl_mask,  :2] = (x_in_w[pl_mask, :2] - coord_mean) / coord_std
        x_in_w[~pl_mask, :2] = -5.0

        pred_coords = placer(x=x_in_w, edge_index=T.edge_index)
        pred_coords = pred_coords[T.u_nodes]                    # (U, 2), normalised
        pred_coords = pred_coords * coord_std + coord_mean      # denormalise
        pred_coords[:, 0] = pred_coords[:, 0].clamp(0, MAX_X)
        pred_coords[:, 1] = pred_coords[:, 1].clamp(0, MAX_Y)

        # Substitute predicted coords; leave type_hash column untouched
        x_completed = x_true.clone()
        x_completed[T.u_nodes, :2] = pred_coords

        # Stage 2: build router features from completed graph
        cmap_rt           = compute_cmap(x_completed, T.edge_index)
        x_r               = compute_node_features(x_completed, cmap_rt, WINDOW_K)
        edge_attr_r       = compute_edge_attr(x_completed, T.edge_index, cmap_rt)
        target_edge_index = T.edge_index[:, T.base_edges]
        coord_min_x       = float(getattr(T, 'coord_min', torch.zeros(2))[0])
        target_edge_attr_r = compute_edge_attr(x_completed, target_edge_index,
                                               cmap_rt, coord_min_x=coord_min_x)

        # Denormalise router output (trained on per-graph normalised targets)
        target_weights = T.edge_weights[T.base_edges]
        wl_mean = target_weights.mean()
        wl_std  = target_weights.std().nan_to_num(nan=1.0).clamp(min=1e-3)

        wl = router(x=x_r, edge_index=T.edge_index,
                    edge=target_edge_index,
                    edge_attr=edge_attr_r,
                    target_edge_attr=target_edge_attr_r)
        wl = routergnn_training.denorm_clamp(wl, wl_std, wl_mean)

        # Build the completed timing graph (true weights + predicted base edges)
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

        G_true  = build_nx(T.edge_weights.tolist())
        path_t  = nx.dag_longest_path(G_true, weight='weight')
        true_lp = sum(G_true[u][v]['weight']
                      for u, v in zip(path_t[:-1], path_t[1:]))

        results.append({
            'family':                 family_of(T.graph),
            'true_lp':                true_lp,
            'pred_lp':                pred_lp,
            'pred_lp_has_pred_edges': has_pred_edges,
        })
        print(f"\r  evaluating {os.path.basename(T.graph)}", end='\r', flush=True)

    print()
    if n_skipped:
        print(f"  skipped {n_skipped} graph(s) with no unlabelled edges/nodes")
    return results


def _r2(pred, true):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if len(pred) < 2 or np.var(pred) == 0 or np.var(true) == 0:
        return None
    return float(np.corrcoef(pred, true)[0, 1] ** 2)


def report_table(results):
    families = sorted(set(r['family'] for r in results))
    print()
    print(f"{'Graph Family':<14} {'N':>5} {'R² all':>10} "
          f"{'%LP w pred':>12} {'R² LP w pred':>14}")
    print('-' * 60)
    for fam in families:
        rows = [r for r in results if r['family'] == fam]
        n    = len(rows)
        r2a  = _r2([r['pred_lp'] for r in rows], [r['true_lp'] for r in rows])
        with_pred = [r for r in rows if r['pred_lp_has_pred_edges']]
        pct  = 100.0 * len(with_pred) / n if n else 0.0
        r2p  = _r2([r['pred_lp'] for r in with_pred],
                   [r['true_lp'] for r in with_pred])
        fmt  = lambda v: 'n/a' if v is None else f"{v:.4f}"
        print(f"{fam:<14} {n:>5} {fmt(r2a):>10} {pct:>11.1f}% {fmt(r2p):>10}")


# ── CLI entry point ───────────────────────────────────────────────────────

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
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    graphs = [tgraph.TGraph(g) for g in args.graph_files]
    graphs = [g for g in graphs if g.edge_index.shape[1] > 0 and len(g.base_edges) > 1]
    print(f"Loaded {len(graphs)} usable graphs\n")

    train_graphs, val_graphs, test_graphs = stratified_split(graphs, seed=args.seed)
    print("Train split:");  print_split_counts(train_graphs)
    print("Val split:");    print_split_counts(val_graphs)
    print("Test split:");   print_split_counts(test_graphs)

    # Stage 1: train PlacerGNN
    print("\n=== Training PlacerGNN (stage 1) ===")
    train_loader_p, _, _ = placergnn_training.make_loaders_from_split(
        train_graphs, val_graphs, test_graphs)
    placer = PlacerGNN(input_dim=3 + WINDOW_K ** 2, hidden_dim=args.hidden_dim,
                       num_layers=2)
    placergnn_training.train(placer, train_loader_p,
                             epochs=args.epochs, lr=PLACER_LR, verbose=True)

    # Stage 2: train RouterGNN on true coordinates
    print("\n=== Training RouterGNN (stage 2, true coords) ===")
    train_loader_r, _, _ = routergnn_training.make_loaders_from_split(
        train_graphs, val_graphs, test_graphs)
    router = RouterGNN(input_dim=3 + WINDOW_K ** 2, hidden_dim=args.hidden_dim,
                       num_layers=ROUTER_K_HOP)
    routergnn_training.train(router, train_loader_r,
                             epochs=args.epochs, lr=ROUTER_LR, verbose=True)

    # Back-to-back evaluation on the test split (raw TGraph objects)
    print("\n=== Back-to-back evaluation (test split) ===")
    results = evaluate_backtoback(placer, router, test_graphs)
    report_table(results)


if __name__ == '__main__':
    main()
