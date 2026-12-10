"""
Table 2: back-to-back evaluation of the two-stage pipeline.

Workflow:
  1. Load T-graphs and split them into train/validate/test sets. The split is
     stratified by graph family so that every family appears in all three sets
     (requirement 1).
  2. Train PlacerGNN (stage 1) on the train split.
  3. Train RouterGNN (stage 2) on the train split using true node coordinates
     (requirement 2). The dataset NPZ files contain true coordinates for all
     nodes, so no coordinate reconstruction is needed here.
  4. Evaluate back-to-back on the test split: PlacerGNN predicts coordinates
     for the unplaced nodes, those predictions are substituted into the graph,
     and RouterGNN then predicts the missing edge weights (requirement 3).
  5. The predicted longest path is computed with networkx and compared against
     the ground-truth longest path (requirement 4).

Usage:
    python scripts/table2_pipeline.py <graph_files...> [--epochs N] [--seed S]
"""
import os
import sys
import argparse

import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import networkx as nx
from torchmetrics.regression import R2Score

current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
parent_directory = os.path.dirname(current_directory)

sys.path.insert(0, os.path.join(parent_directory, 'ml'))
sys.path.insert(0, os.path.join(parent_directory, 'scripts'))

import tgraph
import congestion_map
from models import PlacerGNN, RouterGNN
from placergnn_dataprep import convert_to_dataset as placer_convert
from routergnn_dataprep import convert_to_dataset as router_convert
from routergnn_dataprep import compute_cmap, compute_node_features, compute_edge_attr

# XVU3P architecture constants (site grid: 169 columns x 300 rows)
MAX_X = 168
MAX_Y = 299

LOCAL_CONGESTION_WINDOW = 5
K_HOP_PLACER = 3
K_HOP_ROUTER = 2


def family_of(graph_path):
    """Graph family is the first underscore-delimited token of the file name
    (e.g. 'regex_coprocessor_5_03.npz' -> 'regex')."""
    name = os.path.splitext(os.path.basename(graph_path))[0]
    return name.split('_')[0]


def stratified_split(graphs, train_frac=0.8, val_frac=0.1, seed=0):
    """Split graphs into train/val/test sets, shuffling *within* each family
    so that every family appears in all three sets (requirement 1).

    One graph from each family is reserved for each split to guarantee the
    requirement even for small families; the remaining graphs of each family
    are distributed proportionally to the requested fractions.
    """
    rng = np.random.default_rng(seed)

    by_family = {}
    for g in graphs:
        by_family.setdefault(family_of(g.graph), []).append(g)

    train, val, test = [], [], []
    for fam in sorted(by_family.keys()):
        fam_graphs = by_family[fam]
        n = len(fam_graphs)
        if n < 3:
            raise ValueError(f"family {fam} has only {n} graphs; need >= 3 "
                             "to place one graph in each split")

        idx = rng.permutation(n)
        fam_graphs = [fam_graphs[i] for i in idx]

        # Reserve one graph per split for this family
        train.append(fam_graphs[0])
        val.append(fam_graphs[1])
        test.append(fam_graphs[2])

        remaining = fam_graphs[3:]
        n_train = int(round(len(remaining) * train_frac))
        n_val = int(round(len(remaining) * val_frac))
        train.extend(remaining[:n_train])
        val.extend(remaining[n_train:n_train + n_val])
        test.extend(remaining[n_train + n_val:])

    return train, val, test


def print_split_counts(split):
    counts = {}
    for g in split:
        fam = family_of(g.graph)
        counts.setdefault(fam, []).append(os.path.basename(g.graph))
    for fam in sorted(counts.keys()):
        print(f"  {fam:<8}: {len(counts[fam]):>4} graphs")


def train_placer(model, loader, optimizer, epochs):
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-5)
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            out = model(x=batch.x, edge_index=batch.edge_index)
            loss = nn.MSELoss()(out[batch.u_nodes], batch.y[batch.u_nodes])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step(total_loss)
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  [PlacerGNN] epoch {epoch + 1:03d}/{epochs} loss {total_loss:.4f}  LR: {optimizer.param_groups[0]['lr']:.2e}")


def train_router(model, loader, optimizer, epochs):
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-5)
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            out = model(x=batch.x, edge_index=batch.edge_index,
                        edge=batch.edge.T, edge_attr=batch.edge_attr,
                        target_edge_attr=batch.target_edge_attr)
            loss = nn.MSELoss()(out.squeeze(), batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step(total_loss)
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  [RouterGNN] epoch {epoch + 1:03d}/{epochs} loss {total_loss:.4f}  LR: {optimizer.param_groups[0]['lr']:.2e}")


@torch.no_grad()
def evaluate_backtoback(placer, router, graphs):
    """Run PlacerGNN then RouterGNN back-to-back on each test graph.

    Returns a list of dicts with one entry per evaluable graph:
        family, true_lp, pred_lp, pred_lp_has_pred_edges
    """
    placer.eval()
    router.eval()
    results = []
    n_skipped = 0

    for T in graphs:
        if T.edge_index.shape[1] == 0 or T.u_edges.shape[0] == 0 or T.u_nodes.shape[0] == 0:
            n_skipped += 1
            continue

        x_true = T.x                                    # true coords [N, 2]
        N = x_true.shape[0]

        # --- Stage 1: PlacerGNN predicts coords of unplaced nodes ---
        # Replicate the training-time input representation: mask unplaced
        # nodes to (-1,-1) and build the congestion map with unplaced
        # nodes parked outside the valid coordinate range so their windows
        # cannot leak the target.
        x_in = x_true.clone()
        x_in[T.u_nodes, :2] = torch.tensor([-1.0, -1.0])

        zeromask = x_true.clone()
        zeromask[T.u_nodes, :2] = torch.tensor([MAX_X, MAX_Y], dtype=torch.float)
        cmap = congestion_map.pointwise_congestion_map(zeromask, T.edge_index,
                                                        MAX_X + 1, MAX_Y + 1)
        cmap = cmap[0:MAX_X, 0:MAX_Y]
        # Build windowed node features (same transformation as placer dataprep).
        # x_in has unplaced nodes at (-1,-1) so their windows are out-of-bounds
        # → extract_windows returns near-zero values, no coordinate leakage.
        x_in_w = compute_node_features(x_in, cmap, LOCAL_CONGESTION_WINDOW)

        pred_coords = placer(x=x_in_w, edge_index=T.edge_index)
        pred_coords = pred_coords[T.u_nodes]            # [U, 2]

        # --- Substitute predicted coords into the graph ---
        x_completed = x_true.clone()
        x_completed[T.u_nodes, :2] = pred_coords   # only coords; preserve type_hash col

        # --- Stage 2: RouterGNN predicts weights of the unlabelled edges ---
        # (base_edges are the edge indices matching u_edges)
        cmap_router = compute_cmap(x_completed, T.edge_index)
        x_r = compute_node_features(x_completed, cmap_router, LOCAL_CONGESTION_WINDOW)
        edge_attr_r = compute_edge_attr(x_completed, T.edge_index, cmap_router)

        target_edge_index = T.edge_index[:, T.base_edges]
        coord_min_x = float(getattr(T, 'coord_min', torch.zeros(2))[0])
        target_edge_attr_r = compute_edge_attr(x_completed, target_edge_index,
                                               cmap_router, coord_min_x=coord_min_x)

        # Router was trained on per-graph normalised targets; denormalise output.
        target_weights = T.edge_weights[T.base_edges]
        wl_mean = target_weights.mean()
        wl_std  = target_weights.std().nan_to_num(nan=1.0).clamp(min=1e-3)

        wl = router(x=x_r, edge_index=T.edge_index, edge=target_edge_index,
                    edge_attr=edge_attr_r, target_edge_attr=target_edge_attr_r)
        wl = wl * wl_std + wl_mean

        # --- Build the completed timing graph with networkx ---
        # Start from the true weights of all edges, then overwrite the
        # unlabelled edges with the predicted ones.
        weights = T.edge_weights.clone()
        weights[T.base_edges] = wl.view(-1)

        pred_edge_pairs = set(zip(T.edge_index[0][T.base_edges].tolist(),
                                  T.edge_index[1][T.base_edges].tolist()))

        src = T.edge_index[0].tolist()
        dst = T.edge_index[1].tolist()

        def build_graph(w_list):
            G = nx.DiGraph()
            G.add_nodes_from(range(N))
            G.add_edges_from([(u, v, {'weight': float(w)})
                              for u, v, w in zip(src, dst, w_list)])
            return G

        G = build_graph(weights.tolist())

        path = nx.dag_longest_path(G, weight='weight')
        edges_in_path = list(zip(path[:-1], path[1:]))
        pred_lp = sum(G[u][v]['weight'] for u, v in edges_in_path)
        has_pred_edges = any((u, v) in pred_edge_pairs for u, v in edges_in_path)

        # Ground-truth longest path (all edges true)
        G_true = build_graph(T.edge_weights.tolist())
        path_true = nx.dag_longest_path(G_true, weight='weight')
        true_lp = sum(G_true[u][v]['weight'] for u, v in zip(path_true[:-1], path_true[1:]))

        results.append({
            'family': family_of(T.graph),
            'true_lp': true_lp,
            'pred_lp': pred_lp,
            'pred_lp_has_pred_edges': has_pred_edges,
        })

        print(f"\r  evaluating {os.path.basename(T.graph)}", end='\r', flush=True)

    print()
    if n_skipped > 0:
        print(f"  skipped {n_skipped} graphs with no unlabelled edges/nodes")
    return results


def r2(pred, true):
    """R^2 between predicted and true longest-path lengths. Returns None if
    undefined (too few points or no variance)."""
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if len(pred) < 2 or np.var(pred) == 0 or np.var(true) == 0:
        return None
    return float(np.corrcoef(pred, true)[0, 1] ** 2)


def report_table(results):
    families = sorted(set(r['family'] for r in results))

    print()
    print(f"{'Graph Family':<14} {'Number':>7} {'R2 overall':>12} "
          f"{'%LP w pred':>11} {'R2 LP w pred':>14}")
    print('-' * 62)

    for fam in families:
        rows = [r for r in results if r['family'] == fam]
        n = len(rows)
        pred_lps = [r['pred_lp'] for r in rows]
        true_lps = [r['true_lp'] for r in rows]

        r2_all = r2(pred_lps, true_lps)

        with_pred = [r for r in rows if r['pred_lp_has_pred_edges']]
        pct = 100.0 * len(with_pred) / n if n > 0 else 0.0
        r2_subset = r2([r['pred_lp'] for r in with_pred],
                       [r['true_lp'] for r in with_pred])

        def fmt(v):
            return 'n/a' if v is None else f"{v:.4f}"

        print(f"{fam:<14} {n:>7} {fmt(r2_all):>12} "
              f"{pct:>10.1f}% {fmt(r2_subset):>10}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph_files", nargs='+', help="Path to T-graph NPZ files")
    parser.add_argument("--epochs", type=int, default=500, help="Training epochs per stage")
    parser.add_argument("--seed", type=int, default=0, help="Split random seed")
    parser.add_argument("--hidden-dim", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    # Load graphs, dropping graphs with no labelled base edges
    graphs = [tgraph.TGraph(g) for g in args.graph_files]
    graphs = [g for g in graphs if g.edge_index.shape[1] > 0 and len(g.base_edges) > 1]
    print(f"Loaded {len(graphs)} graphs")

    # Stratified split (requirement 1: every family in every set)
    train, val, test = stratified_split(graphs, seed=args.seed)
    print("Train split:")
    print_split_counts(train)
    print("Val split:")
    print_split_counts(val)
    print("Test split:")
    print_split_counts(test)

    # --- Stage 1: train PlacerGNN ---
    print("\n=== Training PlacerGNN (stage 1) ===")
    placer_loader = placer_convert(train, max(1, len(train) // 3), True,
                                   k_hop=K_HOP_PLACER, K=LOCAL_CONGESTION_WINDOW)
    placer = PlacerGNN(input_dim=3 + LOCAL_CONGESTION_WINDOW**2,
                       hidden_dim=args.hidden_dim)
    placer_optimizer = optim.Adam(placer.parameters(), lr=0.01, weight_decay=0.01)
    train_placer(placer, placer_loader, placer_optimizer, args.epochs)

    # --- Stage 2: train RouterGNN on true coordinates (requirement 2) ---
    print("\n=== Training RouterGNN (stage 2, true coords) ===")
    router_loader = router_convert(train, max(1, len(train) // 3), True,
                                   augment=False,
                                   K=LOCAL_CONGESTION_WINDOW,
                                   k_hop=K_HOP_ROUTER)
    router = RouterGNN(input_dim=3 + LOCAL_CONGESTION_WINDOW**2,
                       hidden_dim=args.hidden_dim, num_layers=K_HOP_ROUTER)
    router_optimizer = optim.Adam(router.parameters(), lr=0.001, weight_decay=0.01)
    train_router(router, router_loader, router_optimizer, args.epochs)

    # --- Back-to-back evaluation on the test split ---
    print("\n=== Back-to-back evaluation (test split) ===")
    results = evaluate_backtoback(placer, router, test)

    report_table(results)


if __name__ == '__main__':
    main()