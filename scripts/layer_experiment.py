"""
layer_experiment.py — compare GNN layer types (GAT / GCN / MPNN) for both models.

Runs the default (full-feature) training configuration for each model, sweeping
over layer types.  All configs share the same stratified train/val/test split.

Usage:
    python scripts/layer_experiment.py --graphs <npz files...> [--epochs 500]
    python scripts/layer_experiment.py --model placer --graphs <npz files...>
    python scripts/layer_experiment.py --model router --graphs <npz files...>
"""

import os
import sys
import argparse
import torch

current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
parent_directory  = os.path.dirname(current_directory)
mldir = os.path.join(parent_directory, 'ml')

sys.path.insert(0, mldir)
sys.path.insert(0, current_directory)
sys.path.insert(0, parent_directory)

from models import PlacerGNN, RouterGNN
from table2_pipeline import stratified_split
from ablation import (build_loaders, train_model, evaluate,
                      count_params, LOCAL_CONGESTION_WINDOW,
                      K_HOP_ROUTER, PLACER_LR, ROUTER_LR)
import tgraph

LAYER_TYPES = [
    ('GAT',  'gat'),
    ('GCN',  'gcn'),
    ('MPNN', 'mpnn'),
]


def run_experiment(kind, graphs, seed, epochs, hidden_dim, window):
    train_graphs, val_graphs, test_graphs = stratified_split(graphs, seed=seed)
    train_loader, val_loader, test_loader = build_loaders(
        train_graphs, val_graphs, test_graphs, kind, window)

    if kind == 'placer':
        def make_model(layer_type):
            return PlacerGNN(3 + window**2, hidden_dim, num_layers=2,
                             learnable_unknown=True, use_is_placed=True,
                             layer_type=layer_type)
        lr = PLACER_LR
    else:
        def make_model(layer_type):
            return RouterGNN(3 + window**2, hidden_dim, num_layers=2,
                             use_window=True, edge_dim=10,
                             layer_type=layer_type)
        lr = ROUTER_LR

    results = []
    for label, layer_type in LAYER_TYPES:
        torch.manual_seed(seed)
        model = make_model(layer_type)
        n_params = count_params(model)
        feat_idx = list(range(10)) if kind == 'router' else None
        train_model(model, train_loader, kind, epochs, lr, feat_idx=feat_idx)
        train_m = evaluate(model, train_loader, kind, feat_idx=feat_idx)
        val_m   = evaluate(model, val_loader,   kind, feat_idx=feat_idx)
        test_m  = evaluate(model, test_loader,  kind, feat_idx=feat_idx)
        results.append({'name': label, 'params': n_params,
                        'train_r2': train_m['r2'],
                        'val_r2': val_m['r2'], 'test_r2': test_m['r2'],
                        'test_mse': test_m['mse'], 'test_rmse': test_m['rmse'],
                        'test_mae': test_m['mae']})
        print(f"  [{label}] params={n_params:,}  train R²={train_m['r2']:.4f}  "
              f"val R²={val_m['r2']:.4f}  test R²={test_m['r2']:.4f}", flush=True)

    print()
    print(f"=== {kind.upper()}GNN layer experiment — {len(test_graphs)} test graphs ===")
    hdr = (f"{'Layer':8} {'Parameters':>14} {'Train R²':>10} {'Val R²':>9} {'Test R²':>9} "
           f"{'Test MSE':>12} {'Test RMSE':>11} {'Test MAE':>10}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['name']:8} {r['params']:>14,} {r['train_r2']:>10.4f} "
              f"{r['val_r2']:>9.4f} {r['test_r2']:>9.4f} {r['test_mse']:>12.4f} "
              f"{r['test_rmse']:>11.4f} {r['test_mae']:>10.4f}")
    print()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('graphs', nargs='+', help='Path(s) to T-Graph .npz files')
    parser.add_argument('--model', choices=['placer', 'router', 'both'], default='both')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden-dim', type=int, default=32)
    parser.add_argument('--window', type=int, default=LOCAL_CONGESTION_WINDOW)
    args = parser.parse_args()

    graphs = [tgraph.TGraph(g) for g in args.graphs]
    graphs = [g for g in graphs
              if g.edge_index.shape[1] > 0 and len(g.base_edges) > 1]
    print(f"Loaded {len(graphs)} graphs")
    if not graphs:
        print("No usable graphs.")
        return

    if args.model in ('placer', 'both'):
        run_experiment('placer', graphs, args.seed, args.epochs,
                       args.hidden_dim, args.window)
    if args.model in ('router', 'both'):
        run_experiment('router', graphs, args.seed, args.epochs,
                       args.hidden_dim, args.window)


if __name__ == '__main__':
    main()
