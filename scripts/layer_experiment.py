"""
layer_experiment.py — compare GNN layer types (GAT / GCN / MPNN).

Runs the full-feature training configuration for each model, sweeping over
layer types.  All layer types share the same stratified train/val/test split.
Training R² is reported alongside val/test R² to distinguish convergence
failures from generalisation failures.

Usage:
    python scripts/layer_experiment.py <npz files...> [--model placer|router|both]
    python scripts/layer_experiment.py --model placer <npz files...>
"""

import os
import sys
import argparse
import torch

_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)

sys.path.insert(0, os.path.join(_ROOT, 'ml'))
from models import PlacerGNN, RouterGNN
sys.path.pop(0)

sys.path.insert(0, _DIR)
import tgraph
from data_split import stratified_split
from config import (
    HIDDEN_DIM, WINDOW_K,
    PLACER_LR, PLACER_EPOCHS,
    ROUTER_LR, ROUTER_EPOCHS, ROUTER_K_HOP, ROUTER_EDGE_DIM,
)
import placergnn_training
import routergnn_training

LAYER_TYPES = [
    ('GAT',  'gat'),
    ('GCN',  'gcn'),
    ('MPNN', 'mpnn'),
]


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_experiment(kind, graphs, seed, epochs, hidden_dim, window):
    train_graphs, val_graphs, test_graphs = stratified_split(graphs, seed=seed)

    if kind == 'placer':
        train_loader, val_loader, test_loader = placergnn_training.make_loaders_from_split(
            train_graphs, val_graphs, test_graphs, window=window)

        def make_model(layer_type):
            return PlacerGNN(3 + window ** 2, hidden_dim, num_layers=2,
                             learnable_unknown=True, use_is_placed=True,
                             layer_type=layer_type)

        def run_one(layer_type):
            torch.manual_seed(seed)
            model = make_model(layer_type)
            placergnn_training.train(model, train_loader,
                                     epochs=epochs, lr=PLACER_LR, verbose=False)
            train_m = placergnn_training.evaluate(model, train_loader)
            val_m   = placergnn_training.evaluate(model, val_loader)
            test_m  = placergnn_training.evaluate(model, test_loader)
            return model, train_m, val_m, test_m

    else:
        feat_idx = list(range(ROUTER_EDGE_DIM))
        train_loader, val_loader, test_loader = routergnn_training.make_loaders_from_split(
            train_graphs, val_graphs, test_graphs, window=window)

        def make_model(layer_type):
            return RouterGNN(3 + window ** 2, hidden_dim, num_layers=2,
                             use_window=True, edge_dim=ROUTER_EDGE_DIM,
                             layer_type=layer_type)

        def run_one(layer_type):
            torch.manual_seed(seed)
            model = make_model(layer_type)
            routergnn_training.train(model, train_loader,
                                     epochs=epochs, lr=ROUTER_LR,
                                     feat_idx=feat_idx, verbose=False)
            train_m = routergnn_training.evaluate(model, train_loader,
                                                  feat_idx=feat_idx)
            val_m   = routergnn_training.evaluate(model, val_loader,
                                                  feat_idx=feat_idx)
            test_m  = routergnn_training.evaluate(model, test_loader,
                                                  feat_idx=feat_idx)
            return model, train_m, val_m, test_m

    results = []
    for label, layer_type in LAYER_TYPES:
        _, train_m, val_m, test_m = run_one(layer_type)
        n_params = count_params(make_model(layer_type))
        results.append({'name': label, 'params': n_params,
                        'train_r2': train_m['r2'],
                        'val_r2': val_m['r2'], 'test_r2': test_m['r2'],
                        'test_mse': test_m['mse'], 'test_rmse': test_m['rmse'],
                        'test_mae': test_m['mae']})
        print(f"  [{label}] params={n_params:,}  train R²={train_m['r2']:.4f}  "
              f"val R²={val_m['r2']:.4f}  test R²={test_m['r2']:.4f}",
              flush=True)

    print()
    print(f"=== {kind.upper()}GNN layer experiment — {len(test_graphs)} test graphs ===")
    hdr = (f"{'Layer':8} {'Parameters':>14} {'Train R²':>10} {'Val R²':>9} "
           f"{'Test R²':>9} {'Test MSE':>12} {'Test RMSE':>11} {'Test MAE':>10}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['name']:8} {r['params']:>14,} {r['train_r2']:>10.4f} "
              f"{r['val_r2']:>9.4f} {r['test_r2']:>9.4f} "
              f"{r['test_mse']:>12.4f} {r['test_rmse']:>11.4f} "
              f"{r['test_mae']:>10.4f}")
    print()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('graphs', nargs='+', help='Paths to T-graph .npz files')
    parser.add_argument('--model', choices=['placer', 'router', 'both'],
                        default='both')
    parser.add_argument('--epochs', type=int, default=PLACER_EPOCHS)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden-dim', type=int, default=HIDDEN_DIM)
    parser.add_argument('--window', type=int, default=WINDOW_K,
                        help='Local congestion window K (default from config)')
    args = parser.parse_args()

    graphs = [tgraph.TGraph(g) for g in args.graphs]
    graphs = [g for g in graphs
              if g.edge_index.shape[1] > 0 and len(g.base_edges) > 1]
    print(f"Loaded {len(graphs)} usable graphs")
    if not graphs:
        return

    if args.model in ('placer', 'both'):
        run_experiment('placer', graphs, args.seed, args.epochs,
                       args.hidden_dim, args.window)
    if args.model in ('router', 'both'):
        run_experiment('router', graphs, args.seed, args.epochs,
                       args.hidden_dim, args.window)


if __name__ == '__main__':
    main()
