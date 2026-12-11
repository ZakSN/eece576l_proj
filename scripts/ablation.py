"""
Ablation experiments for the two-stage models (report §4.2 and §4.3).

All configs share a single stratified train/val/test split so they are
directly comparable.  Each reports parameter count, val R², test R², MSE,
RMSE, and MAE.

§4.2  PlacerGNN ablations (num_layers=2):
        1. Full          — learnable unknown_pos + is_placed flag (baseline)
        2. Fixed unknown — fixed -1,-1 sentinel instead of learnable unknown_pos
        3. No is_placed  — omit the is_placed binary node feature

§4.3  RouterGNN ablations.
     The RouterGNN experiment runs over TRUE node embeddings (the T-Graph
     coordinates), not coordinates produced by the PlacerGNN.

     Edge features (10D total):
       [0]   rectangle congestion sum
       [1-2] Manhattan distance dx, dy
       [3-9] per-boundary crossing flags (7 XVU3P discontinuities)

     Configs:
       1. Full            — all edge features, local windows in GNN
       2. No local windows — disable congestion windows from GNN node features
       3. No edge features — omit rectangle, Manhattan, and crossing features

Usage:
    python scripts/ablation.py --model placer <npz files...> [--epochs 500]
    python scripts/ablation.py --model router <npz files...> [--epochs 500]
    python scripts/ablation.py --model both   <npz files...> [--epochs 500]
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
    PLACER_LR, PLACER_EPOCHS, PLACER_K_HOP,
    ROUTER_LR, ROUTER_EPOCHS, ROUTER_K_HOP, ROUTER_EDGE_DIM,
)
import placergnn_training
import routergnn_training


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_experiment(kind, graphs, seed, epochs, hidden_dim, window, layer_type='gat'):
    train_graphs, val_graphs, test_graphs = stratified_split(graphs, seed=seed)

    if kind == 'placer':
        train_loader, val_loader, test_loader = placergnn_training.make_loaders_from_split(
            train_graphs, val_graphs, test_graphs, window=window)

        # (label, learnable_unknown, use_is_placed)
        configs = [
            ('Full',                  True,  True),
            ('Fixed unknown (-1,-1)', False, True),
            ('No is_placed',          True,  False),
        ]
        input_dim = 3 + window ** 2

        def make_model(cfg):
            _, learnable_unknown, use_is_placed = cfg
            return PlacerGNN(input_dim, hidden_dim, num_layers=2,
                             learnable_unknown=learnable_unknown,
                             use_is_placed=use_is_placed,
                             layer_type=layer_type)

        def run_one(cfg):
            feat_idx = None
            torch.manual_seed(seed)
            model = make_model(cfg)
            placergnn_training.train(model, train_loader,
                                     epochs=epochs, lr=PLACER_LR, verbose=False)
            val_m  = placergnn_training.evaluate(model, val_loader)
            test_m = placergnn_training.evaluate(model, test_loader)
            return model, feat_idx, val_m, test_m

    else:
        train_loader, val_loader, test_loader = routergnn_training.make_loaders_from_split(
            train_graphs, val_graphs, test_graphs, window=window)

        # Edge feature layout (10D):
        #   [0]   rectangle congestion sum
        #   [1-2] Manhattan dx, dy
        #   [3-9] per-boundary crossing flags (7 XVU3P discontinuities)
        # (label, use_window, feat_idx)  feat_idx=None → no edge features
        configs = [
            ('Full',             True,  list(range(ROUTER_EDGE_DIM))),
            ('No local windows', False, None),
            ('No edge features', True,  None),
        ]

        def make_model(cfg):
            _, use_window, feat_idx = cfg
            edge_dim = len(feat_idx) if feat_idx else 0
            return RouterGNN(3 + window ** 2, hidden_dim, ROUTER_K_HOP,
                             use_window=use_window, edge_dim=edge_dim,
                             layer_type=layer_type)

        def run_one(cfg):
            feat_idx = cfg[2]
            torch.manual_seed(seed)
            model = make_model(cfg)
            routergnn_training.train(model, train_loader,
                                     epochs=epochs, lr=ROUTER_LR,
                                     feat_idx=feat_idx, verbose=False)
            val_m  = routergnn_training.evaluate(model, val_loader,
                                                 feat_idx=feat_idx)
            test_m = routergnn_training.evaluate(model, test_loader,
                                                 feat_idx=feat_idx)
            return model, feat_idx, val_m, test_m

    results = []
    for cfg in configs:
        name = cfg[0]
        _, _, val_m, test_m = run_one(cfg)
        n_params = count_params(make_model(cfg))
        results.append({'name': name, 'params': n_params,
                        'val_r2': val_m['r2'], 'test_r2': test_m['r2'],
                        'test_mse': test_m['mse'], 'test_rmse': test_m['rmse'],
                        'test_mae': test_m['mae']})
        print(f"  [{name}] params={n_params:,}  val R²={val_m['r2']:.4f}  "
              f"test R²={test_m['r2']:.4f}  test MSE={test_m['mse']:.4f}",
              flush=True)

    print()
    print(f"=== {kind.upper()}GNN [{layer_type.upper()}] — {len(test_graphs)} test graphs ===")
    hdr = (f"{'Configuration':28} {'Parameters':>14} {'Val R²':>9} "
           f"{'Test R²':>9} {'Test MSE':>12} {'Test RMSE':>11}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['name']:28} {r['params']:>14,} {r['val_r2']:>9.4f} "
              f"{r['test_r2']:>9.4f} {r['test_mse']:>12.4f} "
              f"{r['test_rmse']:>11.4f}")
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
    parser.add_argument('--layer-type', choices=['gat', 'gcn', 'mpnn'],
                        default='gat',
                        help='GNN layer type for all configs (default: gat)')
    args = parser.parse_args()

    graphs = [tgraph.TGraph(g) for g in args.graphs]
    graphs = [g for g in graphs
              if g.edge_index.shape[1] > 0 and len(g.base_edges) > 1]
    print(f"Loaded {len(graphs)} usable graphs")
    if not graphs:
        return

    if args.model in ('placer', 'both'):
        run_experiment('placer', graphs, args.seed, args.epochs,
                       args.hidden_dim, args.window, args.layer_type)
    if args.model in ('router', 'both'):
        run_experiment('router', graphs, args.seed, args.epochs,
                       args.hidden_dim, args.window, args.layer_type)


if __name__ == '__main__':
    main()
