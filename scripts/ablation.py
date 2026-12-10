"""
Ablation experiments for the two stage models (report §4.2 and §4.3).

All configs share a single stratified train/val/test split so they are
directly comparable.  Each reports parameter count, val R², test R², MSE,
RMSE, and MAE.

§4.2  PlacerGNN ablations (GAT-based, num_layers=2):
        1. Full          — learnable unknown_pos + is_placed flag (baseline)
        2. Fixed unknown — fixed -1,-1 sentinel instead of learnable unknown_pos
        3. No is_placed  — omit the is_placed binary node feature
        4. MPNN          — replace GAT layers with SimpleGNNLayer (MPNN)

§4.3  RouterGNN edge-feature ablations.
     The RouterGNN experiment runs over TRUE node embeddings (the T-Graph
     coordinates), not coordinates produced by the PlacerGNN.

     Edge features (10D total):
       [0]   rectangle congestion sum
       [1-2] Manhattan distance dx, dy
       [3-9] per-boundary crossing flags (7 XVU3P discontinuities)

     Configs test each component in isolation and in combination, plus
     a use_window=False baseline to verify windows-in-GNN are helpful.

Usage:
    python scripts/ablation.py --model placer --graphs <npz files...> [--epochs 500]
    python scripts/ablation.py --model router --graphs <npz files...> [--epochs 500]
    python scripts/ablation.py --model both   --graphs <npz files...> [--epochs 500]
"""

import os
import sys
import argparse
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError, R2Score

current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
parent_directory = os.path.dirname(current_directory)
mldir = os.path.join(parent_directory, 'ml')

sys.path.insert(0, mldir)
sys.path.insert(0, current_directory)
sys.path.insert(0, parent_directory)

from models import PlacerGNN, RouterGNN
from table2_pipeline import stratified_split, print_split_counts
import tgraph
import placergnn_dataprep
import routergnn_dataprep

MAX_X = 168
MAX_Y = 299
LOCAL_CONGESTION_WINDOW = 5
K_HOP_PLACER = 3
K_HOP_ROUTER = 2
PLACER_LR = 0.01
ROUTER_LR = 0.001


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_loaders(train_graphs, val_graphs, test_graphs, kind, window):
    batch_size = max(1, len(train_graphs) // 3)
    if kind == 'placer':
        conv = placergnn_dataprep.convert_to_dataset
        kw = dict(k_hop=K_HOP_PLACER, K=window)
    else:
        conv = routergnn_dataprep.convert_to_dataset
        kw = dict(augment=False, K=window, k_hop=K_HOP_ROUTER)
    return (conv(train_graphs, batch_size, shuffle=True, **kw),
            conv(val_graphs, batch_size, shuffle=False, **kw),
            conv(test_graphs, batch_size, shuffle=False, **kw))


def _select_edge_attr(batch, feat_idx):
    """Slice target_edge_attr to the requested feature columns, or return None."""
    tea = getattr(batch, 'target_edge_attr', None)
    if tea is None or not feat_idx:
        return None
    return tea[:, feat_idx]


def train_model(model, loader, kind, epochs, lr, feat_idx=None):
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-5)
    model.train()
    for _ in range(1, epochs):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            if kind == 'placer':
                out = model(x=batch.x, edge_index=batch.edge_index)
                pred = out[batch.u_nodes]
                trg = batch.y[batch.u_nodes]
            else:
                out = model(x=batch.x, edge_index=batch.edge_index,
                            edge=batch.edge.T,
                            edge_attr=getattr(batch, 'edge_attr', None),
                            target_edge_attr=_select_edge_attr(batch, feat_idx))
                pred = out.squeeze()
                trg = batch.y
            loss = nn.MSELoss()(pred, trg)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step(total_loss)
    model.eval()


def evaluate(model, loader, kind, feat_idx=None):
    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for batch in loader:
            if kind == 'placer':
                out = model(x=batch.x, edge_index=batch.edge_index)
                p = out[batch.u_nodes]
                t = batch.y[batch.u_nodes]
            else:
                out = model(x=batch.x, edge_index=batch.edge_index,
                            edge=batch.edge.T,
                            edge_attr=getattr(batch, 'edge_attr', None),
                            target_edge_attr=_select_edge_attr(batch, feat_idx))
                p = out.squeeze()
                if hasattr(batch, 'y_std'):
                    p = p * batch.y_std + batch.y_mean
                t = getattr(batch, 'y_raw', batch.y)
            preds.append(p)
            tgts.append(t)
    pred = torch.cat(preds)
    tgt = torch.cat(tgts)
    mse = float(MeanSquaredError()(pred, tgt))
    return {'r2': float(R2Score()(pred, tgt)),
            'mse': mse,
            'rmse': math.sqrt(mse),
            'mae': float(MeanAbsoluteError()(pred, tgt))}


def run_experiment(kind, graphs, seed, epochs, hidden_dim, window):
    train_graphs, val_graphs, test_graphs = stratified_split(graphs, seed=seed)
    train_loader, val_loader, test_loader = build_loaders(
        train_graphs, val_graphs, test_graphs, kind, window)

    if kind == 'placer':
        # (label, learnable_unknown, use_is_placed, use_mpnn)
        configs = [
            ('Full',                  True,  True,  False),
            ('Fixed unknown (-1,-1)', False, True,  False),
            ('No is_placed',          True,  False, False),
            ('MPNN (not GAT)',        True,  True,  True),
        ]
        input_dim_placer = 3 + window ** 2
        def make_model(cfg):
            label, learnable_unknown, use_is_placed, use_mpnn = cfg
            return PlacerGNN(input_dim_placer, hidden_dim, num_layers=2,
                             learnable_unknown=learnable_unknown,
                             use_is_placed=use_is_placed,
                             use_mpnn=use_mpnn)
        lr = PLACER_LR
    else:
        # Edge feature layout (10D):
        #   [0]   rectangle congestion sum
        #   [1-2] Manhattan dx, dy
        #   [3-9] per-boundary crossing flags (7 XVU3P discontinuities)
        # (label, use_window, feat_idx)  feat_idx=None → no edge features
        configs = [
            ('No edge features',    True,  None),
            ('Rectangle only',      True,  [0]),
            ('Manhattan only',      True,  [1, 2]),
            ('Crossing flags only', True,  list(range(3, 10))),
            ('Rect + Manhattan',    True,  [0, 1, 2]),
            ('All edge features',   True,  list(range(10))),
            ('No local windows',    False, None),
        ]
        def make_model(cfg):
            _, use_window, feat_idx = cfg
            edge_dim = len(feat_idx) if feat_idx else 0
            return RouterGNN(3 + window**2, hidden_dim,
                             K_HOP_ROUTER, use_window=use_window, edge_dim=edge_dim)
        lr = ROUTER_LR

    results = []
    for cfg in configs:
        name = cfg[0]
        feat_idx = cfg[2] if kind == 'router' else None
        torch.manual_seed(seed)
        model = make_model(cfg)
        n_params = count_params(model)
        train_model(model, train_loader, kind, epochs, lr, feat_idx=feat_idx)
        val_m = evaluate(model, val_loader, kind, feat_idx=feat_idx)
        test_m = evaluate(model, test_loader, kind, feat_idx=feat_idx)
        results.append({'name': name, 'params': n_params,
                        'val_r2': val_m['r2'], 'test_r2': test_m['r2'],
                        'test_mse': test_m['mse'], 'test_rmse': test_m['rmse'],
                        'test_mae': test_m['mae']})
        print(f"  [{name}] params={n_params:,}  val R²={val_m['r2']:.4f}  "
              f"test R²={test_m['r2']:.4f}  test MSE={test_m['mse']:.4f}", flush=True)

    print()
    print(f"=== {kind.upper()}GNN — {len(test_graphs)} test graphs ===")
    hdr = f"{'Configuration':28} {'Parameters':>14} {'Val R²':>9} {'Test R²':>9} {'Test MSE':>12} {'Test RMSE':>11}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['name']:28} {r['params']:>14,} {r['val_r2']:>9.4f} "
              f"{r['test_r2']:>9.4f} {r['test_mse']:>12.4f} {r['test_rmse']:>11.4f}")
    print()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graphs', nargs='+', help='Path(s) to T-Graph .npz files')
    parser.add_argument('--model', choices=['placer', 'router', 'both'], default='both')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden-dim', type=int, default=32)
    parser.add_argument('--window', type=int, default=LOCAL_CONGESTION_WINDOW,
                        help='Local congestion window size K (router)')
    args = parser.parse_args()

    # Load graphs, dropping graphs with no labelled base edges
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