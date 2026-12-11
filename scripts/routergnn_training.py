"""
routergnn_training.py — single source of truth for RouterGNN training.

Public API (used by experimental scripts):
    make_loaders_from_split(train, val, test, window=WINDOW_K)
    make_loaders(graphs, seed, window=WINDOW_K)
    train(model, loader, epochs=ROUTER_EPOCHS, lr=ROUTER_LR,
          feat_idx=None, verbose=True)
    evaluate(model, loader, feat_idx=None, verbose=False) -> dict {r2, mse, rmse, mae}
    report(metrics, name="")

feat_idx selects a subset of edge-feature columns (used by ablation experiments).
Passing feat_idx=None uses all edge features (normal operation).

Usage (standalone):
    python scripts/routergnn_training.py <graph_files...> [--seed S] [--epochs N]
"""

import os
import sys
import math
import random
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError, R2Score

_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)

sys.path.insert(0, os.path.join(_ROOT, 'ml'))
from models import RouterGNN
sys.path.pop(0)

sys.path.insert(0, os.path.join(_ROOT, 'classical'))
from manhattan_estim import two_pin_manhattan_wl_pred
sys.path.pop(0)

sys.path.insert(0, _DIR)
import tgraph
import routergnn_dataprep
from data_split import stratified_split, print_split_counts
from config import (
    HIDDEN_DIM, WINDOW_K,
    ROUTER_LR, ROUTER_EPOCHS, ROUTER_K_HOP, ROUTER_EDGE_DIM,
)


# ── DataLoader construction ───────────────────────────────────────────────

def _count_usable(graphs):
    """Count graphs that will survive routergnn_dataprep's filter (u_edges > 0)."""
    return sum(1 for g in graphs if g.u_edges.shape[0] > 0)


def _select_edge_attr(batch, feat_idx):
    """Slice target_edge_attr to the requested feature columns, or return None."""
    tea = getattr(batch, 'target_edge_attr', None)
    if tea is None or not feat_idx:
        return None
    return tea[:, feat_idx]


def make_loaders_from_split(train_graphs, val_graphs, test_graphs,
                            window=WINDOW_K):
    """Build train/val/test DataLoaders from pre-split TGraph lists.

    Batch size is derived from the actual post-filter training set size.
    The train loader uses a WeightedRandomSampler (created inside
    routergnn_dataprep) so every graph family contributes equally per epoch.
    """
    n_train    = _count_usable(train_graphs)
    batch_size = max(1, n_train // 3)

    kw = dict(augment=False, K=window, k_hop=ROUTER_K_HOP)
    train_loader = routergnn_dataprep.convert_to_dataset(
        train_graphs, batch_size, True,  **kw)
    val_loader   = routergnn_dataprep.convert_to_dataset(
        val_graphs,   batch_size, False, **kw)
    test_loader  = routergnn_dataprep.convert_to_dataset(
        test_graphs,  batch_size, False, **kw)

    n_actual = len(train_loader.dataset)
    print(f"Batch size: {batch_size}  ({n_actual} training graphs after filtering)")
    return train_loader, val_loader, test_loader


def make_loaders(graphs, seed, window=WINDOW_K):
    """Stratified split + DataLoader construction.  For standalone use."""
    train_graphs, val_graphs, test_graphs = stratified_split(graphs, seed=seed)
    return make_loaders_from_split(train_graphs, val_graphs, test_graphs,
                                   window=window)


# ── Denormalisation ───────────────────────────────────────────────────────

def denorm_clamp(pred, y_std, y_mean):
    """Denormalise and clamp RouterGNN predictions to non-negative values.

    RouterGNN trains in per-graph normalised space; this reverses that
    normalisation and enforces the physical constraint that wirelengths
    cannot be negative.
    """
    return (pred * y_std + y_mean).clamp(min=0)


# ── Training loop ─────────────────────────────────────────────────────────

def train(model, loader, epochs=ROUTER_EPOCHS, lr=ROUTER_LR,
          feat_idx=None, verbose=True):
    """Train RouterGNN.  Owns its own Adam optimizer.

    feat_idx: optional list of edge-feature column indices to use
              (ablation experiments pass a subset; None = all features).
    Ctrl-C interrupts cleanly.
    """
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    step = 0
    try:
        for step in range(1, epochs):
            total_loss = 0.0
            for batch in loader:
                optimizer.zero_grad()
                out = model(x=batch.x,
                            edge_index=batch.edge_index,
                            edge=batch.edge.T,
                            edge_attr=getattr(batch, 'edge_attr', None),
                            target_edge_attr=_select_edge_attr(batch, feat_idx))
                loss = nn.MSELoss()(out.squeeze(), batch.y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if verbose and step % 10 == 0:
                print(f"Epoch {step:03d} | Loss: {total_loss:.4f}")
    except KeyboardInterrupt:
        print(f"\nInterrupted at epoch {step} — evaluating current model...")
    model.eval()


# ── Evaluation ────────────────────────────────────────────────────────────

def evaluate(model, loader, feat_idx=None, verbose=False, name=""):
    """Evaluate RouterGNN (or the Manhattan baseline) on a DataLoader.

    Handles both learned models (nn.Module, with per-graph denormalisation)
    and the Manhattan baseline (plain callable, no denorm).

    Returns dict {r2, mse, rmse, mae}.  When verbose=True, prints a
    formatted section with metrics and sample targets/predictions.
    name sets the section header (only shown when verbose=True).
    """
    is_learned = isinstance(model, nn.Module)
    if is_learned:
        model.eval()

    preds, tgts = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(x=batch.x,
                        edge_index=batch.edge_index,
                        edge=batch.edge.T,
                        edge_attr=getattr(batch, 'edge_attr', None),
                        target_edge_attr=_select_edge_attr(batch, feat_idx))
            pred = out.squeeze()
            if is_learned and hasattr(batch, 'y_std'):
                pred = denorm_clamp(pred, batch.y_std, batch.y_mean)
            tgt = getattr(batch, 'y_raw', batch.y)
            preds.append(pred)
            tgts.append(tgt)

    pred = torch.cat(preds)
    tgt  = torch.cat(tgts)

    mse  = float(MeanSquaredError()(pred, tgt))
    rmse = math.sqrt(mse)
    mae  = float(MeanAbsoluteError()(pred, tgt))
    r2   = float(R2Score()(pred, tgt))

    if verbose:
        sep = '─' * 44
        print(sep)
        if name:
            print(f"  {name}")
            print(sep)
        print(f"  R²:   {r2:>10.4f}")
        print(f"  MSE:  {mse:>10.4f}")
        print(f"  RMSE: {rmse:>10.4f}")
        print(f"  MAE:  {mae:>10.4f}")
        print("  Some Targets:")
        print(f"    {tgt[:5].tolist()}")
        print("  Some Predictions:")
        print(f"    {[round(v, 2) for v in pred[:5].tolist()]}")
        print()

    return {'r2': r2, 'mse': mse, 'rmse': rmse, 'mae': mae}


# ── CLI entry point ───────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('graph_files', nargs='+',
                        help='Paths to T-graph .npz files')
    parser.add_argument('--seed', type=int, default=None,
                        help='Split/init seed (default: random, printed to stdout)')
    parser.add_argument('--epochs', type=int, default=ROUTER_EPOCHS)
    parser.add_argument('--hidden-dim', type=int, default=HIDDEN_DIM)
    args = parser.parse_args()

    if args.seed is None:
        seed = random.randint(0, 2**31 - 1)
        print(f"Seed: {seed}")
    else:
        seed = args.seed
    torch.manual_seed(seed)

    graphs = [tgraph.TGraph(g) for g in args.graph_files]
    graphs = [g for g in graphs if g.edge_index.shape[1] > 0 and len(g.base_edges) > 1]
    print(f"Loaded {len(graphs)} usable graphs\n")

    train_graphs, val_graphs, test_graphs = stratified_split(graphs, seed=seed)
    print("Train split:");  print_split_counts(train_graphs)
    print("Val split:");    print_split_counts(val_graphs)
    print("Test split:");   print_split_counts(test_graphs)
    print()

    train_loader, val_loader, test_loader = make_loaders_from_split(
        train_graphs, val_graphs, test_graphs)
    print()

    input_dim = 3 + WINDOW_K ** 2
    feat_idx  = list(range(ROUTER_EDGE_DIM))
    model = RouterGNN(input_dim=input_dim, hidden_dim=args.hidden_dim,
                      num_layers=ROUTER_K_HOP, edge_dim=ROUTER_EDGE_DIM)

    print(f"Training RouterGNN ({args.epochs} epochs, lr={ROUTER_LR})")
    train(model, train_loader, epochs=args.epochs, lr=ROUTER_LR,
          feat_idx=feat_idx, verbose=True)
    print()

    evaluate(model, train_loader, feat_idx=feat_idx, verbose=True,
             name="RouterGNN Train")
    evaluate(model, val_loader,   feat_idx=feat_idx, verbose=True,
             name="RouterGNN Val")
    evaluate(model, test_loader,  feat_idx=feat_idx, verbose=True,
             name="RouterGNN Test")
    evaluate(two_pin_manhattan_wl_pred, test_loader, verbose=True,
             name="Manhattan Baseline (Test)")


if __name__ == '__main__':
    main()
