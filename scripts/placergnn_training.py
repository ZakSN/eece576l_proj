"""
placergnn_training.py — single source of truth for PlacerGNN training.

Public API (used by experimental scripts):
    make_loaders_from_split(train, val, test, window=WINDOW_K)
    make_loaders(graphs, seed, window=WINDOW_K)
    train(model, loader, epochs=PLACER_EPOCHS, lr=PLACER_LR, verbose=True)
    evaluate(model, loader, verbose=False)  -> dict {r2, mse, rmse, mae}
    report(metrics, name="")

Usage (standalone):
    python scripts/placergnn_training.py <graph_files...> [--seed S] [--epochs N]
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
from models import PlacerGNN
sys.path.pop(0)

sys.path.insert(0, os.path.join(_ROOT, 'classical'))
from khop_placed_mean import khop_placed_mean_pred, make_khop_pred
sys.path.pop(0)

sys.path.insert(0, _DIR)
import tgraph
import placergnn_dataprep
from data_split import stratified_split, print_split_counts
from config import (
    HIDDEN_DIM, WINDOW_K,
    MAX_X, MAX_Y,
    PLACER_LR, PLACER_EPOCHS, PLACER_K_HOP,
)


# ── DataLoader construction ───────────────────────────────────────────────

def _count_usable(graphs):
    """Count graphs that will survive placergnn_dataprep's filter (u_nodes > 0)."""
    return sum(1 for g in graphs if g.u_nodes.shape[0] > 0)


def make_loaders_from_split(train_graphs, val_graphs, test_graphs,
                            window=WINDOW_K):
    """Build train/val/test DataLoaders from pre-split TGraph lists.

    Batch size is derived from the actual post-filter training set size to
    avoid the pre-filter miscalibration in the old build_train_test_sets.
    """
    n_train    = _count_usable(train_graphs)
    batch_size = max(1, n_train // 3)

    kw = dict(k_hop=PLACER_K_HOP, K=window)
    train_loader = placergnn_dataprep.convert_to_dataset(
        train_graphs, batch_size, True,  **kw)
    val_loader   = placergnn_dataprep.convert_to_dataset(
        val_graphs,   batch_size, False, **kw)
    test_loader  = placergnn_dataprep.convert_to_dataset(
        test_graphs,  batch_size, False, **kw)

    n_actual = len(train_loader.dataset)
    print(f"Batch size: {batch_size}  ({n_actual} training graphs after filtering)")
    return train_loader, val_loader, test_loader


def make_loaders(graphs, seed, window=WINDOW_K):
    """Stratified split + DataLoader construction.  For standalone use."""
    train_graphs, val_graphs, test_graphs = stratified_split(graphs, seed=seed)
    return make_loaders_from_split(train_graphs, val_graphs, test_graphs,
                                   window=window)


# ── Training loop ─────────────────────────────────────────────────────────

def train(model, loader, epochs=PLACER_EPOCHS, lr=PLACER_LR, verbose=True):
    """Train PlacerGNN.  Owns its own Adam optimizer.

    Ctrl-C interrupts cleanly: the model is left in eval mode at the last
    completed epoch.
    """
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    step = 0
    try:
        for step in range(1, epochs):
            total_loss = 0.0
            for batch in loader:
                optimizer.zero_grad()
                out  = model(x=batch.x, edge_index=batch.edge_index)
                pred = out[batch.u_nodes]
                trg  = batch.y[batch.u_nodes]
                loss = nn.MSELoss()(pred, trg)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if verbose and step % 10 == 0:
                print(f"Epoch {step:03d} | Loss: {total_loss:.4f}")
    except KeyboardInterrupt:
        print(f"\nInterrupted at epoch {step} — evaluating current model...")
    model.eval()


# ── Evaluation ────────────────────────────────────────────────────────────

def evaluate(model, loader, verbose=False, name=""):
    """Evaluate PlacerGNN on a DataLoader.

    Returns dict {r2, mse, rmse, mae}.  When verbose=True, prints a
    formatted section with metrics and sample target/predicted coordinates.
    name sets the section header (only shown when verbose=True).
    """
    if isinstance(model, nn.Module):
        model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(x=batch.x, edge_index=batch.edge_index)
            p = out[batch.u_nodes]
            t = batch.y[batch.u_nodes]
            # Denormalise using per-graph stats stored in GraphData
            c_mean = batch.coord_mean[batch.u_nodes]   # (U, 2)
            c_std  = batch.coord_std[batch.u_nodes]    # (U, 2)
            p = p * c_std + c_mean
            t = t * c_std + c_mean
            # Clamp predictions to valid chip coordinate range
            p[:, 0] = p[:, 0].clamp(0, MAX_X)
            p[:, 1] = p[:, 1].clamp(0, MAX_Y)
            preds.append(p)
            tgts.append(t)
    pred = torch.cat(preds)
    tgt  = torch.cat(tgts)

    flat_pred = pred.flatten()
    flat_tgt  = tgt.flatten()
    mse  = float(MeanSquaredError()(flat_pred, flat_tgt))
    rmse = math.sqrt(mse)
    mae  = float(MeanAbsoluteError()(flat_pred, flat_tgt))
    r2   = float(R2Score()(flat_pred, flat_tgt))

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
        for row in tgt[:3]:
            print(f"    {row.tolist()}")
        print("  Some Predictions:")
        for row in pred[:3]:
            print(f"    {[round(v, 2) for v in row.tolist()]}")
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
    parser.add_argument('--epochs', type=int, default=PLACER_EPOCHS)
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
    model = PlacerGNN(input_dim, args.hidden_dim, num_layers=2)

    print(f"Training PlacerGNN ({args.epochs} epochs, lr={PLACER_LR})")
    train(model, train_loader, epochs=args.epochs, lr=PLACER_LR, verbose=True)
    print()

    evaluate(model, train_loader, verbose=True, name="PlacerGNN Train")
    evaluate(model, val_loader,   verbose=True, name="PlacerGNN Val")
    evaluate(model, test_loader,  verbose=True, name="PlacerGNN Test")
    for k in [1, 2, 3]:
        evaluate(make_khop_pred(k), test_loader, verbose=True,
                 name=f"{k}-hop Placed Mean Baseline (Test)")


if __name__ == '__main__':
    main()
