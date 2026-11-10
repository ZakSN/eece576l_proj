import argparse
import itertools
import os
import sys

import torch
import torch.optim as optim
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError, R2Score

from build_train_test_sets import TGraph
from build_train_test_sets import build_placement_examples
from build_train_test_sets import build_routing_examples

current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
parent_directory = os.path.dirname(current_directory)
mldir = os.path.join(parent_directory, 'ml')
classicaldir = os.path.join(parent_directory, 'classical')

sys.path.insert(0, mldir)
from models import PlacerGNN
from models import RouterGNN
sys.path.remove(mldir)

sys.path.insert(0, classicaldir)
from annealer import simulated_annealing
from manhattan_estim import two_pin_manhattan_wl_pred
sys.path.remove(classicaldir)

def train_model(model, loader, epoch, lr, verbose=False):
    if verbose:
        print("Training Config:",epoch,lr)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    model.train()
    for step in range(1, epoch):
        optimizer.zero_grad()

        for batch in loader:
            out = model(x=batch.x, edge_index=batch.edge_index, edge=batch.edge.T)
            loss = criterion(out.squeeze(), batch.y)

        loss.backward()
        optimizer.step()

        if verbose and step % 10 == 0:
            print(f"Epoch {step:03d} | Loss: {loss.item():.4f}")

    if not verbose:
        return

    model.eval()
    with torch.no_grad():
        print("Training Accuracy:")
        report_stats(out.squeeze(), batch.y)

def test_model(model, loader, name=""):
    for batch in loader:
        pred = model(x=batch.x, edge_index=batch.edge_index, edge=batch.edge.T)

    print(name,"Test Accuracy:")
    report_stats(pred.squeeze(), batch.y, verbose=True)

def report_stats(pred, target, verbose=False):
        mse = MeanSquaredError()(pred, target)
        rmse = torch.sqrt(MeanSquaredError()(pred, target))
        mae = MeanAbsoluteError()(pred, target)
        r2 = R2Score()(pred, target)

        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R²: {r2:.4f}")
        if verbose:
            print("Some Targets:")
            print(target[0:5])
            print("Some Predictions:")
            print(pred[0:5])
        print()


def main():
    parser = argparse.ArgumentParser(description="Read entire dataset's worth of npz files, and report some statistics (does not build graph in memory)")
    parser.add_argument("graph_files", type=str, nargs='+', help="Path to the graph NPZ files")
    args = parser.parse_args()

    hidden_dim = 8
    num_layers = 2

    def get_examples():
        aug_list = []
        base_list = []

        for gf in args.graph_files:
            tgraph = TGraph(gf)
            aug, base = build_routing_examples(tgraph, 30000, k_hop=num_layers)
            #aug, base = build_routing_examples(tgraph, 400) # 46s
            aug_list.append(aug)
            base_list.append(base)
        return aug_list, base_list

    aug_list, base_list = get_examples()

    train_set = DataLoader(aug_list, batch_size=len(aug_list))
    test_set =  DataLoader(base_list, batch_size=len(base_list))

    model = RouterGNN(input_dim=2, hidden_dim=hidden_dim, num_layers=num_layers)

    train_model(model, train_set, 500, 0.001, verbose=True)

    val_aug, val_base = get_examples()

    test_model(model, val_aug, name="RouterGNN Validate")

    test_model(model, test_set, name="RouterGNN")
    test_model(two_pin_manhattan_wl_pred, test_set, name="Mahattan")

if __name__ == '__main__':
    main()
