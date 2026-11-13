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
from histogram import print_ascii_histogram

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

        edgecount = []
        total_loss = 0
        for batch in loader:
            optimizer.zero_grad()
            out = model(x=batch.x, edge_index=batch.edge_index, edge_attr=batch.edge_attr, edge=batch.edge.T)
            edgecount.append(batch.edge.shape[0])
            loss = criterion(out.squeeze(), batch.y)
            total_loss += loss.item()

            loss.backward()
            optimizer.step()

        edgecount = [str(c) for c in edgecount]
        if verbose and step % 10 == 0:
            #print(f"Epoch {step:03d} | Loss: {loss.item():.4f} |"," ".join(edgecount))
            print(f"Epoch {step:03d} | Loss: {total_loss:.4f} |"," ".join(edgecount))

    if not verbose:
        return

    model.eval()
    with torch.no_grad():
        print("Training Accuracy:")
        report_stats(out.squeeze(), batch.y)

def test_model(model, loader, name=""):
    for batch in loader:
        pred = model(x=batch.x, edge_index=batch.edge_index, edge_attr=batch.edge_attr, edge=batch.edge.T)

    print(name,"Accuracy:")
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

def report_dataset_stats(name, dataset):
    graphs = 0
    edges  = 0
    for d in dataset:
        graphs += 1
        edges += len(d.edge)
    print(name,": graphs:",graphs," edges:",edges)

def main():
    parser = argparse.ArgumentParser(description="Read entire dataset's worth of npz files, and report some statistics (does not build graph in memory)")
    parser.add_argument("graph_files", type=str, nargs='+', help="Path to the graph NPZ files")
    args = parser.parse_args()

    hidden_dim = 32
    num_layers = 2

    def get_examples():
        train_list = []
        validate_list = []
        test_list = []

        for gf in args.graph_files:
            tgraph = TGraph(gf)
            train, validate, test = build_routing_examples(tgraph, k_hop=num_layers, subsample_test=True)
            if (train != None):
                train_list.append(train)
                validate_list.append(validate)
                test_list.append(test)
        print_ascii_histogram(torch.cat([t.y for t in test_list],dim=-1))
        return train_list, validate_list, test_list

    train_list, validate_list, test_list = get_examples()
    '''
    use_list = train_list
    #use_list = test_list

    split = int(len(use_list)*0.8)
    train_list = use_list[0:split]
    validate_list = use_list[0:split]
    test_list = use_list[split:-1]
    '''
    report_dataset_stats("Train", train_list)
    report_dataset_stats("Validate", validate_list)
    report_dataset_stats("Test", test_list)

    #train_set    = DataLoader(train_list, batch_size=len(train_list))
    train_set    = DataLoader(train_list, batch_size=50, shuffle=True)
    validate_set = DataLoader(validate_list, batch_size=len(validate_list))
    test_set     = DataLoader(test_list, batch_size=len(test_list))

    model = RouterGNN(input_dim=124, edge_dim=3, hidden_dim=hidden_dim, num_layers=num_layers)

    train_model(model, train_set, 500, 0.01, verbose=True)

    test_model(model, validate_set, name="RouterGNN Validate")

    test_model(model, test_set, name="RouterGNN Test")

    test_model(two_pin_manhattan_wl_pred, test_set, name="Mahattan")

if __name__ == '__main__':
    main()
