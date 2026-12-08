import os
import sys

import torch
import torch.optim as optim
import torch.nn as nn
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError, R2Score

import tgraph
import build_train_test_sets
from routergnn_dataprep import convert_to_dataset

current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
parent_directory = os.path.dirname(current_directory)
mldir = os.path.join(parent_directory, 'ml')
classicaldir = os.path.join(parent_directory, 'classical')

sys.path.insert(0, mldir)
from models import RouterGNN
sys.path.remove(mldir)

sys.path.insert(0, classicaldir)
from manhattan_estim import two_pin_manhattan_wl_pred
sys.path.remove(classicaldir)

def train_model(model, loader, epoch, lr, name):
    print("Training Config:",epoch,lr)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()

    for step in range(1, epoch):

        total_loss = 0
        for batch in loader:
            optimizer.zero_grad()
            out = model(x=batch.x,
                        edge_index=batch.edge_index,
                        edge=batch.edge.T
                       )
            per_edge = nn.MSELoss(reduction='none')(out.squeeze(), batch.y)
            loss = (per_edge * batch.weight).sum() / batch.num_graphs
            total_loss += loss.item()

            loss.backward()
            optimizer.step()

        if step % 10 == 0:
            print(f"Epoch {step:03d} | Loss: {total_loss:.4f}")

    model.eval()
    test_model(model, loader, name=name)

def test_model(model, loader, name=""):
    if hasattr(model, 'eval'):
        model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for batch in loader:
            pred = model(x=batch.x,
                         edge_index=batch.edge_index,
                         edge=batch.edge.T
                        )
            preds.append(pred.squeeze())
            tgts.append(batch.y)
    pred = torch.cat(preds)
    tgt  = torch.cat(tgts)
    print(name,"Accuracy:")
    report_stats(pred, tgt, verbose=True)

def report_stats(pred, target, verbose=False):
        # flatten so metrics work for both 1-D router output and 2-D placer output
        flat_pred   = pred.flatten()
        flat_target = target.flatten()
        mse  = MeanSquaredError()(flat_pred, flat_target)
        rmse = torch.sqrt(mse)
        mae  = MeanAbsoluteError()(flat_pred, flat_target)
        r2   = R2Score()(flat_pred, flat_target)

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
    hidden_dim = 32
    num_layers = 2
    local_congestion_window = 5

    graphs = tgraph.main(print_histo=False)
    print()
    train, validate, test = build_train_test_sets.main(graphs,
                                                       convert_to_dataset,
                                                       augment=False,
                                                       K=local_congestion_window,
                                                       k_hop=num_layers)
    print()

    model = RouterGNN(input_dim=2 + local_congestion_window**2,
                      hidden_dim=hidden_dim,
                      num_layers=num_layers)

    train_model(model, train, 500, 0.001, "RouterGNN Train")

    test_model(model, validate, "RouterGNN Validate")

    test_model(model, test, "RouterGNN Test")

    test_model(two_pin_manhattan_wl_pred, test, "Manhattan Test")

if __name__ == "__main__":
    main()
