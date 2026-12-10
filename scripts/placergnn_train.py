import os
import sys
import torch
import torch.optim as optim
import torch.nn as nn
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError, R2Score

current_file_path = os.path.abspath(__file__)
current_directory = os.path.dirname(current_file_path)
parent_directory = os.path.dirname(current_directory)
mldir = os.path.join(parent_directory, 'ml')
classicaldir = os.path.join(parent_directory, 'classical')

sys.path.insert(0, mldir)
from models import PlacerGNN
sys.path.remove(mldir)

sys.path.insert(0, classicaldir)
from annealer import simulated_annealing
sys.path.remove(classicaldir)

import tgraph
import build_train_test_sets

from placergnn_dataprep import convert_to_dataset
from routergnn_train import report_stats

def train_model(model, loader, epoch, lr, name):
    print("Training Config:",epoch,lr)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-5)

    model.train()

    step = 0
    try:
        for step in range(1, epoch):
            total_loss = 0
            for batch in loader:
                optimizer.zero_grad()
                out = model(x=batch.x, edge_index=batch.edge_index)
                pred = out[batch.u_nodes]
                trg  = batch.y[batch.u_nodes]
                loss = nn.MSELoss()(pred, trg)
                total_loss += loss.item()

                loss.backward()
                optimizer.step()

            scheduler.step(total_loss)
            if step % 10 == 0:
                print(f"Epoch {step:03d} | Loss: {total_loss:.4f}  LR: {optimizer.param_groups[0]['lr']:.2e}")
    except KeyboardInterrupt:
        print(f"\nInterrupted at epoch {step} — evaluating current model state...")

    model.eval()
    test_model(model, loader, name=name)

def test_model(model, loader, name=""):
    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for batch in loader:
            pred = model(x=batch.x, edge_index=batch.edge_index)
            preds.append(pred[batch.u_nodes])
            tgts.append(batch.y[batch.u_nodes])
    pred = torch.cat(preds)
    tgt  = torch.cat(tgts)
    print(name,"Accuracy:")
    report_stats(pred, tgt, verbose=True)


def main():
    K          = 5
    hidden_dim = 32
    num_layers = 2
    input_dim  = 3 + K ** 2

    graphs = tgraph.main(print_histo=False)
    print()
    train, validate, test = build_train_test_sets.main(graphs,
                                                       convert_to_dataset,
                                                       k_hop=3,
                                                       K=K,
                                                      )
    print()

    model = PlacerGNN(input_dim, hidden_dim, num_layers)

    train_model(model, train, 500, 0.01, "PlacerGNN Train")

    test_model(model, validate, "PlacerGNN Validate")

    test_model(model, test, "PlacerGNN Test")

if __name__ == "__main__":
    main()
