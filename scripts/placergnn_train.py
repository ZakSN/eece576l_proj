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

    model.train()

    for step in range(1, epoch):

        total_loss = 0
        for batch in loader:
            optimizer.zero_grad()
            out = model(x=batch.x,
                        edge_index=batch.edge_index,
                        cmap=batch.cmap,
                        batch=batch.batch,
                        full_com=getattr(batch, 'full_com', None),
                       )
            pred = out[batch.u_nodes]
            trg  = batch.y[batch.u_nodes]
            loss = nn.MSELoss()(pred, trg)
            total_loss += loss.item()

            loss.backward()
            optimizer.step()

        if step % 10 == 0:
            print(f"Epoch {step:03d} | Loss: {total_loss:.4f}")

    model.eval()
    test_model(model, loader, name=name)

def test_model(model, loader, name=""):
    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for batch in loader:
            pred = model(x=batch.x,
                         edge_index=batch.edge_index,
                         cmap=batch.cmap,
                         batch=batch.batch,
                         full_com=getattr(batch, 'full_com', None),
                        )
            preds.append(pred[batch.u_nodes])
            tgts.append(batch.y[batch.u_nodes])
    pred = torch.cat(preds)
    tgt  = torch.cat(tgts)
    print(name,"Accuracy:")
    report_stats(pred, tgt, verbose=True)


def main():
    K          = 5
    hidden_dim = 32
    num_layers = 3
    input_dim  = 3 + K ** 2

    graphs = tgraph.main(print_histo=False)
    print()
    train, validate, test = build_train_test_sets.main(graphs,
                                                       convert_to_dataset,
                                                       k_hop=num_layers,
                                                       K=K,
                                                      )
    print()

    model = PlacerGNN(input_dim, hidden_dim, num_layers)

    train_model(model, train, 500, 0.01, "RouterGNN Train")

    test_model(model, validate, "RouterGNN Validate")

    test_model(model, test, "RouterGNN Test")

    #test_model(simulated_annealing, test, "Annealer Test")

if __name__ == "__main__":
    main()
