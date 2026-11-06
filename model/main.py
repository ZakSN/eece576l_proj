import argparse
import itertools

from models import PlacerGNN
from models import RouterGNN
from tgraph import TGraph

import torch
import torch.optim as optim
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError, R2Score

from annealer import simulated_annealing

def train_PlacerGNN(batch_list, test, max_epoch, lr, hidden_dim, num_layers, verbose=False):
    print("Config:",max_epoch,lr,hidden_dim,num_layers)
    
    loader = DataLoader(batch_list, batch_size=len(batch_list), shuffle=True)

    model = PlacerGNN(coord_dim=2, hidden_dim=hidden_dim, num_layers=num_layers)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    model.train()
    for epoch in range(1, max_epoch):
        optimizer.zero_grad()

        for batch in loader:
            out = model(batch.x, batch.edge_index)                                                                   
            loss = criterion(out[batch.train_node_mask], batch.y[batch.train_node_mask])

        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f}")

    pred = model(x=test.x, edge_index=test.edge_index)
    test_pred = pred[test.test_node_mask]
    test_target = test.y[test.test_node_mask]

    if verbose:
        print("Some Predicted Nodes:\n",test_pred[0:5])
        print("Real Nodes:          \n",test_target[0:5])
        print("target dimensions:   \n",test_target.shape)

    mse = MeanSquaredError()(test_pred, test_target)
    rmse = torch.sqrt(MeanSquaredError()(test_pred, test_target))
    mae = MeanAbsoluteError()(test_pred, test_target)
    r2 = R2Score()(test_pred, test_target)

    if verbose:
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R²: {r2:.4f}")

    num_params = sum(p.numel() for p in model.parameters())

    if verbose:
        print("Parameters:",num_params)

    return (float(mse.detach().item()),
            float(rmse.detach().item()),
            float(mae.detach().item()),
            float(r2.detach().item()),
            float(loss.detach().item()),
            num_params)


def train_RouterGNN(data, max_epoch, lr, hidden_dim, num_layers, verbose=False, annealed=None):
    print("Config:",max_epoch,lr,hidden_dim,num_layers)
    model = RouterGNN(input_dim=2, hidden_dim=hidden_dim, num_layers=num_layers)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    model.train()
    for epoch in range(1, max_epoch):
        optimizer.zero_grad()
        pred = model(x=data.x, edge_index=data.edge_index, edge=data.edge_index)

        train_edge_mask = data.train_edge_mask
        train_pred = pred[train_edge_mask].squeeze()
        train_target = data.y[train_edge_mask].squeeze()

        loss = criterion(train_pred, train_target)

        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f}")


    pred = model(x=data.x, edge_index=data.edge_index, edge=data.edge_index)
    test_edge_mask = ~data.train_edge_mask
    test_pred = pred[test_edge_mask].squeeze()
    test_target = data.y[test_edge_mask].squeeze()

    if verbose:
        print("Some Predicted WLs:",test_pred[0:5])
        print("Real WLs:          ",test_target[0:5])

    mse = MeanSquaredError()(test_pred, test_target)
    rmse = torch.sqrt(MeanSquaredError()(test_pred, test_target))
    mae = MeanAbsoluteError()(test_pred, test_target)
    r2 = R2Score()(test_pred, test_target)

    if verbose:
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R²: {r2:.4f}")

    num_params = sum(p.numel() for p in model.parameters())

    if verbose:
        print("Parameters:",num_params)
    
    if verbose:
        print("Running Manhattan Prediction")
        manhattan2 = two_pin_manhattan_wl_pred(data.edge_index, data.x)
        manhattan2_pred = manhattan2[test_edge_mask].squeeze()

        mse = MeanSquaredError()(manhattan2_pred, test_target)
        rmse = torch.sqrt(MeanSquaredError()(manhattan2_pred, test_target))
        mae = MeanAbsoluteError()(manhattan2_pred, test_target)
        r2 = R2Score()(manhattan2_pred, test_target)

        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R²: {r2:.4f}")

    if verbose:
        print("test on annealed graph")
        pred = model(x=annealed.x, edge_index=annealed.edge_index, edge=annealed.edge_index)
        test_edge_mask = ~data.train_edge_mask
        test_pred = pred[test_edge_mask].squeeze()
        test_target = data.y[test_edge_mask].squeeze()

        mse = MeanSquaredError()(test_pred, test_target)
        rmse = torch.sqrt(MeanSquaredError()(test_pred, test_target))
        mae = MeanAbsoluteError()(test_pred, test_target)
        r2 = R2Score()(test_pred, test_target)

        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R²: {r2:.4f}")


    return (float(mse.detach().item()),
            float(rmse.detach().item()),
            float(mae.detach().item()),
            float(r2.detach().item()),
            float(loss.detach().item()),
            num_params)

def two_pin_manhattan_wl_pred(edge_index, x):
    src = edge_index[0]
    trg = edge_index[1]

    src_pos = x[src][:]
    trg_pos = x[trg][:]

    delta = torch.abs(src_pos - trg_pos)
    manhattan = delta.sum(1)

    '''
    print("edges:\n",edge_index[0:5])
    print("src_pos:\n",src_pos[0:5])
    print("trg_pos:\n",trg_pos[0:5])
    print("manhattan:\n",manhattan[0:5])
    '''

    return manhattan

def routerGNN_grid_search(data):
    max_epoch = 300
    lr = 0.001
    hidden_dim = [8, 16, 32, 64, 128]
    num_layers = [1, 2, 4, 8]
    hyperparameter_grid = list(itertools.product(hidden_dim, num_layers))
    grid = [
        (max_epoch, lr, h, l) for h, l in itertools.product(hidden_dim, num_layers)
    ]

    config_results = []

    for g in grid:
        results = train_RouterGNN(data, *g, verbose=False)
        config_results.append((*results, *g))

    # Extract column headers
    headers = ["max_epoch", "lr", "hidden_dim", "num_layers", "MSE", "RMSE", "MAE", "R²", "Loss", "Params"]

    # Prepare rows
    rows = []
    for mse, rmse, mae, r2, loss, num_params, max_epoch, lr, h, l in config_results:
        rows.append([
            max_epoch,
            f"{lr:.6f}",
            h,
            l,
            f"{mse:.4f}",
            f"{rmse:.4f}",
            f"{mae:.4f}",
            f"{r2:.4f}",
            f"{loss:.4f}",
            f"{num_params:,}"
        ])

    # Compute column widths (with padding)
    col_widths = []
    for i, header in enumerate(headers):
        max_len = len(header)
        for row in rows:
            max_len = max(max_len, len(str(row[i])))
        col_widths.append(max_len + 2)  # +2 for padding

    # Print header
    header_line = "".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    print(header_line)
    print("-" * len(header_line))

    # Print rows
    for row in rows:
        line = "".join(str(val).ljust(col_widths[i]) for i, val in enumerate(row))
        print(line)

def main():
    parser = argparse.ArgumentParser(description="Read entire dataset's worth of npz files, and report some statistics (does not build graph in memory)")
    parser.add_argument("graph_files", type=str, nargs='+', help="Path to the graph NPZ files")
    args = parser.parse_args()

    example = TGraph(args.graph_files[0])

    '''
    # most performant: 128 1
    # best accuracy/param: 8 1
    #routerGNN_grid_search(data)

    # ok tradeoff point:
    '''

    batch_list, test = example.build_pgnn_train_batch(batch_size=50, u_node_size=10)
    '''
    train_PlacerGNN(batch_list, test, 1000, 0.01, hidden_dim=8, num_layers=2, verbose=True)
    '''
    
    max_x = 250
    max_y = 250
    result = simulated_annealing(test.x,
        test.edge_index, max_x, max_y, max_iterations=1000, verbose=True)

    data = example.build_train_test_set_rgnn()
    annealed = data.clone()
    annealed.x = result

    train_RouterGNN(data, 500, 0.001, 32, 2, verbose=True, annealed=annealed)

if __name__ == '__main__':
    main()
