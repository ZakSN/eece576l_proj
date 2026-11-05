import argparse
import itertools

from models import RouterGNN
from tgraph import TGraph

import torch
import torch.optim as optim
import torch.nn as nn
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError, R2Score

def train_RouterGNN(data, max_epoch, lr, hidden_dim, num_layers, verbose=False):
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

    return (float(mse), float(rmse), float(mae), float(r2), float(loss.detach().item()), num_params)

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
    grid_search on regex_coporocessor_6_1
    max_epoch  lr        hidden_dim  num_layers  MSE       RMSE     MAE     R²      Loss      Params
    ---------------------------------------------------------------------------------------------------
    300        0.001000  8           1           132.9758  11.5315  6.6879  0.8672  136.5909  417
    300        0.001000  8           2           121.5690  11.0258  5.9424  0.8786  122.6198  833
    300        0.001000  8           4           106.7696  10.3329  6.0304  0.8934  108.0124  1,665
    300        0.001000  8           8           145.0461  12.0435  6.7753  0.8551  142.2684  3,329
    300        0.001000  16          1           81.1196   9.0066   4.8844  0.9190  81.6319   1,473
    300        0.001000  16          2           89.9542   9.4844   5.5573  0.9102  89.3157   3,073
    300        0.001000  16          4           100.0644  10.0032  5.8737  0.9001  97.7908   6,273
    300        0.001000  16          8           94.5644   9.7244   5.4268  0.9056  89.6492   12,673
    300        0.001000  32          1           83.0272   9.1119   5.4870  0.9171  87.3895   5,505
    300        0.001000  32          2           65.0920   8.0680   4.5272  0.9350  66.0957   11,777
    300        0.001000  32          4           55.3643   7.4407   4.1948  0.9447  58.1069   24,321
    300        0.001000  32          8           78.6953   8.8710   5.0576  0.9214  77.2202   49,409
    300        0.001000  64          1           55.6696   7.4612   4.3450  0.9444  57.5989   21,249
    300        0.001000  64          2           71.9026   8.4795   5.0971  0.9282  72.0267   46,081
    300        0.001000  64          4           61.9815   7.8728   4.5254  0.9381  61.7693   95,745
    300        0.001000  64          8           84.4416   9.1892   5.2080  0.9157  78.7537   195,073
    300        0.001000  128         1           51.4767   7.1747   4.3997  0.9486  49.4076   83,457
    300        0.001000  128         2           60.7690   7.7954   4.6361  0.9393  65.5320   182,273
    300        0.001000  128         4           68.2047   8.2586   4.4958  0.9319  63.5588   379,905
    300        0.001000  128         8           81.5642   9.0313   5.2552  0.9185  83.8977   775,169
    '''
    # most performant: 128 1
    # best accuracy/param: 8 1
    #routerGNN_grid_search(example.data)

    # ok tradeoff point:
    train_RouterGNN(example.data, 1000, 0.001, 16, 2, verbose=True)

if __name__ == '__main__':
    main()
