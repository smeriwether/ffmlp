import math

import torch
from torch import nn

from wrte_pipeline import build_wrte_dataset


def make_tensors(dataset):
    xs = [x for (x, _) in dataset]
    ys = [y for (_, y) in dataset]
    X = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.float32).view(-1, 1)
    return X, y

def predict():
    ckpt = torch.load("fantasy_wrte_model.pt")
    mu = ckpt["mu"]
    sigma = ckpt["sigma"]

    test_data, _, _ = build_wrte_dataset(
        csv_path="inputs/fantasy_data_wr_te.csv",
        start_year=2023,
        end_year=2024,
        means=mu,
        stds=sigma,
    )

    X_test, y_test = make_tensors(test_data)

    n = nn.Sequential(
        nn.Linear(X_test.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

    n.load_state_dict(ckpt["model_state"])

    n.eval()

    with torch.no_grad():
        pred = n(X_test)

    # Calculate metrics
    mse = torch.mean((pred - y_test) ** 2).item()
    rmse = math.sqrt(mse)
    mae = torch.mean(torch.abs(pred - y_test)).item()
    ss_res = torch.sum((y_test - pred) ** 2).item()
    ss_tot = torch.sum((y_test - torch.mean(y_test)) ** 2).item()
    r2 = 1 - (ss_res / ss_tot)

    print(f"Test samples: {len(test_data)}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"R²: {r2:.4f}")
    print(f"Mean actual: {y_test.mean().item():.2f}")
    print(f"Mean predicted: {pred.mean().item():.2f}")


predict()
