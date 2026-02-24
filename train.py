import argparse
import math
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wrte_pipeline import build_wrte_dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rmse(pred: torch.Tensor, y: torch.Tensor) -> float:
    return math.sqrt(torch.mean((pred - y) ** 2).item())

def make_tensors(dataset):
    xs = [x for (x, _) in dataset]
    ys = [y for (_, y) in dataset]
    X = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.float32).view(-1, 1)
    return X, y

def train():
    train_data, means, stds = build_wrte_dataset(
        csv_path="inputs/fantasy_data_wr_te.csv",
        start_year=2000,
        end_year=2019,
    )
    val_data, _, _ = build_wrte_dataset(
        csv_path="inputs/fantasy_data_wr_te.csv",
        start_year=2020,
        end_year=2022,
        means=means,
        stds=stds,
    )

    X_train, y_train = make_tensors(train_data)
    X_val, y_val = make_tensors(val_data)

    input_size = X_train.shape[1]

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=256,
        shuffle=True,
        drop_last=False,
    )

    n = nn.Sequential(
        nn.Linear(input_size, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    optimizer = torch.optim.Adam(n.parameters(), lr=0.001)
    loss_fn = nn.SmoothL1Loss(beta=25.0) 

    best_val_rmse = float("inf")
    best_state = None
    patience = 200
    bad_epochs = 0
    max_epochs = 1_000
    for epoch in range(max_epochs):
        # ---- TRAIN ----
        n.train()
        for xb, yb in train_loader:
            # forward pass
            predictions = n(xb)

            # calculate loss
            loss = loss_fn(predictions, yb)

            # backward pass
            optimizer.zero_grad()
            loss.backward()

            # gradient descent
            optimizer.step()

        # ---- VALIDATE ----
        n.eval()
        with torch.no_grad():
            val_pred = n(X_val)
            val_rmse = rmse(val_pred, y_val)

        print(f"epoch={epoch:03d} val_rmse={val_rmse:.3f}")

        # ---- EARLY STOPPING ----
        if val_rmse < best_val_rmse - 1e-4:
            best_val_rmse = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in n.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch}, best_val_rmse={best_val_rmse:.3f}")
                break

    # Apply correction to final layer bias given test data set
    # with torch.no_grad():
    #     bias_correction = 4.6
    #     n[-1].bias += bias_correction

    # Restore best checkpoint and save
    n.load_state_dict(best_state)
    torch.save({
        "model_state": n.state_dict(),
        "mu": means,
        "sigma": stds,
    }, "fantasy_wrte_model.pt")
    print("Saved model. Best val RMSE:", best_val_rmse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train fantasy football MLP")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()
    set_seed(args.seed)
    train()
