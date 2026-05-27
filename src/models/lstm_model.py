"""Minimal PyTorch LSTM classifier for ISPU time-series.

We slide a length-N window over each station's history; the model predicts the
ISPU category of the **next** day. Inputs are standardized using train-set
statistics so the same scaler is reusable at inference time.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 96,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        # Take the last time step as the sequence representation.
        return self.head(out[:, -1, :])


def make_sequences(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    seq_len: int,
    mu: np.ndarray | None = None,
    sd: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Build (X, y) sliding-window tensors per station.

    Returns standardization statistics; pass them back in for the validation /
    inference set to avoid leakage.
    """
    df = df.sort_values(["station", "date"]).reset_index(drop=True)
    X_chunks, y_chunks = [], []
    for _, g in df.groupby("station"):
        arr = g[list(feature_cols)].fillna(0).to_numpy(dtype=np.float32)
        targets = g["target"].astype(int).to_numpy()
        if len(arr) <= seq_len:
            continue
        for i in range(seq_len, len(arr)):
            X_chunks.append(arr[i - seq_len:i])
            y_chunks.append(targets[i])
    if not X_chunks:
        empty_X = torch.empty((0, seq_len, len(feature_cols)))
        return empty_X, torch.empty((0,), dtype=torch.long), np.zeros(len(feature_cols)), np.ones(len(feature_cols))

    X = np.stack(X_chunks)
    y = np.array(y_chunks, dtype=np.int64)

    if mu is None or sd is None:
        flat = X.reshape(-1, X.shape[-1])
        mu = flat.mean(axis=0)
        sd = flat.std(axis=0) + 1e-6
    X = (X - mu) / sd

    return torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y), mu, sd


def train_lstm(
    model: LSTMClassifier,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_valid: torch.Tensor,
    y_valid: torch.Tensor,
    *,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    class_weights: torch.Tensor | None = None,
    device: str = "cpu",
) -> dict[str, list[float]]:
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)

    train_dl = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    valid_dl = DataLoader(TensorDataset(X_valid, y_valid), batch_size=batch_size, shuffle=False)

    history = {"train_loss": [], "valid_loss": []}
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(train_dl.dataset)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb in valid_dl:
                xb, yb = xb.to(device), yb.to(device)
                va_loss += loss_fn(model(xb), yb).item() * xb.size(0)
        va_loss /= max(1, len(valid_dl.dataset))

        history["train_loss"].append(tr_loss)
        history["valid_loss"].append(va_loss)
        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:2d}: train={tr_loss:.4f}  valid={va_loss:.4f}")
    return history


def predict_lstm(model: LSTMClassifier, X: torch.Tensor, device: str = "cpu") -> np.ndarray:
    model.eval().to(device)
    with torch.no_grad():
        logits = model(X.to(device))
        return logits.argmax(dim=1).cpu().numpy()
