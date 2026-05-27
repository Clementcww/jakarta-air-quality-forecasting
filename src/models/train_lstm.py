"""Train the LSTM sequence classifier (see ``lstm_model.py``)."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import DATA_PROCESSED, MODELS_DIR
from ..utils.evaluation import evaluate, scores_to_dataframe
from .lstm_model import LSTMClassifier, make_sequences, predict_lstm, train_lstm

warnings.filterwarnings("ignore")

SEQ_LEN = 14
# Sequence inputs: weather + calendar + NDVI only — *not* same-day pollutants
# (those would leak the target).
FEATURE_COLS_BASE = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "relative_humidity_2m_mean",
    "shortwave_radiation_sum",
    "surface_pressure_mean",
    "cloud_cover_mean",
    "ndvi",
    "is_weekend",
    "is_holiday_nasional",
]


def main() -> Path:
    feats = pd.read_csv(DATA_PROCESSED / "train_features.csv")
    feats["date"] = pd.to_datetime(feats["date"], format="mixed")
    feats = feats.dropna(subset=["target"]).sort_values(["station", "date"]).reset_index(drop=True)

    feature_cols = [c for c in FEATURE_COLS_BASE if c in feats.columns]

    cutoff = feats["date"].max() - pd.Timedelta(days=90)
    train = feats[feats["date"] < cutoff]
    valid = feats[feats["date"] >= cutoff]

    X_tr, y_tr, mu, sd = make_sequences(train, feature_cols, SEQ_LEN)
    X_va, y_va, _, _ = make_sequences(valid, feature_cols, SEQ_LEN, mu=mu, sd=sd)
    print(f"Sequence shapes: train {tuple(X_tr.shape)}, valid {tuple(X_va.shape)}")

    n_classes = int(max(int(y_tr.max()), int(y_va.max())) + 1)
    model = LSTMClassifier(
        input_dim=X_tr.shape[2], hidden_dim=96, num_layers=2,
        num_classes=n_classes, dropout=0.3,
    )

    # Inverse-frequency class weights from the training fold.
    class_w = torch.tensor(
        [1.0 / max(1, int((y_tr == c).sum())) for c in range(n_classes)],
        dtype=torch.float32,
    )
    class_w = class_w / class_w.sum() * n_classes
    print(f"Class weights: {[round(float(w),2) for w in class_w]}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_lstm(
        model, X_tr, y_tr, X_va, y_va,
        epochs=10, batch_size=256, lr=2e-3,
        class_weights=class_w, device=device,
    )

    preds = predict_lstm(model, X_va, device=device)
    score = evaluate("LSTM", y_va.numpy(), preds)
    print(f"\nLSTM macro-F1 = {score.macro_f1:.4f}  per_class={score.per_class_f1}")

    out_scores = DATA_PROCESSED / "scores_lstm.csv"
    scores_to_dataframe([score]).to_csv(out_scores, index=False)

    out_model = MODELS_DIR / "lstm.pt"
    torch.save(
        {"state_dict": model.state_dict(), "mu": mu, "sd": sd,
         "features": feature_cols, "seq_len": SEQ_LEN, "n_classes": n_classes},
        out_model,
    )
    print(f"Saved {out_model}")
    return out_model


if __name__ == "__main__":
    main()
