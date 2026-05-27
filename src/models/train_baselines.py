"""Trivial baselines: always-majority + stratified random.

Run from repo root: ``python -m src.models.train_baselines``
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from ..config import DATA_PROCESSED
from ..utils.evaluation import evaluate, scores_to_dataframe


def main() -> Path:
    src = DATA_PROCESSED / "train.csv"
    df = pd.read_csv(src)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    df = df.dropna(subset=["category"])

    cutoff = df["date"].max() - pd.Timedelta(days=90)
    train = df[df["date"] < cutoff]
    valid = df[df["date"] >= cutoff]

    scores = []
    for strategy in ["most_frequent", "stratified", "prior"]:
        clf = DummyClassifier(strategy=strategy, random_state=42)
        clf.fit(np.zeros((len(train), 1)), train["category"])
        pred = clf.predict(np.zeros((len(valid), 1)))
        scores.append(evaluate(f"Dummy/{strategy}", valid["category"], pred))

    out = DATA_PROCESSED / "scores_baseline_arima.csv"
    scores_to_dataframe(scores).to_csv(out, index=False)
    print(scores_to_dataframe(scores).to_string(index=False))
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    main()
