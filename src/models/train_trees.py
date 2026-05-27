"""Train tree-based classifiers (RF, XGBoost, LightGBM, CatBoost).

Reads ``data/processed/train_features.csv``, trains on everything before the
last 90 days, evaluates macro-F1 on the hold-out, and persists the winner to
``models/tree_best.joblib`` along with its feature list.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

from ..config import DATA_PROCESSED, MODELS_DIR
from ..features.build_features import feature_columns
from ..utils.evaluation import evaluate, scores_to_dataframe

warnings.filterwarnings("ignore")


def _make_models(class_weight: dict[int, float]):
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    from catboost import CatBoostClassifier

    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=16, min_samples_leaf=2,
            class_weight=class_weight, n_jobs=-1, random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400, learning_rate=0.07, max_depth=7,
            subsample=0.85, colsample_bytree=0.85,
            objective="multi:softprob", eval_metric="mlogloss",
            tree_method="hist", random_state=42, n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=500, learning_rate=0.07, max_depth=-1,
            num_leaves=63, subsample=0.85, colsample_bytree=0.85,
            class_weight=class_weight, random_state=42, verbose=-1, n_jobs=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=400, learning_rate=0.08, depth=6,
            auto_class_weights="Balanced", loss_function="MultiClass",
            random_seed=42, verbose=0, thread_count=-1,
        ),
    }


def main() -> Path:
    feats_path = DATA_PROCESSED / "train_features.csv"
    if not feats_path.exists():
        raise SystemExit(f"Missing {feats_path}. Run `python -m src.features.build_features` first.")

    feats = pd.read_csv(feats_path)
    feats["date"] = pd.to_datetime(feats["date"], format="mixed")
    feats = feats.dropna(subset=["target"]).reset_index(drop=True)

    cutoff = feats["date"].max() - pd.Timedelta(days=90)
    train = feats[feats["date"] < cutoff]
    valid = feats[feats["date"] >= cutoff]

    X_cols = feature_columns(feats)
    X_tr, y_tr = train[X_cols].fillna(0), train["target"].astype(int)
    X_va, y_va = valid[X_cols].fillna(0), valid["target"].astype(int)

    classes = np.array(sorted(y_tr.unique()))
    weights = compute_class_weight("balanced", classes=classes, y=y_tr)
    class_weight = dict(zip(classes.tolist(), [float(w) for w in weights]))
    sample_weight = y_tr.map(class_weight).values

    models = _make_models(class_weight)
    scores = []
    fitted = {}
    for name, model in models.items():
        print(f"Training {name}...")
        if name == "XGBoost":
            model.fit(X_tr, y_tr, sample_weight=sample_weight)
        else:
            model.fit(X_tr, y_tr)
        pred = model.predict(X_va)
        if pred.ndim > 1:
            pred = pred.ravel()
        s = evaluate(name, y_va, pred)
        scores.append(s)
        fitted[name] = model
        print(f"  → macro-F1 = {s.macro_f1:.4f}")

    board = scores_to_dataframe(scores)
    board.to_csv(DATA_PROCESSED / "scores_tree_models.csv", index=False)
    print("\n" + board.to_string(index=False))

    best_name = board.iloc[0]["model"]
    out = MODELS_DIR / "tree_best.joblib"
    joblib.dump(
        {"model": fitted[best_name], "features": X_cols, "class_weight": class_weight, "name": best_name},
        out,
    )
    print(f"\nSaved best ({best_name}) → {out}")
    return out


if __name__ == "__main__":
    main()
