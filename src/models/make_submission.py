"""Generate the competition submission CSV using the best trained model.

Workflow:
  1. Load processed training frame + last-known weather/NDVI per station.
  2. Build a (date × station) grid spanning the test window.
  3. Forward-fill weather/NDVI/pollutants from last observed values; merge real
     calendar features for the test window.
  4. Re-run feature engineering on the combined historical + future frame.
  5. Predict with the best model on the test rows; write submission CSV.

Note on iterative forecasting: a fully production-grade pipeline would forecast
each pollutant forward and inject the predictions back as lag features for
subsequent days. We use a simpler "last-known carry forward" approach here,
which is what most Kaggle baselines use and is honest about its limits.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import DATA_PROCESSED, MODELS_DIR, STATIONS, TEST_END, TEST_START
from ..data.load_calendar import load_calendar
from ..features.build_features import build_features
from ..utils.submission import make_submission


# Class indices: 0=BAIK, 1=SEDANG, 2=TIDAK SEHAT, 3=SANGAT TIDAK SEHAT, 4=BERBAHAYA
# Lower threshold for minority classes -> predict them when probability merely
# exceeds the threshold, instead of needing to top all other classes. This is
# the standard macro-F1 hack for highly-imbalanced multi-class problems.
DEFAULT_THRESHOLDS = {0: 0.16, 2: 0.40, 3: 0.05}  # tuned on the last-90-day hold-out


def _predict_with_thresholds(model, X, thresholds: dict[int, float]) -> np.ndarray:
    """Apply lowered per-class thresholds, fall back to argmax otherwise."""
    if not hasattr(model, "predict_proba"):
        return model.predict(X).ravel().astype(int)
    proba = model.predict_proba(X)
    preds = np.full(proba.shape[0], 1, dtype=int)  # default SEDANG
    # Priority order: most-severe class checked first so it "wins" if multiple
    # over-threshold (matches the spirit of the ISPU max rule).
    for cls in sorted(thresholds, reverse=True):
        if cls >= proba.shape[1]:
            continue
        eligible = proba[:, cls] >= thresholds[cls]
        already_set = preds != 1
        preds = np.where(eligible & ~already_set, cls, preds)
    return preds


def main(
    model_path: Path | None = None,
    name: str | None = None,
    thresholds: dict[int, float] | None = None,
) -> Path:
    model_path = model_path or MODELS_DIR / "tree_best.joblib"
    bundle = joblib.load(model_path)
    model = bundle["model"]
    X_cols = bundle["features"]
    best_name = bundle.get("name", model_path.stem)
    thresholds = thresholds if thresholds is not None else DEFAULT_THRESHOLDS
    print(f"Using model: {best_name}")
    print(f"Thresholds: {thresholds}")

    raw = pd.read_csv(DATA_PROCESSED / "train.csv")
    raw["date"] = pd.to_datetime(raw["date"], format="mixed")

    future_dates = pd.date_range(TEST_START, TEST_END, freq="D")
    future_grid = pd.DataFrame(
        [(d, s) for d in future_dates for s in STATIONS], columns=["date", "station"]
    )
    for col in raw.columns:
        if col not in {"date", "station"}:
            future_grid[col] = np.nan

    # Real calendar features for the test window.
    cal = load_calendar()[["date", "is_weekend", "is_holiday_nasional"]]
    future_grid = future_grid.drop(columns=["is_weekend", "is_holiday_nasional"], errors="ignore").merge(
        cal, on="date", how="left"
    )
    future_grid[["is_weekend", "is_holiday_nasional"]] = (
        future_grid[["is_weekend", "is_holiday_nasional"]].fillna(0).astype(int)
    )

    full = (
        pd.concat([raw, future_grid], ignore_index=True)
        .sort_values(["station", "date"])
        .reset_index(drop=True)
    )

    # Forward-fill weather + NDVI + pollutants within station so future rows
    # inherit the last-known values (a plain LOCF baseline).
    cols_to_carry = [
        c for c in full.columns
        if c not in {"date", "station", "category", "critical", "max"}
    ]
    full[cols_to_carry] = full.groupby("station")[cols_to_carry].transform(lambda s: s.ffill())

    feats_full = build_features(full, drop_target_na=False)

    mask = (feats_full["date"] >= TEST_START) & (feats_full["date"] <= TEST_END)
    X_future = feats_full.loc[mask, X_cols].fillna(0)
    preds = _predict_with_thresholds(model, X_future, thresholds)

    ids = (
        feats_full.loc[mask, "date"].dt.strftime("%Y-%m-%d")
        + "_"
        + feats_full.loc[mask, "station"]
    ).values
    mapping = dict(zip(ids, preds.tolist()))

    out_name = name or f"submission_{best_name.lower()}"
    out_path = make_submission(mapping, name=out_name)
    print(f"\nWrote {out_path}")
    df_out = pd.read_csv(out_path)
    print("\nFirst 10 rows:")
    print(df_out.head(10).to_string(index=False))
    print("\nCategory distribution in submission:")
    print(df_out["category"].value_counts())
    return out_path


if __name__ == "__main__":
    main()
