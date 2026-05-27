"""Feature engineering for the Jakarta air-quality forecasting problem.

We build three families of features:

1. **Calendar features** — day of week, day of year, month, week of year,
   plus the existing ``is_weekend`` / ``is_holiday_nasional``. Periodic
   features get sin/cos encodings so models that don't natively respect
   cyclicity (linear models, RF) can still use them.

2. **Lag features** — yesterday, last week, last month for each pollutant.
   Computed *within* station so we never leak across SPKUs.

3. **Rolling statistics** — 3/7/30-day rolling mean & std per pollutant,
   ``shift(1)`` so the value for day *d* uses windows ending day *d-1*.

The module exposes :func:`build_features` (frame in → frame out) and a CLI
entry point that reads ``data/processed/train.csv`` and writes
``data/processed/train_features.csv``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CATEGORY_TO_INT, DATA_PROCESSED, POLLUTANTS

LAGS = [1, 2, 3, 7, 14, 30]
ROLLING_WINDOWS = [3, 7, 30]


def _calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df["date"]
    df["dow"] = d.dt.dayofweek
    df["month"] = d.dt.month
    df["doy"] = d.dt.dayofyear
    df["woy"] = d.dt.isocalendar().week.astype(int)
    df["year"] = d.dt.year
    # Cyclical encodings.
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def _lag_features(df: pd.DataFrame, pollutants: list[str], lags: list[int]) -> pd.DataFrame:
    for col in pollutants:
        for lag in lags:
            df[f"{col}_lag{lag}"] = df.groupby("station")[col].shift(lag)
    return df


def _rolling_features(df: pd.DataFrame, pollutants: list[str], windows: list[int]) -> pd.DataFrame:
    for col in pollutants:
        for w in windows:
            grouped = df.groupby("station")[col]
            # shift(1) so we never use day d's value as part of day d's feature.
            df[f"{col}_roll{w}_mean"] = grouped.transform(
                lambda s: s.shift(1).rolling(w, min_periods=1).mean()
            )
            df[f"{col}_roll{w}_std"] = grouped.transform(
                lambda s: s.shift(1).rolling(w, min_periods=1).std()
            )
    return df


def _impute_pollutants(df: pd.DataFrame, pollutants: list[str]) -> pd.DataFrame:
    """Forward-fill then back-fill pollutants within each station."""
    df[pollutants] = df.groupby("station")[pollutants].transform(
        lambda s: s.ffill().bfill()
    )
    return df


def build_features(
    df: pd.DataFrame,
    *,
    pollutants: list[str] = POLLUTANTS,
    lags: list[int] = LAGS,
    rolling_windows: list[int] = ROLLING_WINDOWS,
    drop_target_na: bool = True,
) -> pd.DataFrame:
    """Return ``df`` extended with calendar, lag, and rolling features.

    Parameters
    ----------
    df
        Output of :func:`src.data.merge.build_dataset`.
    drop_target_na
        If True, rows whose ``category`` is missing are dropped. (Useful when
        training; set False if you want to keep them for forecasting.)
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["station", "date"]).reset_index(drop=True)

    df = _impute_pollutants(df, pollutants)
    df = _calendar_features(df)
    df = _lag_features(df, pollutants, lags)
    df = _rolling_features(df, pollutants, rolling_windows)

    # Encode target.
    df["target"] = df["category"].map(CATEGORY_TO_INT).astype("Int64")
    if drop_target_na:
        df = df.dropna(subset=["target"])
    df["target"] = df["target"].astype("int64", errors="ignore")

    return df.reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of model-ready feature columns from a featurized frame.

    **Leak control:** the raw same-day pollutant concentrations (``pm10`` etc.)
    are EXCLUDED because they are not available at test time — they trivially
    determine the ISPU category. We only use *lagged* and *rolling* pollutant
    features, plus weather, NDVI, calendar, and station encoding.
    """
    exclude = {
        "date", "station", "category", "target", "critical", "max",
        *POLLUTANTS,  # same-day pollutants are leakage
    }
    return [
        c for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]


def main() -> Path:
    src = DATA_PROCESSED / "train.csv"
    if not src.exists():
        raise SystemExit(f"Missing {src}; run `python -m src.data.merge` first.")
    df = pd.read_csv(src)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    feats = build_features(df)
    out = DATA_PROCESSED / "train_features.csv"
    feats.to_csv(out, index=False)
    print(f"Wrote {out} — {len(feats):,} rows, {feats.shape[1]} cols")
    print(f"Feature columns: {len(feature_columns(feats))}")
    return out


if __name__ == "__main__":
    main()
