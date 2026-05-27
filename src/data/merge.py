"""Merge ISPU + weather + NDVI + calendar into one tidy training frame.

Design choices:
  * We left-join everything onto the (date, station) grid from ISPU. Weather
    is per-station, NDVI is per-station-but-sparse, calendar is global.
  * NDVI is forward-filled within each station so every row has the most
    recent measurement.
  * The output frame is exported to ``data/processed/train.csv``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import DATA_PROCESSED
from .load_calendar import load_calendar
from .load_ispu import load_ispu
from .load_ndvi import load_ndvi
from .load_weather import load_weather


def build_dataset() -> pd.DataFrame:
    ispu = load_ispu()
    weather = load_weather()
    ndvi = load_ndvi()
    calendar = load_calendar()

    df = ispu.merge(weather, on=["date", "station"], how="left")

    # NDVI: sparse → forward fill within station, then bfill for the very
    # earliest rows that have no prior observation.
    # Resample NDVI to daily within each station and ffill/bfill so every day
    # gets the nearest known value. ``include_groups=False`` already excludes
    # the grouping column from the lambda's input frame.
    ndvi_full = (
        ndvi.set_index("date")
        .groupby("station", group_keys=True)
        .apply(lambda g: g.resample("D").asfreq().ffill().bfill(), include_groups=False)
        .reset_index()
    )
    df = df.merge(ndvi_full, on=["date", "station"], how="left")

    # Holidays / weekends are global.
    df = df.merge(
        calendar[["date", "is_holiday_nasional", "is_weekend"]],
        on="date",
        how="left",
    )
    df["is_holiday_nasional"] = df["is_holiday_nasional"].fillna(0).astype(int)
    df["is_weekend"] = df["is_weekend"].fillna(0).astype(int)

    df = df.sort_values(["station", "date"]).reset_index(drop=True)
    return df


def main() -> Path:
    df = build_dataset()
    out = DATA_PROCESSED / "train.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out} — {len(df):,} rows, {df.shape[1]} cols")
    print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"Category distribution:\n{df['category'].value_counts(dropna=False)}")
    return out


if __name__ == "__main__":
    main()
