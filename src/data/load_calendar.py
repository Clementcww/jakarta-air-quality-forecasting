"""Load the national holiday / weekend calendar."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import DATA_RAW


def load_calendar(raw_dir: Path | None = None) -> pd.DataFrame:
    raw_dir = Path(raw_dir) if raw_dir else DATA_RAW / "libur-nasional"
    path = raw_dir / "dataset-libur-nasional-dan-weekend.csv"
    df = pd.read_csv(path)
    df = df.rename(columns={"tanggal": "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["is_holiday_nasional"] = df["is_holiday_nasional"].fillna(0).astype(int)
    df["is_weekend"] = df["is_weekend"].fillna(0).astype(int)
    # We don't carry the holiday name into the feature matrix — keep it for
    # EDA only.
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


if __name__ == "__main__":
    c = load_calendar()
    print(c.head())
    print("Holidays:", c["is_holiday_nasional"].sum(), "/", len(c))
