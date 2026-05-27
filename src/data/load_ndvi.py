"""Load NDVI (vegetation index) snapshots per station.

NDVI is reported only periodically (not daily) — typically every 16 days. We
preserve the raw observations and downstream code forward-fills them within
each station so every (date, station) row gets the most recent value.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import DATA_RAW


def load_ndvi(raw_dir: Path | None = None) -> pd.DataFrame:
    raw_dir = Path(raw_dir) if raw_dir else DATA_RAW / "NDVI (vegetation index)"
    path = raw_dir / "indeks-ndvi-jakarta.csv"
    df = pd.read_csv(path)
    df = df.rename(columns={"tanggal": "date", "stasiun_id": "station"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["ndvi"] = pd.to_numeric(df["ndvi"], errors="coerce")
    df = df.dropna(subset=["date", "station"]).sort_values(["date", "station"])
    return df.reset_index(drop=True)


if __name__ == "__main__":
    print(load_ndvi().describe())
