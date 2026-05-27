"""Load per-station daily weather (Open-Meteo extracts) and stack into a tidy frame.

The competition provides one CSV per station. Column names include unit suffixes
like ``temperature_2m_max (°C)`` which we strip for sanity.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..config import DATA_RAW

# Map filename substring → station code.
_STATION_FROM_FILENAME = {
    "dki1": "DKI1",
    "bundaranhi": "DKI1",
    "dki2": "DKI2",
    "kelapagading": "DKI2",
    "dki3": "DKI3",
    "jagakarsa": "DKI3",
    "dki4": "DKI4",
    "lubangbuaya": "DKI4",
    "dki5": "DKI5",
    "kebonjeruk": "DKI5",
}

_UNIT_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")


def _station_from_path(path: Path) -> str:
    lower = path.stem.lower()
    for token, code in _STATION_FROM_FILENAME.items():
        if token in lower:
            return code
    raise ValueError(f"Could not infer station from filename: {path.name}")


def _strip_units(columns: list[str]) -> list[str]:
    return [_UNIT_SUFFIX_RE.sub("", c).strip() for c in columns]


def load_weather(raw_dir: Path | None = None) -> pd.DataFrame:
    """Return a long-format weather frame indexed by (date, station)."""
    raw_dir = Path(raw_dir) if raw_dir else DATA_RAW / "cuaca-harian"
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No weather CSVs found in {raw_dir}")

    frames = []
    for path in files:
        df = pd.read_csv(path)
        df.columns = _strip_units(list(df.columns))
        df = df.rename(columns={"time": "date"})
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["station"] = _station_from_path(path)
        frames.append(df)

    out = pd.concat(frames, ignore_index=True).dropna(subset=["date"])
    out = out.sort_values(["date", "station"]).reset_index(drop=True)
    return out


if __name__ == "__main__":
    w = load_weather()
    print(f"Weather rows: {len(w):,}")
    print(w.head(3))
    print("Columns:", list(w.columns))
