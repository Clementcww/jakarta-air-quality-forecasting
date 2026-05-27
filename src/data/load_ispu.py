"""Load and normalize ISPU (Indeks Standar Pencemar Udara) CSVs.

The raw files (2010–2025) come in **at least 4 incompatible schemas**:

- 2010–2020: ``pm10, so2, co, o3, no2`` with the station code either in the
  3rd column (``stasiun``) or last column (``lokasi_spku``). Some years use the
  full name ``DKI1 (Bunderan HI)``, others only ``DKI1``.
- 2021: adds ``pm25``.
- 2022: renames PM10 to ``pm_10`` and PM2.5 to ``pm_duakomalima``; ``tanggal``
  is stored as **Excel serial numbers** (e.g. ``44926.625``).
- 2023: drops the inner ``bulan`` column, uses ``pm_sepuluh``, ``kategori``,
  full station names like ``DKI5 Kebon Jeruk Jakarta Barat``.
- 2024–2025: adds back ``bulan``, but ``tanggal`` becomes the **day number**
  (e.g. ``21``) and you must combine ``periode_data`` + ``bulan`` + ``tanggal``
  to get the real date.

This module hides all of that and returns a single tidy frame.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from ..config import DATA_RAW, POLLUTANTS

# Canonical → list of aliases observed across years.
_POLLUTANT_ALIASES = {
    "pm10": ["pm10", "pm_10", "pm_sepuluh"],
    "pm25": ["pm25", "pm_duakomalima"],
    "so2": ["so2", "sulfur_dioksida"],
    "co": ["co", "karbon_monoksida"],
    "o3": ["o3", "ozon"],
    "no2": ["no2", "nitrogen_dioksida"],
}

# Critical-pollutant / category column aliases.
_CRITICAL_ALIASES = ["critical", "parameter_pencemar_kritis"]
_CATEGORY_ALIASES = ["categori", "kategori"]

# Station extraction: we want to collapse anything starting with DKI[1-5] to
# just the short code, no matter what trailing words the file uses.
_STATION_RE = re.compile(r"DKI\s*([1-5])", re.IGNORECASE)


def _alias_to_canonical(columns: Iterable[str]) -> dict[str, str]:
    """Build a rename map: raw column → canonical name."""
    mapping: dict[str, str] = {}
    for canonical, aliases in _POLLUTANT_ALIASES.items():
        for col in columns:
            if col.strip().lower() in aliases:
                mapping[col] = canonical
                break
    for col in columns:
        lc = col.strip().lower()
        if lc in _CRITICAL_ALIASES:
            mapping[col] = "critical"
        elif lc in _CATEGORY_ALIASES:
            mapping[col] = "category"
        elif lc in ("stasiun", "lokasi_spku"):
            mapping[col] = "station_raw"
    return mapping


def _normalize_station(value) -> str | None:
    """Extract ``DKI1``..``DKI5`` from whatever station string a file uses."""
    if pd.isna(value):
        return None
    m = _STATION_RE.search(str(value))
    return f"DKI{m.group(1)}" if m else None


def _parse_date(row: pd.Series) -> pd.Timestamp | pd.NaT:
    """Resolve the per-row date across the four date conventions used.

    Strategy:
      1. If ``tanggal`` already parses as a date string, use it.
      2. If ``tanggal`` is a plain number, treat it as either:
         a. Excel serial (>10000) → ``1899-12-30`` epoch.
         b. Day of month → combine with ``bulan`` + year-from-periode_data.
      3. Fallback: parse pandas' best guess.
    """
    raw = row["tanggal"]
    if pd.isna(raw):
        return pd.NaT

    # Strings: try a few common formats.
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return pd.NaT
        # Pure-numeric strings → fall through to numeric path.
        if not re.fullmatch(r"-?\d+(\.\d+)?", s):
            for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
                try:
                    return pd.to_datetime(s, format=fmt)
                except (ValueError, TypeError):
                    pass
            try:
                return pd.to_datetime(s, errors="raise")
            except (ValueError, TypeError):
                return pd.NaT
        raw = float(s)

    # Numeric paths.
    raw_f = float(raw)
    if raw_f > 10000:  # Excel serial date
        return pd.Timestamp("1899-12-30") + pd.to_timedelta(raw_f, unit="D")

    # Otherwise treat as day-of-month + bulan + year.
    try:
        year = int(str(int(row["periode_data"]))[:4])
        month = int(row.get("bulan")) if pd.notna(row.get("bulan")) else int(str(int(row["periode_data"]))[4:6])
        day = int(raw_f)
        return pd.Timestamp(year=year, month=month, day=day)
    except (ValueError, TypeError, KeyError):
        return pd.NaT


def load_ispu(raw_dir: Path | None = None) -> pd.DataFrame:
    """Return a tidy ISPU dataframe spanning all available years.

    Columns: ``date, station, pm10, pm25, so2, co, o3, no2, max, critical,
    category``. One row per (date, station). The frame is sorted and has
    duplicates dropped (later years' files sometimes overlap earlier ones).
    """
    raw_dir = Path(raw_dir) if raw_dir else DATA_RAW / "ISPU"
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No ISPU CSVs found in {raw_dir}")

    frames: list[pd.DataFrame] = []
    for path in files:
        df = pd.read_csv(path)
        df = df.rename(columns=_alias_to_canonical(df.columns))

        # Make sure every pollutant column exists, even if empty.
        for col in POLLUTANTS:
            if col not in df.columns:
                df[col] = pd.NA

        # Station normalization: prefer ``station_raw`` if present, else look
        # in any column that contains "DKI".
        if "station_raw" in df.columns:
            df["station"] = df["station_raw"].map(_normalize_station)
        else:
            # Some 2010 files put the station name in the 3rd column without a
            # header alias. As a fallback, try every object column.
            df["station"] = None
            for col in df.select_dtypes(include="object").columns:
                guess = df[col].map(_normalize_station)
                df.loc[df["station"].isna(), "station"] = guess

        df["date"] = df.apply(_parse_date, axis=1)
        df = df.dropna(subset=["date", "station"])

        keep_cols = ["date", "station", *POLLUTANTS, "max", "critical", "category"]
        for col in keep_cols:
            if col not in df.columns:
                df[col] = pd.NA
        frames.append(df[keep_cols])

    out = pd.concat(frames, ignore_index=True)

    # Coerce pollutant columns to numeric, treating sentinel strings as NaN.
    for col in [*POLLUTANTS, "max"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Standardize category strings: strip + upper.
    out["category"] = out["category"].astype("string").str.strip().str.upper()
    # Treat "TIDAK ADA DATA" and empty as NaN — these are not predictable categories.
    out.loc[out["category"].isin({"TIDAK ADA DATA", "", "NAN"}), "category"] = pd.NA

    # Drop duplicate (date, station) — keep the row with the most pollutants present.
    out["_completeness"] = out[POLLUTANTS].notna().sum(axis=1)
    out = (
        out.sort_values(["date", "station", "_completeness"], ascending=[True, True, False])
        .drop_duplicates(subset=["date", "station"], keep="first")
        .drop(columns="_completeness")
        .reset_index(drop=True)
    )

    return out


if __name__ == "__main__":
    df = load_ispu()
    print(f"Loaded {len(df):,} rows, {df['date'].min()} → {df['date'].max()}")
    print("Stations:", sorted(df["station"].unique()))
    print("\nCategory distribution:")
    print(df["category"].value_counts(dropna=False))
