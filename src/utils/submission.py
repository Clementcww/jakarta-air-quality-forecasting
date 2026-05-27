"""Helpers for producing submission files in the exact competition format.

Expected format (from ``sample_submission.csv``):

    id,category
    2025-09-01_DKI1,SEDANG
    ...
    2025-11-30_DKI5,TIDAK SEHAT
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import DATA_RAW, INT_TO_CATEGORY, SUBMISSIONS_DIR


def load_sample_submission() -> pd.DataFrame:
    return pd.read_csv(DATA_RAW / "sample_submission.csv")


def make_submission(predictions: dict[str, int | str], name: str) -> Path:
    """Write a submission CSV.

    Parameters
    ----------
    predictions
        Dict mapping ``"YYYY-MM-DD_DKIx"`` → int (encoded class) or str
        (category name).
    name
        Filename without extension. Saved under ``submissions/``.
    """
    sample = load_sample_submission()

    def _resolve(v):
        if isinstance(v, (int, float)) and not pd.isna(v):
            return INT_TO_CATEGORY.get(int(v), "SEDANG")
        if isinstance(v, str):
            return v.upper()
        return "SEDANG"  # safe fallback for any missing id

    sample["category"] = sample["id"].map(predictions).map(_resolve)
    out = SUBMISSIONS_DIR / f"{name}.csv"
    sample.to_csv(out, index=False)
    return out


def parse_submission_id(s: str) -> tuple[pd.Timestamp, str]:
    """Inverse of ``f"{date}_{station}"``."""
    date_str, station = s.rsplit("_", 1)
    return pd.Timestamp(date_str), station
