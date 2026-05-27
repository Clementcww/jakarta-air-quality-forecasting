"""Evaluation helpers: macro-F1, time-aware CV, and reporting."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def macro_f1(y_true: Sequence, y_pred: Sequence) -> float:
    """Competition metric: macro-averaged F1 over all ISPU categories."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


@dataclass
class ModelScore:
    name: str
    macro_f1: float
    per_class_f1: dict[str, float] = field(default_factory=dict)
    confusion: np.ndarray | None = None
    notes: str = ""


def evaluate(
    name: str,
    y_true: Sequence,
    y_pred: Sequence,
    labels: Sequence | None = None,
    label_names: Sequence | None = None,
) -> ModelScore:
    score = macro_f1(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0, labels=labels, target_names=label_names
    )
    per_class = {
        k: v["f1-score"]
        for k, v in report.items()
        if isinstance(v, dict) and k not in {"macro avg", "weighted avg", "accuracy"}
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return ModelScore(name=name, macro_f1=score, per_class_f1=per_class, confusion=cm)


def time_series_splits(
    df: pd.DataFrame,
    date_col: str = "date",
    n_splits: int = 5,
    test_days: int = 90,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield expanding-window time-series CV splits.

    For each fold *k* (1..n_splits), the test window is the most recent
    ``test_days`` days **ending** ``(n_splits - k) * test_days`` days before
    the dataset's max date; the train set is everything strictly before that.
    """
    df = df.reset_index(drop=True)
    dates = pd.to_datetime(df[date_col])
    end = dates.max()
    for k in range(n_splits, 0, -1):
        test_end = end - pd.Timedelta(days=(n_splits - k) * test_days)
        test_start = test_end - pd.Timedelta(days=test_days)
        train_idx = np.where(dates < test_start)[0]
        test_idx = np.where((dates >= test_start) & (dates < test_end))[0]
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        yield train_idx, test_idx


def scores_to_dataframe(scores: Iterable[ModelScore]) -> pd.DataFrame:
    rows = []
    for s in scores:
        row = {"model": s.name, "macro_f1": s.macro_f1, **{f"f1_{k}": v for k, v in s.per_class_f1.items()}}
        if s.notes:
            row["notes"] = s.notes
        rows.append(row)
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
