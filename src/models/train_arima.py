"""Per-(station, pollutant) ARIMA baseline.

Forecasts the last 90 days of each pollutant series independently, converts the
forecasted concentrations to ISPU categories using ``ispu_rules``, and reports
macro-F1.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from ..config import DATA_PROCESSED, POLLUTANTS, STATIONS
from ..utils.evaluation import evaluate, scores_to_dataframe
from .ispu_rules import concentration_to_ispu

warnings.filterwarnings("ignore")


def fit_forecast(series: pd.Series, steps: int, order=(2, 1, 1)) -> pd.Series:
    from statsmodels.tsa.arima.model import ARIMA

    series = series.asfreq("D").ffill()
    model = ARIMA(series, order=order, enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit()
    return fit.forecast(steps=steps)


def main() -> Path:
    src = DATA_PROCESSED / "train.csv"
    if not src.exists():
        raise SystemExit(f"Missing {src}. Run `python -m src.data.merge` first.")

    df = pd.read_csv(src)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    df = df.dropna(subset=["category"]).sort_values(["station", "date"]).reset_index(drop=True)

    cutoff = df["date"].max() - pd.Timedelta(days=90)
    train = df[df["date"] < cutoff]
    valid = df[df["date"] >= cutoff]
    steps = (valid["date"].max() - cutoff).days + 1

    pivot = train.pivot_table(index="date", columns="station", values=POLLUTANTS)

    rows = []
    for station in STATIONS:
        pmap = {}
        for pollutant in POLLUTANTS:
            try:
                series = pivot[pollutant][station].dropna()
                if len(series) < 200:
                    continue
                pmap[pollutant] = fit_forecast(series, steps)
            except Exception as exc:
                print(f"  skipped {station}/{pollutant}: {exc}")
        if not pmap:
            continue
        fc_df = pd.DataFrame(pmap)
        fc_df.index.name = "date"
        fc_df["station"] = station
        rows.append(fc_df.reset_index())
        print(f"  {station}: forecasted {len(pmap)} pollutants")

    if not rows:
        raise SystemExit("ARIMA produced no forecasts; check input data.")
    pred_long = pd.concat(rows, ignore_index=True)
    pred_long["category_pred"] = pred_long.apply(
        lambda r: concentration_to_ispu({p: r.get(p) for p in POLLUTANTS}), axis=1
    )

    v = valid.merge(pred_long[["date", "station", "category_pred"]], on=["date", "station"], how="inner")
    score = evaluate("ARIMA + ISPU rules", v["category"], v["category_pred"])

    # Append to baseline scoreboard.
    base_path = DATA_PROCESSED / "scores_baseline_arima.csv"
    existing = []
    if base_path.exists():
        existing = pd.read_csv(base_path).to_dict("records")
    board = pd.concat([pd.DataFrame(existing), scores_to_dataframe([score])], ignore_index=True)
    board.to_csv(base_path, index=False)
    print(board.to_string(index=False))
    return base_path


if __name__ == "__main__":
    main()
