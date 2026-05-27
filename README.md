# Jakarta Air Quality Forecasting

> Predicting daily ISPU (Indeks Standar Pencemar Udara) categories across five
> DKI Jakarta monitoring stations from weather, vegetation, and calendar data.
> Submission for **Arkavidia 10.0 — Datavidia**.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Problem

The Indonesian Ministry of Environment publishes a daily ISPU for each Stasiun
Pemantauan Kualitas Udara (SPKU). It is a 5-level severity scale:

| ISPU | Category | Health context |
|------|----------|----------------|
| 0–50 | **BAIK** | Good |
| 51–100 | **SEDANG** | Moderate |
| 101–200 | **TIDAK SEHAT** | Unhealthy |
| 201–300 | **SANGAT TIDAK SEHAT** | Very unhealthy |
| 301+ | **BERBAHAYA** | Hazardous |

**Task.** Given 15 years of daily measurements (2010–Aug 2025) for five
stations (DKI1 Bundaran HI, DKI2 Kelapa Gading, DKI3 Jagakarsa, DKI4 Lubang
Buaya, DKI5 Kebon Jeruk), predict the category for **2025-09-01 → 2025-11-30**
(455 station-days).

**Metric.** Macro-averaged F1 — every class weighed equally regardless of base
rate. SEDANG accounts for ~62% of training days, so naive majority prediction
floors at ≈0.28.

---

## Results

| Model | Macro-F1 (valid) | Notes |
|-------|------------------|-------|
| Dummy / most-frequent | 0.284 | Always-SEDANG baseline |
| Dummy / stratified | 0.238 | Random with training prior |
| ARIMA + ISPU rules | 0.099 | Per-(station, pollutant) forecasts |
| LSTM (14-day window, weather only) | 0.317 | PyTorch, 10 epochs |
| RandomForest | 0.384 | n=300, max_depth=16 |
| LightGBM | 0.393 | n=500, num_leaves=63 |
| CatBoost | 0.405 | iter=400, auto-balanced |
| XGBoost | 0.420 | n=400, sample-weighted |
| **XGBoost + threshold tuning** | **0.446** | **Selected** |

Validation = held-out last 90 days. No future information leaks into training.

---

## Method at a glance

1. **Robust ingestion** — the raw ISPU files use *four incompatible schemas*
   across 2010–2025 (different column names, date formats, even Excel serial
   numbers in 2022). `src/data/load_ispu.py` normalizes them all.
2. **Honest features** — same-day pollutant concentrations are EXCLUDED from
   features (they trivially determine ISPU and aren't available at test time).
   We use only lagged pollutants (1/7/30 days), rolling means/stds, weather,
   NDVI, calendar, and cyclic encodings of day-of-year / day-of-week.
3. **Imbalance handling** — class weights (`auto_class_weights='Balanced'`)
   during training + per-class threshold tuning on the validation fold for
   inference.
4. **Time-aware validation** — final 90 days held out; no shuffled K-fold.
5. **Multiple model families** — baselines, classical ARIMA, four GBDTs, and
   a PyTorch LSTM — each documented as a standalone notebook.

---

## Repo layout

```
jakarta-air-quality-forecasting/
├── data/
│   ├── raw/                       # Original competition CSVs (gitignored)
│   └── processed/                 # train.csv, train_features.csv, scores_*.csv
├── notebooks/
│   ├── 01_eda.ipynb               # Target distribution, ACF/PACF, decomposition
│   ├── 02_baseline_arima.ipynb    # Dummies + ARIMA per pollutant
│   ├── 03_tree_models.ipynb       # RF, XGBoost, LightGBM, CatBoost
│   ├── 04_lstm.ipynb              # PyTorch sequence classifier
│   └── 05_final.ipynb             # Comparison + submission
├── src/
│   ├── config.py                  # Paths, constants, schema
│   ├── data/
│   │   ├── load_ispu.py           # Multi-schema ISPU loader
│   │   ├── load_weather.py
│   │   ├── load_ndvi.py
│   │   ├── load_calendar.py
│   │   └── merge.py               # Joins everything onto (date, station)
│   ├── features/
│   │   └── build_features.py      # Lag/rolling/calendar/cyclic features
│   ├── models/
│   │   ├── ispu_rules.py          # Official KLH concentration → ISPU mapping
│   │   ├── train_baselines.py
│   │   ├── train_arima.py
│   │   ├── train_trees.py
│   │   ├── lstm_model.py          # LSTM + training utilities
│   │   ├── train_lstm.py
│   │   └── make_submission.py     # Threshold-tuned inference for test window
│   └── utils/
│       ├── evaluation.py          # macro_f1, time-series CV, ModelScore
│       └── submission.py          # CSV writer in competition format
├── models/                        # Trained artifacts (gitignored, regeneratable)
├── submissions/                   # Generated submission CSVs
├── reports/figures/               # EDA plots saved by notebooks
├── scripts/
│   └── build_notebooks.py         # Regenerates all notebooks deterministically
├── requirements.txt
└── README.md
```

---

## How to run

```bash
# 1. Install dependencies (Python 3.10+ recommended).
pip install -r requirements.txt

# 2. Place the competition raw data under data/raw/ keeping the original
#    subfolder names (ISPU/, cuaca-harian/, NDVI (vegetation index)/, etc.).

# 3. Build the processed dataset (one-time, ~5s).
python -m src.data.merge

# 4. Build features (~5s).
python -m src.features.build_features

# 5. Run the model zoo (each emits scores to data/processed/ and the
#    best artifact to models/).
python -m src.models.train_baselines
python -m src.models.train_arima
python -m src.models.train_trees
python -m src.models.train_lstm        # requires PyTorch

# 6. Generate a submission CSV (written to submissions/).
python -m src.models.make_submission
```

Alternatively, the five notebooks under `notebooks/` walk through the same
pipeline with prose and plots. They are regeneratable with
`python scripts/build_notebooks.py`.

---

## Key findings

1. **Schema sprawl in ISPU files** — 2010–2025 spans four header layouts and
   three date conventions. Recovering the rare classes
   (`SANGAT TIDAK SEHAT`, `BERBAHAYA`) requires reading the raw files; an
   earlier merged dataset silently dropped them.
2. **Same-day pollutant leakage is huge** — including them inflates valid F1
   from 0.42 → 0.76 (they directly determine the ISPU category by definition).
   The model becomes useless at test time when those measurements don't exist.
3. **Tree models > LSTM** for this tabular problem — consistent with
   "tabular data favors GBDTs" findings. LSTM was kept for portfolio purposes.
4. **Macro-F1 punishes safe predictions.** All-SEDANG scores 0.28 even
   though SEDANG is 62% of days. The decisive moves are recovering BAIK
   (rare but exists) and TIDAK SEHAT (operationally important).
5. **Test-time feature drift** — at inference, pollutant lag features are
   constant (last-known carry-forward), shrinking the model's effective
   feature space. Threshold tuning partly compensates; a fully production-grade
   pipeline would iteratively forecast each pollutant and inject the forecasts
   back as lags.

---

## Data sources

All datasets provided by Arkavidia 10.0:

- **ISPU 2010–2025** — DKI Jakarta Open Data via SPKU stations.
- **Daily weather** — Open-Meteo per-station extracts.
- **NDVI** — Vegetation index time series from satellite imagery.
- **Population** — BPS 2013–2021 by kelurahan & age cohort.
- **River water quality** — Periodic sampling across major Jakarta rivers.
- **National holidays + weekends** — Indonesian calendar.

---

## License

MIT — see [LICENSE](LICENSE).
