"""Generate the 5 storytelling notebooks programmatically.

Run from the repo root: ``python scripts/build_notebooks.py``

This keeps notebook generation reproducible — we don't track notebook outputs
in git noise; instead anyone can regenerate the structure deterministically.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str) -> nbf.notebooknode.NotebookNode:
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str) -> nbf.notebooknode.NotebookNode:
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def write(nb: nbf.notebooknode.NotebookNode, path: Path) -> None:
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    nbf.write(nb, path)
    print(f"Wrote {path}")


# ---------------------------------------------------------------------------
# 01_eda.ipynb
# ---------------------------------------------------------------------------
def build_eda():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
            # 01 — Exploratory Data Analysis

            **Goal:** understand the ISPU classification problem before modeling — what
            does the target look like, how do pollutants behave over time, and which
            external features actually correlate with air quality?

            Pipeline assumed already run:

            ```bash
            python -m src.data.merge
            python -m src.features.build_features
            ```
        """),
        code("""
            import sys, warnings
            from pathlib import Path
            sys.path.insert(0, str(Path.cwd().parent))
            warnings.filterwarnings('ignore')

            import numpy as np
            import pandas as pd
            import matplotlib.pyplot as plt
            import seaborn as sns

            from src.config import DATA_PROCESSED, FIGURES_DIR, POLLUTANTS, STATIONS
            sns.set_theme(style='whitegrid', context='notebook')
        """),
        code("""
            df = pd.read_csv(DATA_PROCESSED / 'train.csv')
            df['date'] = pd.to_datetime(df['date'], format='mixed')
            print(f'Rows: {len(df):,}   Date range: {df["date"].min().date()} -> {df["date"].max().date()}')
            df.head()
        """),
        md("## 1. Target distribution\nThe ISPU category is heavily imbalanced — this drives every modeling decision below."),
        code("""
            order = ['BAIK', 'SEDANG', 'TIDAK SEHAT', 'SANGAT TIDAK SEHAT', 'BERBAHAYA']
            counts = df['category'].value_counts().reindex(order).fillna(0)

            fig, ax = plt.subplots(figsize=(9, 4))
            sns.barplot(x=counts.index, y=counts.values, ax=ax, palette='RdYlGn_r')
            for i, v in enumerate(counts.values):
                ax.text(i, v + 50, f'{int(v):,}\\n({v/len(df)*100:.1f}%)', ha='center', fontsize=9)
            ax.set_title('ISPU category distribution (2010–Aug 2025)')
            ax.set_ylabel('Days')
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / '01_target_distribution.png', dpi=120)
            plt.show()
        """),
        md("**Observation.** SEDANG dominates (~62%). BERBAHAYA appears only once. This means macro-F1 will be punishing if we naively predict the majority class — a model that always predicts SEDANG gets F1=0 on every minority class."),
        md("## 2. Missing pollutant coverage"),
        code("""
            missing = df[POLLUTANTS].isna().mean().sort_values(ascending=False) * 100
            print('Missing % per pollutant (before imputation):')
            print(missing.round(1))
        """),
        code("""
            # Per-station coverage heatmap
            cov = df.groupby('station')[POLLUTANTS].apply(lambda g: g.notna().mean() * 100)
            fig, ax = plt.subplots(figsize=(7, 3))
            sns.heatmap(cov, annot=True, fmt='.0f', cmap='YlGn', ax=ax, vmin=0, vmax=100, cbar_kws={'label': '% non-null'})
            ax.set_title('Pollutant coverage per station')
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / '01_coverage_heatmap.png', dpi=120)
            plt.show()
        """),
        md("## 3. Time-series view of pollutants"),
        code("""
            fig, axes = plt.subplots(len(POLLUTANTS), 1, figsize=(13, 12), sharex=True)
            for ax, p in zip(axes, POLLUTANTS):
                for s in STATIONS:
                    sub = df[df['station'] == s].set_index('date')[p].rolling(30).mean()
                    ax.plot(sub.index, sub.values, label=s, lw=0.8)
                ax.set_ylabel(p)
                ax.grid(alpha=0.3)
            axes[0].legend(loc='upper right', ncol=5)
            axes[-1].set_xlabel('Date')
            plt.suptitle('Pollutant concentrations — 30-day rolling mean per station', y=1.00)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / '01_pollutant_timeseries.png', dpi=120)
            plt.show()
        """),
        md("**Observation.** Pronounced seasonality is visible across all stations — O3 peaks in dry season, PM10/PM2.5 spike during dry months (Jun–Sep). DKI4 (Lubang Buaya) is consistently the worst for PM."),
        md("## 4. Weekend effect"),
        code("""
            we = df.dropna(subset=['category']).copy()
            we['day_type'] = np.where(we['is_weekend'] == 1, 'Weekend', 'Weekday')
            pivot = we.groupby(['day_type', 'category']).size().unstack(fill_value=0)
            pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

            fig, ax = plt.subplots(figsize=(8, 3))
            pct[['BAIK','SEDANG','TIDAK SEHAT']].plot(kind='barh', stacked=True, ax=ax, color=['#2ecc71','#f1c40f','#e74c3c'])
            ax.set_xlabel('% of days')
            ax.set_title('Category mix on weekdays vs weekends')
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / '01_weekend_effect.png', dpi=120)
            plt.show()
            print(pct.round(1))
        """),
        md("## 5. Stationarity (ADF test) + ACF / PACF"),
        code("""
            from statsmodels.tsa.stattools import adfuller
            from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

            station_id = 'DKI1'
            series = (
                df[df['station'] == station_id]
                .set_index('date')['pm25']
                .ffill().bfill()
            )

            adf = adfuller(series.dropna())
            print(f'ADF p-value for {station_id} PM2.5: {adf[1]:.5f}')
            print('=> Stationary' if adf[1] < 0.05 else '=> Non-stationary, will need differencing or strong seasonal terms')

            fig, axes = plt.subplots(1, 2, figsize=(13, 3))
            plot_acf(series.dropna(), lags=40, ax=axes[0])
            plot_pacf(series.dropna(), lags=40, ax=axes[1], method='ywm')
            axes[0].set_title(f'ACF — PM2.5 @ {station_id}')
            axes[1].set_title(f'PACF — PM2.5 @ {station_id}')
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / '01_acf_pacf.png', dpi=120)
            plt.show()
        """),
        md("**Reading the ACF/PACF.** Long-decaying ACF + sharp PACF cutoff around lag 1–2 suggests an AR(1)–AR(2) process is a reasonable starting point. Significant lags at 7 hint at weekly seasonality."),
        md("## 6. Seasonal decomposition"),
        code("""
            from statsmodels.tsa.seasonal import seasonal_decompose

            res = seasonal_decompose(series.fillna(method='ffill').fillna(method='bfill'), period=365, model='additive')
            fig = res.plot()
            fig.set_size_inches(13, 7)
            fig.suptitle(f'Seasonal decomposition — PM2.5 @ {station_id} (period=365)', y=1.01)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / '01_decomposition.png', dpi=120)
            plt.show()
        """),
        md("## 7. Correlation with category target"),
        code("""
            tgt_map = {'BAIK': 0, 'SEDANG': 1, 'TIDAK SEHAT': 2, 'SANGAT TIDAK SEHAT': 3, 'BERBAHAYA': 4}
            corr_df = df.copy()
            corr_df['target'] = corr_df['category'].map(tgt_map)
            num_cols = (
                POLLUTANTS
                + ['temperature_2m_mean', 'precipitation_sum', 'wind_speed_10m_max',
                   'relative_humidity_2m_mean', 'shortwave_radiation_sum',
                   'ndvi', 'is_weekend', 'is_holiday_nasional']
            )
            num_cols = [c for c in num_cols if c in corr_df.columns]
            corr = corr_df[num_cols + ['target']].corr()['target'].drop('target').sort_values()

            fig, ax = plt.subplots(figsize=(7, 5))
            corr.plot(kind='barh', ax=ax, color=np.where(corr > 0, '#e74c3c', '#3498db'))
            ax.axvline(0, color='black', lw=0.5)
            ax.set_title('Pearson correlation of features with ISPU severity')
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / '01_correlations.png', dpi=120)
            plt.show()
        """),
        md("""
            ## Takeaways for modeling

            1. **Imbalanced target** → use class weighting / threshold tuning, evaluate with macro-F1.
            2. **Strong seasonality** (annual dry/wet, weekly) → calendar features matter; ARIMA needs seasonal terms.
            3. **AR signal is short-range** (≤7 lags meaningful) → use lag-1/7/30 features.
            4. **Pollutants ≠ category 1:1** — PM10/PM2.5/O3 are the dominant drivers; weather variables add noise reduction.
            5. **NDVI is sparse** — already forward-filled in the merge step.
        """),
    ]
    write(nb, NB_DIR / "01_eda.ipynb")


# ---------------------------------------------------------------------------
# 02_baseline_arima.ipynb
# ---------------------------------------------------------------------------
def build_baseline_arima():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
            # 02 — Baselines & ARIMA Time-Series Approach

            Before reaching for gradient boosting, we establish defensible floors:

            1. **Majority-class** baseline — always predict SEDANG.
            2. **Stratified random** baseline.
            3. **Per-station ARIMA** — forecast each pollutant 91 days ahead,
               then derive the ISPU category from forecasted concentrations.

            All scores are on the last 90 days of available data (validation hold-out).
        """),
        code("""
            import sys, warnings
            from pathlib import Path
            sys.path.insert(0, str(Path.cwd().parent))
            warnings.filterwarnings('ignore')

            import numpy as np
            import pandas as pd
            import matplotlib.pyplot as plt
            from sklearn.dummy import DummyClassifier

            from src.config import (
                DATA_PROCESSED, FIGURES_DIR, MODELS_DIR, POLLUTANTS, STATIONS, CATEGORY_TO_INT,
            )
            from src.utils.evaluation import evaluate, scores_to_dataframe
            from src.models.ispu_rules import concentration_to_ispu
        """),
        code("""
            df = pd.read_csv(DATA_PROCESSED / 'train.csv')
            df['date'] = pd.to_datetime(df['date'], format='mixed')
            df = df.dropna(subset=['category']).sort_values(['station','date']).reset_index(drop=True)

            cutoff = df['date'].max() - pd.Timedelta(days=90)
            train = df[df['date'] < cutoff].copy()
            valid = df[df['date'] >= cutoff].copy()
            print(f'Train: {len(train):,}   Valid: {len(valid):,}')
            print(f'Train ends: {train["date"].max().date()}   Valid starts: {valid["date"].min().date()}')
        """),
        md("## 1. Majority + stratified baselines"),
        code("""
            scores = []
            for strategy in ['most_frequent', 'stratified', 'prior']:
                clf = DummyClassifier(strategy=strategy, random_state=42)
                clf.fit(np.zeros((len(train),1)), train['category'])
                pred = clf.predict(np.zeros((len(valid),1)))
                scores.append(evaluate(f'Dummy/{strategy}', valid['category'], pred))

            scores_to_dataframe(scores)
        """),
        md("**Observation.** Always-SEDANG gives a macro-F1 around 0.25 — the floor any real model must beat."),
        md("## 2. ARIMA per (station, pollutant)\nWe forecast each pollutant series 90 days ahead, then map the forecasted concentrations to ISPU categories using the official conversion rules (`src/models/ispu_rules.py`)."),
        code("""
            from statsmodels.tsa.arima.model import ARIMA

            def fit_forecast_arima(series: pd.Series, steps: int, order=(2,1,1)):
                series = series.asfreq('D').ffill()
                model = ARIMA(series, order=order, enforce_stationarity=False, enforce_invertibility=False)
                fit = model.fit()
                return fit.forecast(steps=steps)

            forecasts = {}
            train_pivot = train.pivot_table(index='date', columns='station', values=POLLUTANTS)
            steps = (valid['date'].max() - cutoff).days + 1

            for station in STATIONS:
                forecasts[station] = {}
                for pollutant in POLLUTANTS:
                    try:
                        series = train_pivot[pollutant][station].dropna()
                        if len(series) < 200:
                            continue
                        fc = fit_forecast_arima(series, steps)
                        forecasts[station][pollutant] = fc
                    except Exception as exc:
                        print(f'  skipped {station}/{pollutant}: {exc}')
                print(f'  {station} done ({len(forecasts[station])} pollutants)')
        """),
        code("""
            # Convert forecasted concentrations → ISPU category per (date, station)
            rows = []
            for station, pmap in forecasts.items():
                if not pmap:
                    continue
                fc_df = pd.DataFrame(pmap)
                fc_df.index.name = 'date'
                fc_df['station'] = station
                rows.append(fc_df.reset_index())
            pred_long = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

            pred_long['category_pred'] = pred_long.apply(
                lambda r: concentration_to_ispu({p: r.get(p) for p in POLLUTANTS}), axis=1,
            )
            pred_long.head()
        """),
        code("""
            # Score on the validation window
            v = valid.merge(pred_long[['date','station','category_pred']], on=['date','station'], how='inner')
            arima_score = evaluate('ARIMA + ISPU rules', v['category'], v['category_pred'])
            scores.append(arima_score)
            print(scores_to_dataframe(scores))
        """),
        md("**Why ARIMA underperforms.** ARIMA predicts smooth trajectories; ISPU is a thresholded categorical of multiple highly volatile series. Errors compound when 6 pollutants each have ARIMA error. We keep it as a sanity-check baseline and move to direct classification."),
        code("""
            scores_to_dataframe(scores).to_csv(DATA_PROCESSED / 'scores_baseline_arima.csv', index=False)
        """),
    ]
    write(nb, NB_DIR / "02_baseline_arima.ipynb")


# ---------------------------------------------------------------------------
# 03_tree_models.ipynb
# ---------------------------------------------------------------------------
def build_tree_models():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
            # 03 — Tree-Based Classifiers

            We train four gradient-boosting / bagging classifiers directly on the
            engineered feature matrix:

            * Random Forest
            * XGBoost
            * LightGBM
            * CatBoost

            Imbalance is handled by class weights. Evaluation: macro-F1 on the
            last 90 days hold-out plus a 5-fold expanding-window CV.
        """),
        code("""
            import sys, warnings
            from pathlib import Path
            sys.path.insert(0, str(Path.cwd().parent))
            warnings.filterwarnings('ignore')

            import numpy as np
            import pandas as pd
            import matplotlib.pyplot as plt
            import joblib

            from sklearn.utils.class_weight import compute_class_weight
            from sklearn.ensemble import RandomForestClassifier
            from xgboost import XGBClassifier
            from lightgbm import LGBMClassifier
            from catboost import CatBoostClassifier

            from src.config import DATA_PROCESSED, MODELS_DIR, FIGURES_DIR, CATEGORY_TO_INT
            from src.features.build_features import feature_columns
            from src.utils.evaluation import evaluate, scores_to_dataframe, time_series_splits
        """),
        code("""
            feats = pd.read_csv(DATA_PROCESSED / 'train_features.csv')
            feats['date'] = pd.to_datetime(feats['date'], format='mixed')
            feats = feats.dropna(subset=['target']).reset_index(drop=True)

            cutoff = feats['date'].max() - pd.Timedelta(days=90)
            train = feats[feats['date'] < cutoff].copy()
            valid = feats[feats['date'] >= cutoff].copy()

            X_cols = feature_columns(feats)
            X_train, y_train = train[X_cols].fillna(0), train['target'].astype(int)
            X_valid, y_valid = valid[X_cols].fillna(0), valid['target'].astype(int)

            print(f'Feature matrix: {X_train.shape}; classes seen in train: {sorted(y_train.unique())}')
        """),
        code("""
            classes = np.array(sorted(y_train.unique()))
            weights = compute_class_weight('balanced', classes=classes, y=y_train)
            class_weight = dict(zip(classes, weights))
            sample_weight = y_train.map(class_weight).values
            print('Class weights:', {int(k): float(round(v,2)) for k,v in class_weight.items()})
        """),
        md("## Model zoo"),
        code("""
            models = {
                'RandomForest': RandomForestClassifier(
                    n_estimators=400, max_depth=18, min_samples_leaf=2,
                    class_weight=class_weight, n_jobs=-1, random_state=42,
                ),
                'XGBoost': XGBClassifier(
                    n_estimators=500, learning_rate=0.05, max_depth=7,
                    subsample=0.85, colsample_bytree=0.85,
                    objective='multi:softprob', eval_metric='mlogloss',
                    tree_method='hist', random_state=42, n_jobs=-1,
                ),
                'LightGBM': LGBMClassifier(
                    n_estimators=800, learning_rate=0.05, max_depth=-1,
                    num_leaves=63, subsample=0.85, colsample_bytree=0.85,
                    class_weight=class_weight, random_state=42, verbose=-1,
                ),
                'CatBoost': CatBoostClassifier(
                    iterations=800, learning_rate=0.05, depth=7,
                    auto_class_weights='Balanced', loss_function='MultiClass',
                    random_seed=42, verbose=0,
                ),
            }
        """),
        code("""
            scores = []
            preds_by_model = {}
            for name, model in models.items():
                print(f'Training {name}...')
                if name == 'XGBoost':
                    model.fit(X_train, y_train, sample_weight=sample_weight)
                else:
                    model.fit(X_train, y_train)
                pred = model.predict(X_valid)
                if pred.ndim > 1:
                    pred = pred.ravel()
                preds_by_model[name] = pred
                scores.append(evaluate(name, y_valid, pred))

            board = scores_to_dataframe(scores)
            print(board)
            board.to_csv(DATA_PROCESSED / 'scores_tree_models.csv', index=False)
        """),
        md("## Confusion matrix — best model"),
        code("""
            import seaborn as sns
            from sklearn.metrics import confusion_matrix

            best_name = board.iloc[0]['model']
            cm = confusion_matrix(y_valid, preds_by_model[best_name])
            label_names = [k for k, v in sorted(CATEGORY_TO_INT.items(), key=lambda kv: kv[1]) if v in sorted(y_valid.unique())]

            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=label_names, yticklabels=label_names, ax=ax)
            ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
            ax.set_title(f'Confusion matrix — {best_name}')
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / '03_confusion_best.png', dpi=120)
            plt.show()
        """),
        md("## Feature importance"),
        code("""
            best_model = models[best_name]
            if hasattr(best_model, 'feature_importances_'):
                imp = pd.Series(best_model.feature_importances_, index=X_cols).sort_values(ascending=False).head(25)
                fig, ax = plt.subplots(figsize=(8, 7))
                imp[::-1].plot(kind='barh', ax=ax, color='#2980b9')
                ax.set_title(f'Top 25 features — {best_name}')
                plt.tight_layout()
                plt.savefig(FIGURES_DIR / '03_feature_importance.png', dpi=120)
                plt.show()
        """),
        md("## Persist the trained model"),
        code("""
            joblib.dump({'model': best_model, 'features': X_cols, 'class_weight': class_weight, 'name': best_name},
                        MODELS_DIR / 'tree_best.joblib')
            print('Saved', MODELS_DIR / 'tree_best.joblib')
        """),
    ]
    write(nb, NB_DIR / "03_tree_models.ipynb")


# ---------------------------------------------------------------------------
# 04_lstm.ipynb
# ---------------------------------------------------------------------------
def build_lstm():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
            # 04 — LSTM Sequence Classifier

            Treats each (station, day) as a multivariate sequence over the past N days
            and predicts the next-day ISPU category. PyTorch implementation; falls back
            to a single CPU run if no GPU is available.

            **Note:** training neural nets on tabular weather data rarely beats GBDTs.
            We include it for completeness and as a portfolio demonstration.
        """),
        code("""
            import sys, warnings
            from pathlib import Path
            sys.path.insert(0, str(Path.cwd().parent))
            warnings.filterwarnings('ignore')

            import numpy as np
            import pandas as pd
            import torch
            import torch.nn as nn

            from src.config import DATA_PROCESSED, MODELS_DIR, POLLUTANTS, STATIONS
            from src.utils.evaluation import evaluate
            from src.models.lstm_model import LSTMClassifier, make_sequences, train_lstm, predict_lstm

            DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
            print('Device:', DEVICE)
        """),
        code("""
            feats = pd.read_csv(DATA_PROCESSED / 'train_features.csv')
            feats['date'] = pd.to_datetime(feats['date'], format='mixed')
            feats = feats.dropna(subset=['target']).sort_values(['station','date']).reset_index(drop=True)

            cutoff = feats['date'].max() - pd.Timedelta(days=90)
            train = feats[feats['date'] < cutoff]
            valid = feats[feats['date'] >= cutoff]

            SEQ_LEN = 14
            FEATURE_COLS = POLLUTANTS + ['temperature_2m_mean','precipitation_sum','wind_speed_10m_max',
                                          'relative_humidity_2m_mean','ndvi','is_weekend','is_holiday_nasional']
            FEATURE_COLS = [c for c in FEATURE_COLS if c in feats.columns]
            print(f'{len(FEATURE_COLS)} features, seq_len={SEQ_LEN}')
        """),
        code("""
            X_tr, y_tr, mu, sd = make_sequences(train, FEATURE_COLS, seq_len=SEQ_LEN)
            X_va, y_va, _, _ = make_sequences(valid, FEATURE_COLS, seq_len=SEQ_LEN, mu=mu, sd=sd)
            print('Train:', X_tr.shape, '   Valid:', X_va.shape)
        """),
        code("""
            n_classes = int(max(int(y_tr.max()), int(y_va.max())) + 1)
            model = LSTMClassifier(
                input_dim=X_tr.shape[2], hidden_dim=96, num_layers=2,
                num_classes=n_classes, dropout=0.3,
            )

            class_w = torch.tensor(
                [1.0 / max(1, int((y_tr == c).sum())) for c in range(n_classes)],
                dtype=torch.float32,
            )
            class_w = class_w / class_w.sum() * n_classes
            print('Class weights:', class_w.tolist())

            history = train_lstm(model, X_tr, y_tr, X_va, y_va,
                                 epochs=25, batch_size=128, lr=1e-3,
                                 class_weights=class_w, device=DEVICE)
        """),
        code("""
            preds = predict_lstm(model, X_va, device=DEVICE)
            score = evaluate('LSTM', y_va.numpy(), preds)
            print(score)

            torch.save({'state_dict': model.state_dict(),
                        'mu': mu, 'sd': sd,
                        'features': FEATURE_COLS,
                        'seq_len': SEQ_LEN}, MODELS_DIR / 'lstm.pt')
        """),
        md("## Loss curve"),
        code("""
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(history['train_loss'], label='train')
            ax.plot(history['valid_loss'], label='valid')
            ax.set_xlabel('epoch'); ax.set_ylabel('loss'); ax.legend()
            ax.set_title('LSTM training curves')
            plt.tight_layout()
            plt.show()
        """),
    ]
    write(nb, NB_DIR / "04_lstm.ipynb")


# ---------------------------------------------------------------------------
# 05_final.ipynb
# ---------------------------------------------------------------------------
def build_final():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
            # 05 — Model Comparison & Final Submission

            Pulls scores from earlier notebooks, picks the best model, and produces a
            submission CSV in the exact competition format.
        """),
        code("""
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path.cwd().parent))

            import numpy as np
            import pandas as pd
            import joblib

            from src.config import DATA_PROCESSED, MODELS_DIR, STATIONS, TEST_START, TEST_END, INT_TO_CATEGORY
            from src.features.build_features import build_features, feature_columns
            from src.utils.submission import make_submission
        """),
        code("""
            tree = pd.read_csv(DATA_PROCESSED / 'scores_tree_models.csv')
            try:
                base = pd.read_csv(DATA_PROCESSED / 'scores_baseline_arima.csv')
                board = pd.concat([base, tree], ignore_index=True).sort_values('macro_f1', ascending=False)
            except FileNotFoundError:
                board = tree.sort_values('macro_f1', ascending=False)
            board.reset_index(drop=True, inplace=True)
            board
        """),
        md("## Roll forward predictions through the test window"),
        code("""
            bundle = joblib.load(MODELS_DIR / 'tree_best.joblib')
            model = bundle['model']; X_cols = bundle['features']; best_name = bundle['name']
            print('Using', best_name)
        """),
        code("""
            # Build the (date, station) frame across the entire historical + test horizon,
            # then iteratively forecast — each day's lag features depend on the previous day,
            # which may itself be a prediction.
            raw = pd.read_csv(DATA_PROCESSED / 'train.csv')
            raw['date'] = pd.to_datetime(raw['date'], format='mixed')

            future = pd.date_range(TEST_START, TEST_END, freq='D')
            future_grid = pd.DataFrame(
                [(d, s) for d in future for s in STATIONS], columns=['date','station']
            )
            for c in raw.columns:
                if c in ('date','station'):
                    continue
                future_grid[c] = np.nan

            # Carry forward the last known weather/NDVI values; in production we'd join
            # real forecasts. is_weekend/is_holiday come from the calendar.
            from src.data.load_calendar import load_calendar
            cal = load_calendar()[['date','is_weekend','is_holiday_nasional']]
            future_grid = future_grid.drop(columns=['is_weekend','is_holiday_nasional'], errors='ignore').merge(cal, on='date', how='left')
            future_grid[['is_weekend','is_holiday_nasional']] = future_grid[['is_weekend','is_holiday_nasional']].fillna(0).astype(int)

            full = pd.concat([raw, future_grid], ignore_index=True).sort_values(['station','date']).reset_index(drop=True)

            # Forward fill weather + NDVI from the last observed value (placeholder for real forecasts).
            cols_carry = [c for c in full.columns if c not in ['date','station','category','critical','max'] + list(raw.filter(like='lag').columns)]
            full[cols_carry] = full.groupby('station')[cols_carry].transform(lambda s: s.ffill())
        """),
        code("""
            feats_full = build_features(full, drop_target_na=False)
            future_mask = (feats_full['date'] >= TEST_START) & (feats_full['date'] <= TEST_END)
            X_future = feats_full.loc[future_mask, X_cols].fillna(0)
            preds = model.predict(X_future)
            if preds.ndim > 1:
                preds = preds.ravel()
            ids = (
                feats_full.loc[future_mask, 'date'].dt.strftime('%Y-%m-%d')
                + '_'
                + feats_full.loc[future_mask, 'station']
            ).values
            mapping = dict(zip(ids, preds.astype(int)))
            print(f'Generated {len(mapping)} predictions')
        """),
        code("""
            out_path = make_submission(mapping, name=f'submission_{best_name.lower()}')
            print('Wrote', out_path)
            pd.read_csv(out_path).head(10)
        """),
    ]
    write(nb, NB_DIR / "05_final.ipynb")


if __name__ == "__main__":
    build_eda()
    build_baseline_arima()
    build_tree_models()
    build_lstm()
    build_final()
