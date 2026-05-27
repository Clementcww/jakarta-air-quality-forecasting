"""Smoke tests for the data pipeline.

These don't validate model accuracy — they only check that the multi-schema
loaders run end-to-end and produce a sensible frame. Run with:

    pytest tests/ -q
"""
from __future__ import annotations

import pandas as pd

from src.config import POLLUTANTS, STATIONS
from src.data.load_calendar import load_calendar
from src.data.load_ispu import load_ispu
from src.data.load_ndvi import load_ndvi
from src.data.load_weather import load_weather
from src.data.merge import build_dataset
from src.features.build_features import build_features, feature_columns
from src.models.ispu_rules import concentration_to_ispu, index_to_category


def test_ispu_loader_recovers_all_years():
    df = load_ispu()
    assert len(df) > 14_000
    assert set(df["station"].unique()) == set(STATIONS)
    # Date range should cover the competition window.
    assert df["date"].min() <= pd.Timestamp("2010-01-31")
    assert df["date"].max() >= pd.Timestamp("2025-08-01")


def test_ispu_loader_recovers_rare_classes():
    df = load_ispu()
    # The naive merged dataset dropped SANGAT TIDAK SEHAT; our loader must keep it.
    assert (df["category"] == "SANGAT TIDAK SEHAT").sum() > 0


def test_weather_has_all_stations():
    df = load_weather()
    assert set(df["station"].unique()) == set(STATIONS)
    assert "temperature_2m_mean" in df.columns


def test_ndvi_is_numeric():
    df = load_ndvi()
    assert pd.api.types.is_numeric_dtype(df["ndvi"])
    assert df["ndvi"].between(-1, 1).all()


def test_calendar_has_weekend_and_holidays():
    df = load_calendar()
    assert df["is_weekend"].sum() > 0
    assert df["is_holiday_nasional"].sum() > 0


def test_merge_produces_unique_grid():
    df = build_dataset()
    # No duplicate (date, station) rows.
    assert df.duplicated(["date", "station"]).sum() == 0


def test_feature_engineering_excludes_pollutant_leakage():
    """Same-day pollutants must NOT appear in the modeling feature set."""
    df = build_dataset()
    feats = build_features(df.head(2000))
    cols = feature_columns(feats)
    for p in POLLUTANTS:
        assert p not in cols, f"{p} leaks into features"
    # Lag features should be there, though.
    assert any(c.endswith("_lag1") for c in cols)


def test_ispu_rules_known_thresholds():
    """Spot-check the official KLH conversion table."""
    assert index_to_category(40) == "BAIK"
    assert index_to_category(100) == "SEDANG"
    assert index_to_category(150) == "TIDAK SEHAT"
    assert index_to_category(250) == "SANGAT TIDAK SEHAT"
    assert index_to_category(400) == "BERBAHAYA"

    # PM10 = 30 µg/m³ → BAIK; PM10 = 200 → TIDAK SEHAT
    assert concentration_to_ispu({"pm10": 30}) == "BAIK"
    assert concentration_to_ispu({"pm10": 200}) == "TIDAK SEHAT"
