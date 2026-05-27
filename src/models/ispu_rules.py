"""Official ISPU concentration → category conversion (KLH 2020 method).

The Indonesian Ministry of Environment & Forestry defines piecewise-linear
sub-index curves per pollutant. The ISPU is the **maximum** sub-index across
PM10, PM2.5, SO2, CO, O3, NO2 — that pollutant becomes the *critical* one.

Categories (Permen LHK No. 14/2020):

    0–50    BAIK
    51–100  SEDANG
    101–200 TIDAK SEHAT
    201–300 SANGAT TIDAK SEHAT
    301+    BERBAHAYA
"""
from __future__ import annotations

from typing import Mapping

# Breakpoints: each row is (concentration_low, conc_high, index_low, index_high)
# from KLH/SK Bapedal No. 107/1997 with the 2020 updates.
BREAKPOINTS = {
    "pm10": [
        (0, 50, 0, 50),
        (51, 150, 51, 100),
        (151, 350, 101, 200),
        (351, 420, 201, 300),
        (421, 500, 301, 500),
    ],
    "pm25": [
        (0, 15.5, 0, 50),
        (15.6, 55.4, 51, 100),
        (55.5, 150.4, 101, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 500, 301, 500),
    ],
    "so2": [
        (0, 52, 0, 50),
        (53, 180, 51, 100),
        (181, 400, 101, 200),
        (401, 800, 201, 300),
        (801, 1200, 301, 500),
    ],
    "co": [
        (0, 4000, 0, 50),
        (4001, 8000, 51, 100),
        (8001, 15000, 101, 200),
        (15001, 30000, 201, 300),
        (30001, 45000, 301, 500),
    ],
    "o3": [
        (0, 120, 0, 50),
        (121, 235, 51, 100),
        (236, 400, 101, 200),
        (401, 800, 201, 300),
        (801, 1000, 301, 500),
    ],
    "no2": [
        (0, 80, 0, 50),
        (81, 200, 51, 100),
        (201, 1130, 101, 200),
        (1131, 2260, 201, 300),
        (2261, 3000, 301, 500),
    ],
}


def _subindex(value: float, pollutant: str) -> float | None:
    if value is None or value != value:  # NaN check
        return None
    if value < 0:
        return None
    for c_lo, c_hi, i_lo, i_hi in BREAKPOINTS[pollutant]:
        if c_lo <= value <= c_hi:
            return i_lo + (i_hi - i_lo) * (value - c_lo) / max(c_hi - c_lo, 1e-9)
    # Above last breakpoint → assume max-severity index.
    return 500


def ispu_index(concentrations: Mapping[str, float]) -> tuple[float, str]:
    """Return ``(max_index, critical_pollutant)``."""
    indices = {p: _subindex(v, p) for p, v in concentrations.items() if p in BREAKPOINTS}
    indices = {p: i for p, i in indices.items() if i is not None}
    if not indices:
        return float("nan"), ""
    critical = max(indices, key=indices.get)
    return indices[critical], critical


def index_to_category(idx: float) -> str:
    if idx != idx:
        return "SEDANG"  # safe default for NaN
    if idx <= 50:
        return "BAIK"
    if idx <= 100:
        return "SEDANG"
    if idx <= 200:
        return "TIDAK SEHAT"
    if idx <= 300:
        return "SANGAT TIDAK SEHAT"
    return "BERBAHAYA"


def concentration_to_ispu(concentrations: Mapping[str, float]) -> str:
    """End-to-end: pollutant concentrations → ISPU category name."""
    idx, _ = ispu_index(concentrations)
    return index_to_category(idx)
