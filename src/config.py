"""Project-wide configuration: paths, constants, schema."""
from pathlib import Path

# ----- Paths -----
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
SUBMISSIONS_DIR = ROOT / "submissions"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _p in (DATA_PROCESSED, MODELS_DIR, SUBMISSIONS_DIR, FIGURES_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ----- Domain constants -----
STATIONS = ["DKI1", "DKI2", "DKI3", "DKI4", "DKI5"]

STATION_NAMES = {
    "DKI1": "Bundaran HI",
    "DKI2": "Kelapa Gading",
    "DKI3": "Jagakarsa",
    "DKI4": "Lubang Buaya",
    "DKI5": "Kebon Jeruk",
}

POLLUTANTS = ["pm10", "pm25", "so2", "co", "o3", "no2"]

# Target encoding — official ISPU categories ordered by severity.
CATEGORY_TO_INT = {
    "BAIK": 0,
    "SEDANG": 1,
    "TIDAK SEHAT": 2,
    "SANGAT TIDAK SEHAT": 3,
    "BERBAHAYA": 4,
}
INT_TO_CATEGORY = {v: k for k, v in CATEGORY_TO_INT.items()}

# Test horizon for the competition.
TEST_START = "2025-09-01"
TEST_END = "2025-11-30"

RANDOM_SEED = 42
