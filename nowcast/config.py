"""Shared paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FIG_DIR = ROOT / "figures"

START_DATE = "2015-01-01"
LOCAL_TZ = "Europe/Helsinki"

for _d in (DATA_DIR, RAW_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
