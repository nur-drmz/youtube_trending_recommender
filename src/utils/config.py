from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from dotenv import load_dotenv


# Load environment variables from a .env file if present
load_dotenv()

# Base paths
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
SRC_DIR: Final[Path] = PROJECT_ROOT / "src"
DATA_DIR: Final[Path] = SRC_DIR / "data"
TRENDING_CSV: Final[Path] = DATA_DIR / "trending.csv"
TRENDING_JSON: Final[Path] = DATA_DIR / "trending.json"

# Ensure data directory exists
DATA_DIR.mkdir(parents=True, exist_ok=True)


# Configuration values from environment
YOUTUBE_API_KEY: Final[str | None] = os.getenv("YOUTUBE_API_KEY")
REGION_CODE: Final[str] = os.getenv("REGION_CODE", "TR")

def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


MAX_RESULTS: Final[int] = _parse_int(os.getenv("MAX_RESULTS"), 100)


__all__ = [
    "PROJECT_ROOT",
    "SRC_DIR",
    "DATA_DIR",
    "TRENDING_CSV",
    "TRENDING_JSON",
    "YOUTUBE_API_KEY",
    "REGION_CODE",
    "MAX_RESULTS",
]


