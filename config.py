"""
Project configuration. Import in scripts with:
  from config import DATA_PATH, IMAGES_DIR, etc.
"""
from pathlib import Path

# Base directory (project root)
BASE_DIR = Path(__file__).resolve().parent

# Data
DATA_DIR = BASE_DIR / "Data"
DATA_PATH = DATA_DIR / "coupons.csv"

# Output
IMAGES_DIR = BASE_DIR / "images"

# Plot defaults (optional)
DEFAULT_FIGSIZE = (12, 6)
DEFAULT_FIGSIZE_SMALL = (10, 6)
