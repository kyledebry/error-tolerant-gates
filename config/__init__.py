"""Configuration and styling package of the analysis and figure code."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".cache" / "matplotlib"))

DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
EXPORTS_DIR = REPO_ROOT / "exports"
RESULTS_DIR = REPO_ROOT / "results"
REGISTRY_FILE = REPO_ROOT / "registry" / "experiments.yaml"
