"""Project locations. BHASHA_ROOT overrides the root when the package runs outside a checkout."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("BHASHA_ROOT", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
MODELS = CACHE / "models"
RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"
CONFIGS = ROOT / "configs"
