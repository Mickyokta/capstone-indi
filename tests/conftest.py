"""Point the app at a throw-away database before any app module is imported."""

import os
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="indihome-test-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_tmp / 'test.db').as_posix()}"
os.environ["ISOLATION_FOREST_PATH"] = str(_tmp / "isolation_forest.joblib")
os.environ["NLU_BACKEND"] = "keyword"
os.environ["CLOUDFLARE_RADAR_TOKEN"] = ""
