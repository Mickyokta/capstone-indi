"""Application settings, read from environment variables with safe defaults.

Every value can be overridden with an environment variable of the same name,
e.g. `set NLU_BACKEND=indobert` (Windows) or `export NLU_BACKEND=indobert`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines). Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    app_name: str = "IndiHome Complaint Conversational Agent API"
    api_prefix: str = "/api/v1"

    # Database: SQLite for development, PostgreSQL later, e.g.
    # postgresql+psycopg://user:pass@localhost:5432/indihome
    database_url: str = field(
        default_factory=lambda: _env("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'indihome.db').as_posix()}")
    )

    # NLU: "hybrid" (RF v2 + keyword), "random_forest", "keyword", or "indobert".
    nlu_backend: str = field(default_factory=lambda: _env("NLU_BACKEND", "hybrid"))
    rf_model_path: Path = field(
        default_factory=lambda: Path(_env("RF_MODEL_PATH", str(BASE_DIR / "models" / "random_forest_v2.pkl")))
    )
    indobert_model_dir: Path = field(
        default_factory=lambda: Path(_env("INDOBERT_MODEL_DIR", str(BASE_DIR / "models" / "indobert-intent")))
    )
    # Below this confidence the bot asks a clarifying question instead of acting.
    confidence_threshold: float = field(default_factory=lambda: float(_env("CONFIDENCE_THRESHOLD", "0.60")))
    max_clarifications: int = field(default_factory=lambda: int(_env("MAX_CLARIFICATIONS", "2")))

    # Network anomaly detection (mock iBooster + Isolation Forest).
    network_data_csv: Path = field(
        default_factory=lambda: Path(_env("NETWORK_DATA_CSV", str(BASE_DIR / "data" / "processed" / "network_status.csv")))
    )
    isolation_forest_path: Path = field(
        default_factory=lambda: Path(_env("ISOLATION_FOREST_PATH", str(BASE_DIR / "models" / "isolation_forest.joblib")))
    )
    # ONU Rx power thresholds in dBm. Placeholder values: confirm against Telkom SOP /
    # ITU-T G.984 class B+ budget and cite the source in the report before finalising.
    rx_warning_dbm: float = field(default_factory=lambda: float(_env("RX_WARNING_DBM", "-25.0")))
    rx_critical_dbm: float = field(default_factory=lambda: float(_env("RX_CRITICAL_DBM", "-27.0")))

    # Optional mass-outage check (Cloudflare Radar). Disabled when no token is set.
    cloudflare_radar_token: str = field(default_factory=lambda: _env("CLOUDFLARE_RADAR_TOKEN", ""))
    telkom_asn: int = field(default_factory=lambda: int(_env("TELKOM_ASN", "7713")))


settings = Settings()
