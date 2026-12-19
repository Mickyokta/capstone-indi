"""Line diagnosis: hard-fault rules + Isolation Forest anomaly detection.

Decision layers, in order:
1. Hard faults from link status (LOS, DYING GASP, OFFLINE) or a stopped
   session -> FAULT. These need a technician; self-help cannot fix them.
2. Optical power thresholds on ONU Rx (critical -> FAULT, warning -> DEGRADED).
3. Isolation Forest over optical/physical features for lines that look ONLINE.
   An outlier with no rule violation -> SUSPECT. The forest flags statistical
   outliers in both directions (including unusually *strong* signal), so on its
   own it shortens self-help to one step instead of dispatching a technician.
4. Otherwise NORMAL. Missing readings -> UNKNOWN for that layer; values are
   never imputed as 0 (see ATURAN_TEKNIS_DRAFT in the source dataset).

Status order (worst first): FAULT > DEGRADED > SUSPECT > NORMAL, UNKNOWN.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

FEATURES = ["onu_rx_dbm", "onu_tx_dbm", "olt_rx_dbm", "olt_tx_dbm", "fiber_length_m"]
HARD_FAULT_LINK = {"LOS", "DYING GASP", "OFFLINE"}
STOPPED_SESSION = {"STOP"}


def normalize_dbm(raw: Any) -> float | None:
    """Convert raw iBooster power values to dBm.

    The export mixes two scales: "-20.75" (dBm) and "-20750" (dBm x 1000).
    "-", "" and 0 mean no reading and return None.
    """
    if raw is None:
        return None
    s = str(raw).strip().replace(",", ".")
    if s in {"", "-", "nan", "NaN", "None"}:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v == 0:
        return None
    if abs(v) > 100:
        v = v / 1000.0
    return round(v, 2)


@dataclass
class LineDiagnosis:
    status: str  # FAULT | DEGRADED | SUSPECT | NORMAL | UNKNOWN
    reasons: list[str] = field(default_factory=list)
    anomaly_score: float | None = None  # higher = more anomalous
    is_anomaly: bool | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_technician(self) -> bool:
        return self.status in {"FAULT", "DEGRADED"}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["needs_technician"] = self.needs_technician
        return d


class AnomalyDetector:
    def __init__(self, rx_warning: float, rx_critical: float, bundle: dict | None = None) -> None:
        self.rx_warning = rx_warning
        self.rx_critical = rx_critical
        self.bundle = bundle  # {"model": IsolationForest, "features": [...], ...}

    # ---- loading / training ------------------------------------------------ #
    @classmethod
    def load_or_train(cls, model_path: Path, csv_path: Path, rx_warning: float, rx_critical: float) -> AnomalyDetector:
        bundle = None
        try:
            import joblib

            if model_path.exists():
                bundle = joblib.load(model_path)
            elif csv_path.exists():
                from ml.train_isolation_forest import train_and_save

                bundle = train_and_save(csv_path, model_path)
            else:
                log.warning("No Isolation Forest model or training CSV found; using rules only")
        except Exception as exc:  # incompatible pickle, missing sklearn, etc.
            log.warning("Isolation Forest unavailable (%s); using rules only", exc)
        return cls(rx_warning, rx_critical, bundle)

    # ---- inference --------------------------------------------------------- #
    def _iforest(self, row: dict[str, Any]) -> tuple[bool | None, float | None]:
        if not self.bundle:
            return None, None
        feats = self.bundle["features"]
        values = [row.get(f) for f in feats]
        if any(v is None for v in values):
            return None, None
        import numpy as np

        X = np.array([values], dtype=float)
        model = self.bundle["model"]
        # sklearn: decision_function > 0 normal, < 0 outlier. Flip so higher = worse.
        score = float(-model.decision_function(X)[0])
        return bool(model.predict(X)[0] == -1), round(score, 4)

    def diagnose(self, row: dict[str, Any] | None) -> LineDiagnosis:
        if row is None:
            return LineDiagnosis(status="UNKNOWN", reasons=["Data jaringan untuk nomor layanan ini tidak ditemukan"])
        # Treat NaN (pandas) the same as None (database): "no reading".
        row = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}

        metrics = {k: row.get(k) for k in ["onu_link_status", "connection_status", *FEATURES, "profile_down_mbps"]}
        link = (row.get("onu_link_status") or "").upper()
        conn = (row.get("connection_status") or "").upper()
        reasons: list[str] = []

        if link in HARD_FAULT_LINK:
            reasons.append(f"Status ONU {link}")
        if conn in STOPPED_SESSION:
            reasons.append("Sesi internet terhenti (STOP)")
        if reasons:
            return LineDiagnosis(status="FAULT", reasons=reasons, metrics=metrics)

        rx = row.get("onu_rx_dbm")
        status = "NORMAL"
        if rx is not None:
            if rx < self.rx_critical:
                return LineDiagnosis(status="FAULT", reasons=[f"Redaman sangat buruk (Rx {rx} dBm)"], metrics=metrics)
            if rx < self.rx_warning:
                status = "DEGRADED"
                reasons.append(f"Redaman tinggi (Rx {rx} dBm)")

        is_anom, score = self._iforest(row)
        if is_anom:
            if status == "NORMAL":
                status = "SUSPECT"
            reasons.append("Pola parameter optik tidak biasa (Isolation Forest)")

        if status == "NORMAL" and link != "ONLINE":
            status = "UNKNOWN"
            reasons.append("Status ONU tidak tersedia")
        if status == "NORMAL" and rx is None and is_anom is None:
            status = "UNKNOWN"
            reasons.append("Data optik tidak lengkap")
        if status == "NORMAL":
            reasons.append("Parameter jaringan dalam batas normal")

        return LineDiagnosis(status=status, reasons=reasons, anomaly_score=score, is_anomaly=is_anom, metrics=metrics)
