"""Train the Isolation Forest line-anomaly model on anonymised telemetry.

Usage (from the project root):
    python -m ml.train_isolation_forest
    python -m ml.train_isolation_forest --contamination 0.05 --report docs/isolation_forest_report.json

Training set: lines whose ONU link is ONLINE and whose optical features are all
present. Hard faults (LOS, dying gasp, offline) are handled by rules in
app/services/anomaly.py, so the forest learns what a "healthy-looking" line is
and flags subtle outliers among them.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

from app.services.anomaly import FEATURES


def load_training_frame(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    online = df[df["onu_link_status"] == "ONLINE"]
    return online.dropna(subset=FEATURES)


def train(df: pd.DataFrame, contamination: float = 0.05, seed: int = 42) -> IsolationForest:
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed)
    model.fit(df[FEATURES].to_numpy(dtype=float))
    return model


def summarize(model: IsolationForest, df: pd.DataFrame) -> dict:
    X = df[FEATURES].to_numpy(dtype=float)
    flags = model.predict(X) == -1
    scores = -model.decision_function(X)
    flagged = df[flags]
    return {
        "n_train": int(len(df)),
        "n_flagged": int(flags.sum()),
        "flag_rate": round(float(flags.mean()), 4),
        "score_quantiles": {q: round(float(np.quantile(scores, q)), 4) for q in (0.5, 0.9, 0.95, 0.99)},
        "feature_medians_all": {f: round(float(df[f].median()), 2) for f in FEATURES},
        "feature_medians_flagged": {f: round(float(flagged[f].median()), 2) for f in FEATURES} if len(flagged) else {},
        "flagged_examples": flagged.assign(anomaly_score=scores[flags].round(4))
        .sort_values("anomaly_score", ascending=False)
        .head(10)[["service_no", *FEATURES, "anomaly_score"]]
        .to_dict(orient="records"),
    }


def train_and_save(csv_path: Path, model_path: Path, contamination: float = 0.05, report_path: Path | None = None) -> dict:
    df = load_training_frame(csv_path)
    model = train(df, contamination)
    bundle = {
        "model": model,
        "features": FEATURES,
        "contamination": contamination,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(df)),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summarize(model, df), indent=2, default=str), encoding="utf-8")
    return bundle


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=Path("data/processed/network_status.csv"))
    ap.add_argument("--out", type=Path, default=Path("models/isolation_forest.joblib"))
    ap.add_argument("--contamination", type=float, default=0.05)
    ap.add_argument("--report", type=Path, default=Path("docs/isolation_forest_report.json"))
    args = ap.parse_args(argv)
    bundle = train_and_save(args.csv, args.out, args.contamination, args.report)
    print(f"Trained on {bundle['n_train']} ONLINE lines -> {args.out}")
    print(f"Report -> {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
