"""Scenario-based routing evaluation (RQ2 / H2).

Replays scripted customer conversations through the dialogue manager in two modes:

* intent_only     - routing uses the intent classifier alone (line always NORMAL)
* intent_network  - routing also uses the line diagnosis (rules + Isolation Forest)

Metrics per mode
* correct_routing_rate  - final outcome and escalation timing both match expectations
* wrong_escalation_rate - escalated although self-help was expected to solve it
* unnecessary_steps     - self-help steps given to lines that needed a technician
* avg_turns             - bot turns until the conversation ends

Usage (from the project root):
    python -m ml.eval_routing
    python -m ml.eval_routing --scenarios data/scenarios/routing_scenarios.csv --nlu indobert

Scenario CSV columns: id, service_no, messages (user turns separated by "|"),
expected_final (RESOLVED|ESCALATE|OUT_OF_SCOPE), expected_immediate (1 = should
escalate without self-help, 0 = self-help first, blank = n/a), note.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from app.config import settings
from app.services.anomaly import AnomalyDetector, LineDiagnosis
from app.services.dialogue import DialogueConfig, SessionSnapshot, decide
from app.services.knowledge import INTENT_CATALOGUE
from app.services.nlu import load_classifier

STEPS = {i["code"]: i["steps"] for i in INTENT_CATALOGUE}
PRIORITY = {i["code"]: i["default_priority"] for i in INTENT_CATALOGUE}
END_ACTIONS = {"ESCALATE", "RESOLVED", "OUT_OF_SCOPE", "MASS_OUTAGE", "GOODBYE"}


def simulate(messages: list[str], diagnose, classifier, cfg: DialogueConfig) -> dict:
    snap = SessionSnapshot()
    steps_given, turns, final = 0, 0, "INCOMPLETE"
    first_technical_turn_action = None
    for msg in messages:
        d = decide(snap, msg, classify=classifier.predict, diagnose=diagnose,
                   get_steps=lambda c: STEPS.get(c, []), intent_priority=lambda c: PRIORITY.get(c, "MEDIUM"), cfg=cfg)
        turns += 1
        if d.action == "TROUBLESHOOT":
            steps_given += 1
        if first_technical_turn_action is None and d.action in {"TROUBLESHOOT", "ESCALATE"}:
            first_technical_turn_action = d.action
        snap = SessionSnapshot(state=d.new_state, current_intent=d.intent, current_step=d.step, max_steps=d.max_steps,
                               line_status=d.line_status, clarification_count=d.clarification_count,
                               ticket_no="SIM" if d.action == "ESCALATE" else None, ticket_status="ASSIGNED")
        if d.action in END_ACTIONS:
            final = "OUT_OF_SCOPE" if d.action == "GOODBYE" else d.action
            break
    return {"final": final, "steps_given": steps_given, "turns": turns,
            "escalated_immediately": first_technical_turn_action == "ESCALATE"}


def evaluate(scenarios: pd.DataFrame, detector: AnomalyDetector, classifier, network: pd.DataFrame, cfg: DialogueConfig):
    lines = {r["service_no"]: r for r in network.to_dict(orient="records")}
    rows = []
    for sc in scenarios.to_dict(orient="records"):
        msgs = [m.strip() for m in str(sc["messages"]).split("|") if m.strip()]
        line = lines.get(sc["service_no"])
        real_diag = detector.diagnose(line)
        for mode, diag_fn in {
            "intent_only": lambda: LineDiagnosis(status="NORMAL", reasons=["(mode intent_only)"]),
            "intent_network": lambda line=line: detector.diagnose(line),
        }.items():
            res = simulate(msgs, diag_fn, classifier, cfg)
            exp_final = sc["expected_final"]
            exp_imm = sc.get("expected_immediate")
            exp_imm = None if pd.isna(exp_imm) or exp_imm == "" else bool(int(exp_imm))
            timing_ok = exp_imm is None or exp_final != "ESCALATE" or res["escalated_immediately"] == exp_imm
            rows.append({
                "id": sc["id"], "mode": mode, "service_no": sc["service_no"], "line_status": real_diag.status,
                "expected_final": exp_final, "final": res["final"], "expected_immediate": exp_imm,
                "escalated_immediately": res["escalated_immediately"], "steps_given": res["steps_given"],
                "turns": res["turns"], "correct": res["final"] == exp_final and timing_ok,
                "wrong_escalation": res["final"] == "ESCALATE" and exp_final == "RESOLVED",
                "unnecessary_steps": res["steps_given"] if exp_imm is True else 0,
            })
    detail = pd.DataFrame(rows)
    summary = {
        mode: {
            "n": int(len(g)),
            "correct_routing_rate": round(float(g["correct"].mean()), 4),
            "wrong_escalation_rate": round(float(g["wrong_escalation"].mean()), 4),
            "unnecessary_steps_total": int(g["unnecessary_steps"].sum()),
            "avg_turns": round(float(g["turns"].mean()), 2),
        }
        for mode, g in detail.groupby("mode")
    }
    return detail, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenarios", type=Path, default=Path("data/scenarios/routing_scenarios.csv"))
    ap.add_argument("--nlu", default=settings.nlu_backend, choices=["keyword", "indobert"])
    ap.add_argument("--out", type=Path, default=Path("docs/routing_eval"))
    args = ap.parse_args(argv)

    classifier = load_classifier(args.nlu, settings.indobert_model_dir)
    detector = AnomalyDetector.load_or_train(settings.isolation_forest_path, settings.network_data_csv,
                                             settings.rx_warning_dbm, settings.rx_critical_dbm)
    network = pd.read_csv(settings.network_data_csv)
    detail, summary = evaluate(pd.read_csv(args.scenarios), detector, classifier, network,
                               DialogueConfig(settings.confidence_threshold, settings.max_clarifications))
    args.out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.out / f"detail_{classifier.name}.csv", index=False)
    (args.out / f"summary_{classifier.name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"NLU model: {classifier.name}")
    print(json.dumps(summary, indent=2))
    wrong = detail[~detail["correct"]][["id", "mode", "line_status", "expected_final", "final", "escalated_immediately", "steps_given"]]
    if len(wrong):
        print("\nMis-routed scenarios:\n" + wrong.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
