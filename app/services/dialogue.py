"""Dialogue manager: decides the bot's next action for one user turn.

This module is pure logic (no database, no web framework) so every routing rule
can be unit-tested and evaluated with scenario scripts (RQ2). Persistence lives
in chat_service.py.

Routing summary
---------------
1. Explicit request for a technician -> ESCALATE.
2. While troubleshooting: "sudah normal" -> RESOLVED; "belum" -> next step, or
   ESCALATE when the allowed steps are used up.
3. Greeting / thanks -> GREET / GOODBYE.
4. Classify the complaint (IndoBERT or keyword baseline):
   * confidence < threshold -> CLARIFY (after N tries -> ESCALATE to an agent)
   * OUT_OF_SCOPE -> redirect to 188 / myIndiHome
5. Technical intent -> mass-outage check, then line diagnosis:
   * FAULT / DEGRADED -> ESCALATE immediately (self-help cannot fix it)
   * SUSPECT -> one self-help step, then ESCALATE
   * NORMAL / UNKNOWN -> full self-help steps, then ESCALATE if unresolved
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from app.services import responses as R
from app.services.anomaly import LineDiagnosis
from app.services.nlu import Prediction
from app.services.outage import OutageInfo
from app.services.preprocess import normalize

_GREETING = re.compile(r"\b(halo|hallo|hai|hi|hello|pagi|siang|sore|malam|selamat|assalamualaikum|permisi|p)\b")
_THANKS = re.compile(r"\b(terima kasih|makasih|thanks|thank you|thx|tq)\b")
_FILLER = re.compile(r"\b(kak|kakak|admin|ya|dong|nih|ok|oke|banyak|sekali|semua|mas|mbak|pak|bu)\b|[!?.,]")


def _only(pattern: re.Pattern, text_norm: str) -> bool:
    """True when the message is only small talk (e.g. 'halo kak', 'makasih ya min')."""
    if not pattern.search(text_norm):
        return False
    rest = _FILLER.sub(" ", pattern.sub(" ", text_norm))
    return not rest.strip()
_ASK_TECH = re.compile(r"((minta|tolong|butuh|perlu|kirim|kirimkan|datangkan|panggil)\b.*\bteknisi)|(teknisi\b.*\b(datang|ke rumah))")
_NO = re.compile(r"\b(belum|masih|gagal|tetap|sama saja|percuma|tidak (bisa|berhasil|normal|ada perubahan|juga))\b")
_YES = re.compile(r"(\bberhasil\b|\bnormal\b|sudah bisa|bisa lagi|\blancar\b|\bberes\b|\baman\b|\bsip\b|\boke\b|\bok\b|^sudah[.!]?$|^ya[.!]?$|^iya[.!]?$|^bisa[.!]?$)")
_OTHER = re.compile(r"^lainnya[.!]?$")


@dataclass
class SessionSnapshot:
    state: str = "NEW"
    current_intent: str | None = None
    current_step: int = 0
    max_steps: int = 0
    line_status: str | None = None
    clarification_count: int = 0
    customer_name: str = "Pelanggan"
    ticket_no: str | None = None
    ticket_status: str | None = None


@dataclass
class Decision:
    action: str  # GREET|CLARIFY|OUT_OF_SCOPE|TROUBLESHOOT|ESCALATE|RESOLVED|GOODBYE|ALREADY_ESCALATED|ASK_YES_NO|MASS_OUTAGE
    reply: str
    new_state: str
    intent: str | None = None
    confidence: float | None = None
    model: str | None = None
    step: int = 0
    max_steps: int = 0
    line_status: str | None = None
    clarification_count: int = 0
    quick_replies: list[str] = field(default_factory=list)
    priority: str | None = None  # set when action == ESCALATE
    escalation_reason: str | None = None
    diagnosis: dict | None = None


@dataclass
class DialogueConfig:
    confidence_threshold: float = 0.60
    max_clarifications: int = 2


TECHNICAL_INTENTS = {"NO_INTERNET", "INTERNET_LAMBAT", "KONEKSI_TIDAK_STABIL", "GANGGUAN_PERANGKAT"}


def yes_no(text_norm: str) -> str | None:
    if _NO.search(text_norm):
        return "NO"
    if _YES.search(text_norm):
        return "YES"
    return None


def decide(
    snap: SessionSnapshot,
    text: str,
    classify: Callable[[str], Prediction],
    diagnose: Callable[[], LineDiagnosis],
    get_steps: Callable[[str], list[str]],
    intent_priority: Callable[[str], str],
    outage: Callable[[], OutageInfo | None] = lambda: None,
    cfg: DialogueConfig | None = None,
) -> Decision:
    cfg = cfg or DialogueConfig()
    t = normalize(text)

    def keep(**kw) -> Decision:
        base = dict(
            new_state=snap.state, intent=snap.current_intent, step=snap.current_step, max_steps=snap.max_steps,
            line_status=snap.line_status, clarification_count=snap.clarification_count,
        )
        base.update(kw)
        return Decision(**base)

    def escalate(intent: str | None, priority: str, reason: str, prefix: str = "", diag: LineDiagnosis | None = None, **kw) -> Decision:
        # The ESCALATED reply (ticket number, technician) is filled in by chat_service.
        return keep(
            action="ESCALATE", reply=prefix, new_state="ESCALATED", intent=intent or "UNCLASSIFIED",
            priority=priority, escalation_reason=reason, diagnosis=diag.to_dict() if diag else None, **kw,
        )

    # 0. Already escalated: report ticket status instead of starting over.
    if snap.state == "ESCALATED":
        if _only(_THANKS, t):
            return keep(action="GOODBYE", reply=R.GOODBYE)
        return keep(action="ALREADY_ESCALATED",
                    reply=R.ALREADY_ESCALATED.format(ticket_no=snap.ticket_no, status=snap.ticket_status))

    # 1. Customer explicitly asks for a technician.
    if _ASK_TECH.search(t):
        intent = snap.current_intent
        return escalate(intent, intent_priority(intent) if intent else "MEDIUM", "Permintaan teknisi oleh pelanggan")

    # 2. Mid-troubleshooting: interpret the yes/no answer.
    if snap.state == "TROUBLESHOOTING" and snap.current_intent:
        ans = yes_no(t)
        if ans == "YES":
            return keep(action="RESOLVED", reply=R.RESOLVED, new_state="RESOLVED")
        if ans == "NO":
            nxt = snap.current_step + 1
            if nxt >= snap.max_steps:
                prio = "HIGH" if snap.line_status == "SUSPECT" else intent_priority(snap.current_intent)
                return escalate(snap.current_intent, prio, "Self-troubleshooting tidak berhasil")
            steps = get_steps(snap.current_intent)
            return keep(action="TROUBLESHOOT", new_state="TROUBLESHOOTING", step=nxt,
                        reply=R.STEP.format(n=nxt + 1, instruction=steps[nxt]), quick_replies=R.STEP_QUICK_REPLIES)
        # Not a yes/no answer: maybe a new complaint, otherwise ask again below.

    # 3. Small talk.
    if _only(_GREETING, t):
        return keep(action="GREET", reply=R.GREETING.format(name=snap.customer_name))
    if _only(_THANKS, t):
        return keep(action="GOODBYE", reply=R.GOODBYE, new_state="CLOSED")
    if _OTHER.search(t):
        return keep(action="OUT_OF_SCOPE", reply=R.OUT_OF_SCOPE, intent="OUT_OF_SCOPE", new_state="CLOSED")

    # 4. Classify.
    pred = classify(text)
    meta = dict(confidence=pred.confidence, model=pred.model)

    if snap.state == "TROUBLESHOOTING" and (pred.confidence < cfg.confidence_threshold or pred.intent == snap.current_intent):
        return keep(action="ASK_YES_NO", reply=R.ASK_YES_NO, quick_replies=R.STEP_QUICK_REPLIES, **meta)

    if pred.confidence < cfg.confidence_threshold:
        if snap.clarification_count >= cfg.max_clarifications:
            return escalate(None, "LOW", "Intent tidak dapat dipastikan setelah klarifikasi", **meta)
        return keep(action="CLARIFY", reply=R.CLARIFY, new_state="CLARIFYING", quick_replies=R.CLARIFY_OPTIONS,
                    clarification_count=snap.clarification_count + 1, intent=None, **meta)

    if pred.intent not in TECHNICAL_INTENTS:
        return keep(action="OUT_OF_SCOPE", reply=R.OUT_OF_SCOPE, intent=pred.intent, new_state="CLOSED", **meta)

    intent = pred.intent
    ack = R.INTENT_ACK[intent]

    # 5a. Mass outage (GAMAS): no individual ticket.
    info = outage()
    if info and info.active:
        return keep(action="MASS_OUTAGE", reply=f"{ack} {R.MASS_OUTAGE.format(detail=info.detail)}",
                    intent=intent, new_state="CLOSED", **meta)

    # 5b. Line diagnosis (mock iBooster + Isolation Forest).
    diag = diagnose()
    if diag.needs_technician:
        prio = "HIGH" if diag.status == "FAULT" else "MEDIUM"
        prefix = f"{ack} {R.LINE_FAULT.format(reasons='; '.join(diag.reasons))}"
        return escalate(intent, prio, f"Diagnosa jaringan: {diag.status}", prefix=prefix, diag=diag,
                        line_status=diag.status, **meta)

    steps = get_steps(intent)
    if not steps:
        return escalate(intent, intent_priority(intent), "Tidak ada langkah self-help", diag=diag, **meta)
    allowed = 1 if diag.status == "SUSPECT" else len(steps)
    note = f" {R.SUSPECT_NOTE}" if diag.status == "SUSPECT" else ""
    return keep(
        action="TROUBLESHOOT", new_state="TROUBLESHOOTING", intent=intent, step=0, max_steps=allowed,
        line_status=diag.status, clarification_count=0, diagnosis=diag.to_dict(),
        reply=f"{ack}{note}\n\n{R.STEP.format(n=1, instruction=steps[0])}", quick_replies=R.STEP_QUICK_REPLIES, **meta,
    )
