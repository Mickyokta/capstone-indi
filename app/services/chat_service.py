"""Glue between the dialogue manager, the ML services and the database."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import ChatMessage, ChatSession, Intent, NetworkStatus, Ticket, TroubleshootStep
from app.services import responses as R
from app.services.anomaly import AnomalyDetector
from app.services.dialogue import Decision, DialogueConfig, SessionSnapshot, decide
from app.services.nlu import IntentClassifier
from app.services.ticketing import create_ticket

NETWORK_FIELDS = [
    "onu_link_status", "connection_status", "onu_rx_dbm", "onu_tx_dbm", "olt_rx_dbm", "olt_tx_dbm",
    "fiber_length_m", "profile_down_mbps", "area",
]


def network_row(db: Session, service_no: str) -> dict | None:
    line = db.get(NetworkStatus, service_no)
    return {f: getattr(line, f) for f in NETWORK_FIELDS} if line else None


@dataclass
class ChatResult:
    session: ChatSession
    decision: Decision
    ticket: Ticket | None


class ChatService:
    def __init__(self, classifier: IntentClassifier, detector: AnomalyDetector, outage_provider, cfg: DialogueConfig):
        self.classifier = classifier
        self.detector = detector
        self.outage_provider = outage_provider
        self.cfg = cfg

    def get_or_create_session(self, db: Session, session_id: str | None, service_no: str, name: str | None) -> ChatSession:
        if session_id:
            sess = db.get(ChatSession, session_id)
            if sess:
                return sess
        sess = ChatSession(service_no=service_no, customer_name=name or "Pelanggan", state="NEW",
                           current_step=0, max_steps=0, clarification_count=0)
        if session_id:
            sess.id = session_id
        db.add(sess)
        db.flush()
        return sess

    def handle_message(self, db: Session, *, session_id: str | None, service_no: str, text: str, customer_name: str | None = None) -> ChatResult:
        sess = self.get_or_create_session(db, session_id, service_no, customer_name)
        ticket = db.get(Ticket, sess.ticket_id) if sess.ticket_id else None
        db.add(ChatMessage(session_id=sess.id, sender="user", text=text))

        snap = SessionSnapshot(
            state=sess.state, current_intent=sess.current_intent, current_step=sess.current_step,
            max_steps=sess.max_steps, line_status=sess.line_status, clarification_count=sess.clarification_count,
            customer_name=sess.customer_name, ticket_no=ticket.ticket_no if ticket else None,
            ticket_status=ticket.status if ticket else None,
        )

        def get_steps(code: str) -> list[str]:
            return list(db.scalars(select(TroubleshootStep.instruction).where(TroubleshootStep.intent_code == code)
                                   .order_by(TroubleshootStep.step_order)))

        def intent_priority(code: str) -> str:
            intent = db.get(Intent, code)
            return intent.default_priority if intent else "MEDIUM"

        decision = decide(
            snap, text,
            classify=self.classifier.predict,
            diagnose=lambda: self.detector.diagnose(network_row(db, service_no)),
            get_steps=get_steps,
            intent_priority=intent_priority,
            outage=self.outage_provider.current,
            cfg=self.cfg,
        )

        if decision.action == "ESCALATE":
            ticket = create_ticket(
                db, service_no=service_no, intent_code=decision.intent or "UNCLASSIFIED",
                priority=decision.priority or "MEDIUM", summary=decision.escalation_reason or "",
                diagnosis=decision.diagnosis or self.detector.diagnose(network_row(db, service_no)).to_dict(),
                session_id=sess.id,
            )
            sess.ticket_id = ticket.id
            tech_line = (R.TECH_ASSIGNED.format(name=ticket.technician.name, area=ticket.technician.area)
                         if ticket.technician else R.TECH_PENDING)
            body = R.ESCALATED.format(ticket_no=ticket.ticket_no, priority=ticket.priority, technician_line=tech_line)
            decision.reply = f"{decision.reply} {body}".strip()

        sess.state = decision.new_state
        sess.current_intent = decision.intent
        sess.current_step = decision.step
        sess.max_steps = decision.max_steps
        sess.line_status = decision.line_status
        sess.clarification_count = decision.clarification_count
        db.add(ChatMessage(session_id=sess.id, sender="bot", text=decision.reply, intent=decision.intent,
                           confidence=decision.confidence, model=decision.model))
        db.commit()
        return ChatResult(session=sess, decision=decision, ticket=ticket)
