"""Ticket creation, technician assignment and status updates."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import NetworkStatus, Technician, Ticket, TicketLog

OPEN_STATUSES = {"OPEN", "ASSIGNED", "ON_THE_WAY", "IN_PROGRESS"}
CLOSED_STATUSES = {"RESOLVED", "CLOSED"}
ALL_STATUSES = OPEN_STATUSES | CLOSED_STATUSES
STATUS_TO_STEP = {
    "OPEN": 1,
    "ASSIGNED": 2,
    "ON_THE_WAY": 3,
    "IN_PROGRESS": 3,
    "RESOLVED": 4,
    "CLOSED": 4,
}
STEP_TO_STATUS = {
    1: "OPEN",
    2: "ASSIGNED",
    3: "IN_PROGRESS",
    4: "RESOLVED",
}
# Allowed transitions keep the lifecycle consistent for the technician app.
TRANSITIONS = {
    "OPEN": {"ASSIGNED", "CLOSED"},
    "ASSIGNED": {"ON_THE_WAY", "IN_PROGRESS", "RESOLVED", "CLOSED"},
    "ON_THE_WAY": {"IN_PROGRESS", "RESOLVED", "CLOSED"},
    "IN_PROGRESS": {"RESOLVED", "CLOSED"},
    "RESOLVED": {"CLOSED", "IN_PROGRESS"},
    "CLOSED": set(),
}


class TicketError(ValueError):
    pass


def pick_technician(db: Session, area: str | None) -> Technician | None:
    """Least-loaded available technician in the customer's area, else anywhere."""
    base = select(Technician).where(Technician.available.is_(True)).order_by(Technician.active_tickets, Technician.id)
    if area:
        tech = db.scalars(base.where(Technician.area == area)).first()
        if tech:
            return tech
    return db.scalars(base).first()


def create_ticket(
    db: Session,
    *,
    service_no: str,
    intent_code: str,
    priority: str,
    summary: str,
    diagnosis: dict | None = None,
    session_id: str | None = None,
) -> Ticket:
    ticket = Ticket(
        ticket_no="PENDING",
        session_id=session_id,
        service_no=service_no,
        intent_code=intent_code,
        priority=priority,
        summary=summary,
        diagnosis_json=json.dumps(diagnosis or {}, default=str),
        status="OPEN",
    )
    db.add(ticket)
    db.flush()  # get the autoincrement id
    ticket.ticket_no = f"IND{datetime.now(timezone.utc):%y%m%d}-{ticket.id:05d}"
    ticket.logs.append(TicketLog(status="OPEN", note=summary))

    line = db.get(NetworkStatus, service_no)
    tech = pick_technician(db, line.area if line else None)
    if tech:
        ticket.technician = tech
        ticket.status = "ASSIGNED"
        tech.active_tickets += 1
        ticket.logs.append(TicketLog(status="ASSIGNED", note=f"Ditugaskan ke {tech.name} ({tech.area})"))
    db.flush()
    return ticket


def update_status(db: Session, ticket: Ticket, new_status: str, note: str = "") -> Ticket:
    new_status = new_status.upper()
    if new_status not in ALL_STATUSES:
        raise TicketError(f"Status tidak dikenal: {new_status}")
    if new_status not in TRANSITIONS[ticket.status]:
        raise TicketError(f"Tidak bisa mengubah status dari {ticket.status} ke {new_status}")
    was_open = ticket.status in OPEN_STATUSES
    ticket.status = new_status
    ticket.logs.append(TicketLog(status=new_status, note=note))
    if ticket.technician:
        if was_open and new_status in CLOSED_STATUSES:
            ticket.technician.active_tickets = max(0, ticket.technician.active_tickets - 1)
        elif not was_open and new_status in OPEN_STATUSES:
            ticket.technician.active_tickets += 1
    db.flush()
    return ticket


def set_step(db: Session, ticket: Ticket, step: int, note: str = "") -> Ticket:
    """Update a ticket via the 1..4 mobile stepper without breaking workload counts."""
    if step not in STEP_TO_STATUS:
        raise TicketError(f"Step tidak valid: {step} (harus 1-4)")
    new_status = STEP_TO_STATUS[step]
    was_open = ticket.status in OPEN_STATUSES
    ticket.status = new_status
    ticket.logs.append(TicketLog(status=new_status, note=note or f"Progres langkah {step}"))
    if ticket.technician:
        if was_open and new_status in CLOSED_STATUSES:
            ticket.technician.active_tickets = max(0, ticket.technician.active_tickets - 1)
        elif not was_open and new_status in OPEN_STATUSES:
            ticket.technician.active_tickets += 1
    db.flush()
    return ticket
