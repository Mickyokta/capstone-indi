import json

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.models import Intent, NetworkStatus, Technician, Ticket, TicketChatMessage
from app.schemas import (
    IntentOut,
    TechnicianOut,
    TicketChatMessageIn,
    TicketChatMessageOut,
    TicketConfirmIn,
    TicketCreateIn,
    TicketLogOut,
    TicketOut,
    TicketStatusIn,
    TicketStepIn,
    TicketStepOut,
)
from app.services.customers import resolve_service_no
from app.services.ticketing import STATUS_TO_STEP, TicketError, create_ticket, set_step, update_status

router = APIRouter()

_INTENT_TITLES = {
    "NO_INTERNET": "Internet Mati Total / Gangguan Koneksi",
    "INTERNET_LAMBAT": "Kecepatan Internet Lambat / Redaman",
    "KONEKSI_TIDAK_STABIL": "Koneksi Putus-Putus / Tidak Stabil",
    "GANGGUAN_PERANGKAT": "Gangguan Perangkat Modem / ONT / STB",
    "OUT_OF_SCOPE": "Pertanyaan Layanan / Administrasi",
    "UNCLASSIFIED": "Keluhan Pelanggan (Perlu Tindak Lanjut)",
}


def build_diagnostic_summary(t: Ticket, diag: dict) -> str:
    reasons = diag.get("reasons") or []
    metrics = diag.get("metrics") or {}
    rx = metrics.get("onu_rx_dbm")
    parts = [t.summary] if t.summary else []
    if reasons:
        parts.append("; ".join(str(r) for r in reasons))
    if rx is not None:
        parts.append(f"Rx {rx} dBm")
    return " • ".join(parts) if parts else "Terdeteksi kendala jaringan pada saluran."


def _ticket_out(t: Ticket, db: Session) -> TicketOut:
    diag = json.loads(t.diagnosis_json or "{}")
    intent = db.get(Intent, t.intent_code)
    line = db.get(NetworkStatus, t.service_no)
    step = STATUS_TO_STEP.get(t.status, 1)
    eta = "Selesai Ditangani" if step >= 4 else "Maks. 3 Jam Hari Ini"
    title = intent.name if intent else _INTENT_TITLES.get(t.intent_code, t.intent_code)
    tech_out = TechnicianOut.model_validate(t.technician) if t.technician else None
    area = (t.technician.area if t.technician else None) or (line.area if line and line.area else "Jakarta Pusat")

    return TicketOut(
        id=t.id,
        ticket_no=t.ticket_no,
        ticket_number=t.ticket_no,
        service_no=t.service_no,
        intent_code=t.intent_code,
        title=title,
        category=t.intent_code,
        status=t.status,
        current_step=step,
        priority=t.priority,
        eta=eta,
        summary=t.summary,
        diagnostic_summary=build_diagnostic_summary(t, diag),
        diagnosis=diag,
        technician=tech_out,
        technician_name=t.technician.name if t.technician else None,
        technician_phone=t.technician.phone if t.technician else None,
        area=area,
        session_id=t.session_id,
        created_at=t.created_at,
        updated_at=t.updated_at,
        logs=[TicketLogOut.model_validate(log) for log in t.logs],
    )


def _get_ticket(db: Session, ticket_ref: str) -> Ticket:
    q = select(Ticket).options(selectinload(Ticket.logs), selectinload(Ticket.technician))
    if ticket_ref.isdigit():
        t = db.scalars(q.where(Ticket.id == int(ticket_ref))).first()
    else:
        t = db.scalars(q.where(Ticket.ticket_no == ticket_ref)).first()
    if not t:
        raise HTTPException(404, "Ticket not found")
    return t


@router.get("/tickets", response_model=list[TicketOut], tags=["tickets"])
def list_tickets(
    status: str | None = Query(None),
    service_no: str | None = Query(None),
    customer_id: str | None = Query(None, description="Opsional (kompatibilitas mobile): dipetakan ke service_no."),
    technician_id: int | None = Query(None),
    db: Session = Depends(get_db),
):
    q = select(Ticket).options(selectinload(Ticket.logs), selectinload(Ticket.technician)).order_by(Ticket.id.desc())
    if status:
        q = q.where(Ticket.status == status.upper())
    target_service = service_no or (resolve_service_no(db, customer_id=customer_id) if customer_id else None)
    if target_service:
        q = q.where(Ticket.service_no == target_service)
    if technician_id:
        q = q.where(Ticket.technician_id == technician_id)
    return [_ticket_out(t, db) for t in db.scalars(q)]


@router.post("/tickets", response_model=TicketOut, tags=["tickets"], summary="Buat tiket gangguan secara manual")
def create_ticket_endpoint(body: TicketCreateIn, db: Session = Depends(get_db)):
    service_no = resolve_service_no(db, service_no=body.service_no, customer_id=body.customer_id)
    summary = body.diagnostic_summary.strip() or body.title.strip()
    ticket = create_ticket(
        db,
        service_no=service_no,
        intent_code=body.category.upper(),
        priority=body.priority.upper(),
        summary=summary,
        diagnosis={"source": "manual", "title": body.title},
    )
    db.commit()
    db.refresh(ticket)
    return _ticket_out(ticket, db)


@router.get("/tickets/{ticket_no}", response_model=TicketOut, tags=["tickets"])
def get_ticket(ticket_no: str, db: Session = Depends(get_db)):
    return _ticket_out(_get_ticket(db, ticket_no), db)


@router.patch("/tickets/{ticket_no}/status", response_model=TicketOut, tags=["tickets"])
def patch_ticket_status(ticket_no: str, body: TicketStatusIn, db: Session = Depends(get_db)):
    t = _get_ticket(db, ticket_no)
    try:
        update_status(db, t, body.status, body.note)
    except TicketError as exc:
        raise HTTPException(400, str(exc)) from exc
    db.commit()
    return _ticket_out(t, db)


@router.patch(
    "/tickets/{ticket_id}/step",
    response_model=TicketStepOut,
    tags=["tickets"],
    summary="Perbarui progres langkah tiket (1-4, kompatibilitas mobile)",
)
def patch_ticket_step(ticket_id: str, body: TicketStepIn, db: Session = Depends(get_db)):
    t = _get_ticket(db, ticket_id)
    try:
        set_step(db, t, body.step, body.note)
    except TicketError as exc:
        raise HTTPException(400, str(exc)) from exc
    db.commit()
    return TicketStepOut(
        status="SUCCESS",
        current_step=STATUS_TO_STEP.get(t.status, body.step),
        ticket_status=t.status,
        ticket_no=t.ticket_no,
    )


@router.patch(
    "/tickets/{ticket_ref}/confirm",
    response_model=TicketOut,
    tags=["tickets"],
    summary="Konfirmasi pelanggan setelah tiket selesai (dari indicare-capstone)",
)
def confirm_ticket(ticket_ref: str, body: TicketConfirmIn, db: Session = Depends(get_db)):
    t = _get_ticket(db, ticket_ref)
    if t.status != "RESOLVED":
        raise HTTPException(400, f"Konfirmasi hanya berlaku saat status RESOLVED (saat ini {t.status})")
    if body.teratasi:
        update_status(db, t, "CLOSED", "Pelanggan mengonfirmasi gangguan teratasi")
    else:
        update_status(db, t, "IN_PROGRESS", "Pelanggan melaporkan gangguan belum teratasi")
        db.add(TicketChatMessage(ticket_id=t.id, sender="pelanggan", text="Gangguan masih terasa setelah perbaikan, mohon dicek kembali."))
    db.commit()
    return _ticket_out(t, db)


@router.get(
    "/tickets/{ticket_ref}/messages",
    response_model=list[TicketChatMessageOut],
    tags=["tickets"],
    summary="Daftar pesan chat pelanggan-teknisi di tiket (dari indicare-capstone)",
)
def list_ticket_messages(ticket_ref: str, db: Session = Depends(get_db)):
    t = _get_ticket(db, ticket_ref)
    return list(db.scalars(select(TicketChatMessage).where(TicketChatMessage.ticket_id == t.id).order_by(TicketChatMessage.id)))


@router.post(
    "/tickets/{ticket_ref}/messages",
    response_model=TicketChatMessageOut,
    tags=["tickets"],
    summary="Kirim pesan chat pelanggan/teknisi di tiket (dari indicare-capstone)",
)
def post_ticket_message(ticket_ref: str, body: TicketChatMessageIn, db: Session = Depends(get_db)):
    t = _get_ticket(db, ticket_ref)
    msg = TicketChatMessage(ticket_id=t.id, sender=body.sender, text=body.text)
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


@router.get("/technicians", response_model=list[TechnicianOut], tags=["technicians"])
def list_technicians(db: Session = Depends(get_db)):
    return list(db.scalars(select(Technician).order_by(Technician.id)))


@router.get("/intents", response_model=list[IntentOut], tags=["knowledge base"])
def list_intents(db: Session = Depends(get_db)):
    return list(db.scalars(select(Intent).options(selectinload(Intent.steps))))
