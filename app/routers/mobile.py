"""Mobile-app compatible endpoints (aligns capstone-project Flutter with capstone-indi)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import get_chat_service
from app.models import ChatSession, CustomerDevice, Intent, TroubleshootStep
from app.routers.tickets import build_diagnostic_summary
from app.schemas import (
    CustomerProfileOut,
    DeviceToggleOut,
    DiagnoseIn,
    DiagnoseOut,
    LoginIn,
    LoginOut,
    StatusMessageOut,
)
from app.services import responses as R
from app.services.chat_service import ChatService
from app.services.customers import build_customer_user, find_customer, resolve_service_no
from app.services.dialogue import yes_no
from app.services.preprocess import normalize

router = APIRouter(tags=["mobile compatibility"])

_REBOOT_RX = re.compile(r"\b(restart|reboot|soft-reboot)\b")
_BILLING_RX = re.compile(r"\b(tagihan|bayar|pembayaran|billing|isolir|lunas|denda)\b")

# Messages that only make sense as a reply to the previous bot message.
_FOLLOW_UP_RX = re.compile(
    r"^(belum|masih|tetap|gagal|sama saja|percuma|sudah|berhasil|normal|ya|iya|ok|oke|sip|aman|beres|lancar"
    r"|tidak (berhasil|ada perubahan))\b"
)
_RESUME_WINDOW = timedelta(minutes=30)

_INTENT_UI = {
    "NO_INTERNET": ("Gangguan Koneksi / Internet Mati Total", "HIGH"),
    "INTERNET_LAMBAT": ("Kecepatan Internet Lambat / Redaman", "MEDIUM"),
    "KONEKSI_TIDAK_STABIL": ("Koneksi Wi-Fi Putus-Putus", "MEDIUM"),
    "GANGGUAN_PERANGKAT": ("Gangguan Perangkat Modem / ONT / STB", "MEDIUM"),
    "OUT_OF_SCOPE": ("Panduan & Layanan Umum IndiHome", "LOW"),
    "UNCLASSIFIED": ("Keluhan Membutuhkan Klarifikasi", "LOW"),
}


def _resume_session_id(db: Session, service_no: str, text_norm: str) -> str | None:
    """Find the chat a follow-up answer belongs to when the client sends no session_id.

    The capstone-project Flutter app never sends session_id, so "belum" would
    otherwise start a new conversation and never reach a ticket.
    """
    answer = yes_no(text_norm)
    if answer is None or not _FOLLOW_UP_RX.search(text_norm):
        return None
    sess = db.scalars(
        select(ChatSession)
        .where(ChatSession.service_no == service_no, ChatSession.updated_at >= datetime.now(timezone.utc) - _RESUME_WINDOW)
        .order_by(ChatSession.updated_at.desc())
        .limit(1)
    ).first()
    if sess is None or sess.state not in {"TROUBLESHOOTING", "ESCALATED"}:
        return None
    if sess.state == "TROUBLESHOOTING" and answer == "NO":
        # This client already displayed every step at once, so none are left to try.
        sess.current_step = max(sess.max_steps - 1, 0)
    return sess.id


@router.post("/auth/login", response_model=LoginOut, summary="Login pelanggan demo (kompatibilitas mobile)")
def login(body: LoginIn, db: Session = Depends(get_db)):
    user, _ = build_customer_user(db, body.customer_id)
    return LoginOut(status="SUCCESS", message="Login berhasil", user=user)


@router.get(
    "/customer/{customer_id}",
    response_model=CustomerProfileOut,
    summary="Profil pelanggan, status optik iBooster, dan perangkat terhubung",
)
def get_customer(customer_id: str, db: Session = Depends(get_db)):
    user, devices = build_customer_user(db, customer_id)
    return CustomerProfileOut(user=user, devices=devices)


@router.post(
    "/diagnose",
    response_model=DiagnoseOut,
    summary="Diagnosis keluhan untuk aplikasi mobile (NLU + iBooster + Isolation Forest)",
)
def diagnose_issue(
    body: DiagnoseIn,
    db: Session = Depends(get_db),
    svc: ChatService = Depends(get_chat_service),
):
    service_no = resolve_service_no(db, service_no=body.service_no, customer_id=body.customer_id)
    user, _ = build_customer_user(db, body.customer_id or service_no)
    norm = normalize(body.text)

    result = svc.handle_message(
        db,
        session_id=body.session_id or _resume_session_id(db, service_no, norm),
        service_no=service_no,
        text=body.text,
        customer_name=user.name,
    )
    d = result.decision
    t = result.ticket
    intent_code = d.intent or "UNCLASSIFIED"
    intent_row = db.get(Intent, intent_code)
    steps = list(
        db.scalars(
            select(TroubleshootStep.instruction)
            .where(TroubleshootStep.intent_code == intent_code)
            .order_by(TroubleshootStep.step_order)
        )
    )

    default_title, default_sev = _INTENT_UI.get(intent_code, ("Diagnosis Layanan IndiHome", "LOW"))
    title = intent_row.name if intent_row else default_title
    severity = default_sev
    action_type = "FAQ_GUIDE"
    recommended_steps: list[str] = []
    message = d.reply
    ticket_data: dict | None = None

    if d.action == "ESCALATE" and t is not None:
        action_type = "CREATE_TICKET"
        severity = "CRITICAL" if t.priority == "HIGH" else "MEDIUM"
        diag = json.loads(t.diagnosis_json or "{}")
        diag_status = diag.get("status")
        if diag_status == "FAULT":
            title = "Gangguan Fisik / Sinyal Optik (Perlu Teknisi)"
        elif diag_status == "DEGRADED":
            title = "Redaman Optik Tinggi / Degradasi Sinyal"
        ticket_data = {
            "ticket_number": t.ticket_no,
            "title": title,
            "category": intent_code,
            "priority": t.priority,
            "eta": "Maks. 3 Jam Hari Ini",
            "technician_name": t.technician.name if t.technician else "Tim Teknisi Lapangan",
            "technician_phone": t.technician.phone if t.technician else "0800-0000-009",
            "area": t.technician.area if t.technician else user.service_no,
            "diagnostic_summary": build_diagnostic_summary(t, diag),
        }
    elif _REBOOT_RX.search(norm) and intent_code in {"GANGGUAN_PERANGKAT", "NO_INTERNET", "KONEKSI_TIDAK_STABIL"}:
        action_type = "REMOTE_REBOOT"
        severity = "HIGH"
        title = "Sistem Modem Freeze / Remote Soft-Reboot ONT"
        recommended_steps = steps
        cust = find_customer(db, body.customer_id or service_no)
        if cust:
            cust.ont_status_override = "REBOOTED"
            cust.last_reboot_at = datetime.now(timezone.utc)
            db.commit()
    elif d.action == "TROUBLESHOOT":
        action_type = "OPTIMIZE_BAND" if intent_code == "INTERNET_LAMBAT" else "TROUBLESHOOT"
        severity = "HIGH" if d.line_status == "SUSPECT" else default_sev
        ack = R.INTENT_ACK.get(intent_code, d.reply)
        note = f" {R.SUSPECT_NOTE}" if d.line_status == "SUSPECT" else ""
        message = f"{ack}{note}"
        recommended_steps = steps[:1] if d.line_status == "SUSPECT" else steps
        if d.step > 0:  # multi-turn client: show only the next step
            message = "Baik Kak, mari coba langkah berikutnya."
            recommended_steps = steps[d.step : d.step + 1]
    elif d.action == "CLARIFY":
        action_type = "CLARIFY"
        severity = "LOW"
        recommended_steps = d.quick_replies
    elif d.action == "MASS_OUTAGE":
        action_type = "MASS_OUTAGE"
        severity = "HIGH"
    elif d.action == "OUT_OF_SCOPE":
        if _BILLING_RX.search(norm):
            action_type = "BILLING_INFO"
            severity = "MEDIUM"
            title = "Status Tagihan & Administrasi Layanan"
            recommended_steps = [
                f"Periksa rincian tagihan Anda di kartu Profil Akun (Rp {user.billing_amount:,}).".replace(",", "."),
                "Lakukan pembayaran melalui myIndiHome, m-Banking, atau e-Wallet.",
                "Layanan akan aktif kembali dalam 5-15 menit setelah pelunasan.",
            ]
        else:
            action_type = "FAQ_GUIDE"
            severity = "LOW"
            recommended_steps = [
                "Untuk informasi tagihan, pasang baru, atau ubah paket, hubungi Call Center 188.",
                "Gunakan aplikasi myIndiHome untuk pengelolaan akun dan layanan.",
            ]

    return DiagnoseOut(
        category=intent_code,
        confidence=round(float(d.confidence if d.confidence is not None else 1.0), 4),
        severity=severity,
        title=title,
        action_type=action_type,
        message=message,
        recommended_steps=recommended_steps,
        ticket_data=ticket_data,
        session_id=result.session.id,
        service_no=service_no,
        action=d.action,
        state=result.session.state,
        intent=d.intent,
        model=d.model,
        quick_replies=d.quick_replies,
        diagnosis=d.diagnosis,
    )


@router.post("/modem/reboot", response_model=StatusMessageOut, summary="Simulasi remote soft-reboot ONT")
def reboot_modem(
    customer_id: str = Query("1224 8891 0341", description="customer_id atau service_no"),
    db: Session = Depends(get_db),
):
    cust = find_customer(db, customer_id)
    if cust:
        cust.ont_status_override = "REBOOTED"
        cust.last_reboot_at = datetime.now(timezone.utc)
        db.commit()
    return StatusMessageOut(status="SUCCESS", message="Perintah soft-reboot TR-069 berhasil dikirim ke modem ONT")


@router.post("/billing/pay", response_model=StatusMessageOut, summary="Simulasi pelunasan tagihan pelanggan")
def pay_billing(
    customer_id: str = Query("1224 8891 0341", description="customer_id atau service_no"),
    db: Session = Depends(get_db),
):
    cust = find_customer(db, customer_id)
    if cust:
        cust.billing_status = "LUNAS"
        cust.ont_status_override = "NORMAL"
        db.commit()
    return StatusMessageOut(status="SUCCESS", message="Pembayaran berhasil, isolir layanan telah dibuka")


@router.post("/devices/{device_id}/toggle-block", response_model=DeviceToggleOut, summary="Blokir/buka blokir perangkat Wi-Fi")
def toggle_device_block(device_id: int, db: Session = Depends(get_db)):
    dev = db.get(CustomerDevice, device_id)
    if not dev:
        raise HTTPException(404, "Perangkat tidak ditemukan")
    dev.is_blocked = not dev.is_blocked
    db.commit()
    return DeviceToggleOut(status="SUCCESS", device_name=dev.device_name, is_blocked=dev.is_blocked)
