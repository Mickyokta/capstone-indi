"""Database tables (SQLAlchemy 2.0 ORM)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Intent(Base):
    __tablename__ = "intents"

    code: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    description: Mapped[str] = mapped_column(Text, default="")
    needs_network_check: Mapped[bool] = mapped_column(Boolean, default=True)
    default_priority: Mapped[str] = mapped_column(String(10), default="MEDIUM")

    steps: Mapped[list[TroubleshootStep]] = relationship(
        back_populates="intent", order_by="TroubleshootStep.step_order", cascade="all, delete-orphan"
    )


class TroubleshootStep(Base):
    __tablename__ = "troubleshoot_steps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    intent_code: Mapped[str] = mapped_column(ForeignKey("intents.code"))
    step_order: Mapped[int] = mapped_column(Integer)
    instruction: Mapped[str] = mapped_column(Text)

    intent: Mapped[Intent] = relationship(back_populates="steps")


class NetworkStatus(Base):
    """Mock iBooster snapshot per service number (anonymised telemetry)."""

    __tablename__ = "network_status"

    service_no: Mapped[str] = mapped_column(String(30), primary_key=True)
    area: Mapped[str] = mapped_column(String(60), default="")
    onu_link_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    connection_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    onu_rx_dbm: Mapped[float | None] = mapped_column(Float, nullable=True)
    onu_tx_dbm: Mapped[float | None] = mapped_column(Float, nullable=True)
    olt_rx_dbm: Mapped[float | None] = mapped_column(Float, nullable=True)
    olt_tx_dbm: Mapped[float | None] = mapped_column(Float, nullable=True)
    fiber_length_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    olt_type: Mapped[str | None] = mapped_column(String(40), nullable=True)
    onu_type: Mapped[str | None] = mapped_column(String(40), nullable=True)
    profile_down_mbps: Mapped[float | None] = mapped_column(Float, nullable=True)
    profile_up_mbps: Mapped[float | None] = mapped_column(Float, nullable=True)
    session_hours: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_seen: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Technician(Base):
    __tablename__ = "technicians"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100))
    area: Mapped[str] = mapped_column(String(60))
    phone: Mapped[str] = mapped_column(String(30), default="")
    available: Mapped[bool] = mapped_column(Boolean, default=True)
    active_tickets: Mapped[int] = mapped_column(Integer, default=0)


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    service_no: Mapped[str] = mapped_column(String(30), index=True)
    customer_name: Mapped[str] = mapped_column(String(100), default="Pelanggan")
    # NEW | CLARIFYING | TROUBLESHOOTING | ESCALATED | RESOLVED | CLOSED
    state: Mapped[str] = mapped_column(String(20), default="NEW")
    current_intent: Mapped[str | None] = mapped_column(String(40), nullable=True)
    current_step: Mapped[int] = mapped_column(Integer, default=0)
    max_steps: Mapped[int] = mapped_column(Integer, default=0)
    line_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    clarification_count: Mapped[int] = mapped_column(Integer, default=0)
    ticket_id: Mapped[int | None] = mapped_column(ForeignKey("tickets.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    messages: Mapped[list[ChatMessage]] = relationship(
        back_populates="session", order_by="ChatMessage.id", cascade="all, delete-orphan"
    )


class ChatMessage(Base):
    """Every turn is stored; bot rows also keep the prediction for later evaluation."""

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("chat_sessions.id"), index=True)
    sender: Mapped[str] = mapped_column(String(10))  # "user" | "bot"
    text: Mapped[str] = mapped_column(Text)
    intent: Mapped[str | None] = mapped_column(String(40), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    model: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    session: Mapped[ChatSession] = relationship(back_populates="messages")


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_no: Mapped[str] = mapped_column(String(30), unique=True, index=True)
    session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    service_no: Mapped[str] = mapped_column(String(30), index=True)
    intent_code: Mapped[str] = mapped_column(String(40))
    # OPEN | ASSIGNED | ON_THE_WAY | IN_PROGRESS | RESOLVED | CLOSED
    status: Mapped[str] = mapped_column(String(20), default="OPEN")
    priority: Mapped[str] = mapped_column(String(10), default="MEDIUM")  # LOW | MEDIUM | HIGH
    summary: Mapped[str] = mapped_column(Text, default="")
    diagnosis_json: Mapped[str] = mapped_column(Text, default="{}")
    technician_id: Mapped[int | None] = mapped_column(ForeignKey("technicians.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    technician: Mapped[Technician | None] = relationship()
    logs: Mapped[list[TicketLog]] = relationship(
        back_populates="ticket", order_by="TicketLog.id", cascade="all, delete-orphan"
    )


class TicketLog(Base):
    __tablename__ = "ticket_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    status: Mapped[str] = mapped_column(String(20))
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    ticket: Mapped[Ticket] = relationship(back_populates="logs")


class CustomerAccount(Base):
    """Demo subscriber profile linked to an anonymised iBooster service_no."""

    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    service_no: Mapped[str] = mapped_column(String(30), index=True)
    name: Mapped[str] = mapped_column(String(100))
    password: Mapped[str] = mapped_column(String(100), default="password123")
    package_name: Mapped[str] = mapped_column(String(150), default="IndiHome Fiber 100 Mbps + Disney+")
    package_speed: Mapped[str] = mapped_column(String(50), default="100 Mbps")
    billing_amount: Mapped[int] = mapped_column(Integer, default=385000)
    billing_status: Mapped[str] = mapped_column(String(30), default="BELUM_LUNAS")
    billing_due_date: Mapped[str] = mapped_column(String(50), default="20 November 2026")
    modem_ip: Mapped[str] = mapped_column(String(50), default="192.168.1.1")
    ssid_name: Mapped[str] = mapped_column(String(100), default="IndiHome-Fiber-5G-Namira")
    ont_status_override: Mapped[str | None] = mapped_column(String(30), nullable=True)
    last_reboot_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    devices: Mapped[list[CustomerDevice]] = relationship(
        back_populates="customer", order_by="CustomerDevice.id", cascade="all, delete-orphan"
    )


class CustomerDevice(Base):
    __tablename__ = "customer_devices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.customer_id"), index=True)
    device_name: Mapped[str] = mapped_column(String(100))
    device_type: Mapped[str] = mapped_column(String(40), default="smartphone")
    ip_address: Mapped[str] = mapped_column(String(50))
    mac_address: Mapped[str] = mapped_column(String(50))
    band: Mapped[str] = mapped_column(String(30), default="5GHz")
    is_blocked: Mapped[bool] = mapped_column(Boolean, default=False)
    last_active: Mapped[str] = mapped_column(String(50), default="Aktif sekarang")

    customer: Mapped[CustomerAccount] = relationship(back_populates="devices")


class TicketChatMessage(Base):
    """In-ticket chat messages between customer and technician (ported from indicare-capstone)."""

    __tablename__ = "ticket_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), index=True)
    sender: Mapped[str] = mapped_column(String(20))  # "pelanggan" | "teknisi"
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
