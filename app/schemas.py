"""Request/response models (the API contract shared with the mobile app)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatMessageIn(BaseModel):
    service_no: str = Field(..., examples=["SVC-0001"])
    text: str = Field(..., min_length=1, max_length=1000, examples=["internet saya mati total dari pagi"])
    session_id: str | None = Field(None, description="Omit on the first message; reuse the returned value afterwards.")
    customer_name: str | None = Field(None, examples=["Budi"])


class TicketBrief(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    ticket_no: str
    status: str
    priority: str
    technician_name: str | None = None


class ChatMessageOut(BaseModel):
    session_id: str
    reply: str
    action: str
    state: str
    intent: str | None
    confidence: float | None
    model: str | None
    quick_replies: list[str]
    diagnosis: dict | None = None
    ticket: TicketBrief | None = None


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    sender: str
    text: str
    intent: str | None
    confidence: float | None
    created_at: datetime


class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    service_no: str
    customer_name: str
    state: str
    current_intent: str | None
    messages: list[MessageOut]


class PredictIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


class PredictOut(BaseModel):
    text: str
    normalized: str
    intent: str
    confidence: float
    scores: dict[str, float]
    model: str


class NetworkOut(BaseModel):
    service_no: str
    found: bool
    data: dict | None
    diagnosis: dict


class TechnicianOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    area: str
    phone: str
    available: bool
    active_tickets: int


class TicketLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    status: str
    note: str
    created_at: datetime


class TicketOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int | None = None
    ticket_no: str
    ticket_number: str | None = None
    service_no: str
    intent_code: str
    title: str | None = None
    category: str | None = None
    status: str
    current_step: int = 1
    priority: str
    eta: str | None = None
    summary: str
    diagnostic_summary: str | None = None
    diagnosis: dict
    technician: TechnicianOut | None
    technician_name: str | None = None
    technician_phone: str | None = None
    area: str | None = None
    session_id: str | None
    created_at: datetime
    updated_at: datetime
    logs: list[TicketLogOut]


class TicketStatusIn(BaseModel):
    status: str = Field(..., examples=["ON_THE_WAY"])
    note: str = ""


class TicketCreateIn(BaseModel):
    customer_id: str | None = Field(None, examples=["1224 8891 0341"])
    service_no: str | None = Field(None, examples=["SVC-0001"])
    title: str = Field(..., min_length=1, max_length=200, examples=["Gangguan Fisik Kabel Optik (LOS Merah)"])
    category: str = Field("NO_INTERNET", examples=["NO_INTERNET"])
    priority: str = Field("HIGH", examples=["HIGH"])
    diagnostic_summary: str = Field("", examples=["Redaman optik buruk terdeteksi."])


class TicketStepIn(BaseModel):
    step: int = Field(..., ge=1, le=4, examples=[2])
    note: str = ""


class TicketStepOut(BaseModel):
    status: str
    current_step: int
    ticket_status: str
    ticket_no: str


class StepOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    step_order: int
    instruction: str


class IntentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    code: str
    name: str
    description: str
    needs_network_check: bool
    default_priority: str
    steps: list[StepOut]


# --------------------------------------------------------------------------- #
# Mobile app compatibility schemas (capstone-project Flutter contract)
# --------------------------------------------------------------------------- #
class LoginIn(BaseModel):
    customer_id: str = Field(..., examples=["1224 8891 0341"])
    password: str | None = Field("password123", examples=["password123"])


class CustomerUserOut(BaseModel):
    customer_id: str
    service_no: str
    name: str
    package_name: str
    package_speed: str
    billing_amount: int
    billing_status: str
    billing_due_date: str
    modem_ip: str
    ssid_name: str
    ont_status: str
    optical_rx_power: float | None = None


class LoginOut(BaseModel):
    status: str
    message: str
    user: CustomerUserOut


class DeviceOut(BaseModel):
    id: int
    name: str
    type: str
    ip: str
    mac: str
    band: str
    is_blocked: bool
    last_active: str


class CustomerProfileOut(BaseModel):
    user: CustomerUserOut
    devices: list[DeviceOut]


class DiagnoseIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, examples=["lampu los kedip merah sejak pagi"])
    customer_id: str | None = Field("1224 8891 0341", examples=["1224 8891 0341"])
    service_no: str | None = Field(None, description="Opsional: timpa pemetaan customer_id dengan service_no langsung (mis. SVC-0247).", examples=["SVC-0247"])
    session_id: str | None = Field(None, description="Opsional: lanjutkan sesi percakapan multi-turn.")


class DiagnoseOut(BaseModel):
    category: str
    confidence: float
    severity: str
    title: str
    action_type: str
    message: str
    recommended_steps: list[str]
    ticket_data: dict[str, Any] | None = None
    session_id: str
    service_no: str
    action: str
    state: str
    intent: str | None = None
    model: str | None = None
    quick_replies: list[str] = Field(default_factory=list)
    diagnosis: dict[str, Any] | None = None


class StatusMessageOut(BaseModel):
    status: str
    message: str


class DeviceToggleOut(BaseModel):
    status: str
    device_name: str
    is_blocked: bool


class TicketChatMessageIn(BaseModel):
    sender: str = Field(..., pattern="^(pelanggan|teknisi)$", examples=["pelanggan"])
    text: str = Field(..., min_length=1, max_length=1000, examples=["Pak teknisi, sudah di mana?"])


class TicketChatMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    sender: str
    text: str
    created_at: datetime


class TicketConfirmIn(BaseModel):
    teratasi: bool = Field(..., examples=[True])
