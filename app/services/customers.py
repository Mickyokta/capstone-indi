"""Customer lookup & mobile-compatibility helpers (maps customer_id <-> service_no)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models import CustomerAccount, NetworkStatus
from app.schemas import CustomerUserOut, DeviceOut


def _compact(value: str) -> str:
    return "".join(value.split()).upper()


def find_customer(db: Session, identifier: str | None) -> CustomerAccount | None:
    """Look up a CustomerAccount by customer_id (with/without spaces) or service_no."""
    if not identifier:
        return None
    raw = identifier.strip()
    compact = _compact(raw)

    cust = db.scalars(
        select(CustomerAccount)
        .options(selectinload(CustomerAccount.devices))
        .where((CustomerAccount.customer_id == raw) | (CustomerAccount.service_no == raw.upper()))
    ).first()
    if cust:
        return cust

    for row in db.scalars(select(CustomerAccount).options(selectinload(CustomerAccount.devices))):
        if _compact(row.customer_id) == compact or _compact(row.service_no) == compact:
            return row
    return None


def resolve_service_no(db: Session, *, service_no: str | None = None, customer_id: str | None = None) -> str:
    """Resolve a target iBooster service_no from explicit service_no or customer_id."""
    if service_no and service_no.strip():
        return service_no.strip().upper()
    if customer_id and customer_id.strip():
        raw = customer_id.strip()
        if raw.upper().startswith("SVC-"):
            return raw.upper()
        cust = find_customer(db, raw)
        if cust:
            return cust.service_no
        if db.get(NetworkStatus, raw.upper()):
            return raw.upper()
    return "SVC-0001"


def build_customer_user(db: Session, identifier: str | None) -> tuple[CustomerUserOut, list[DeviceOut]]:
    """Build CustomerUserOut + devices, combining CustomerAccount with live NetworkStatus."""
    cust = find_customer(db, identifier)
    service_no = resolve_service_no(db, customer_id=identifier)
    line = db.get(NetworkStatus, service_no)

    if cust is None and line is None:
        cust = db.scalars(select(CustomerAccount).options(selectinload(CustomerAccount.devices))).first()
        if cust:
            service_no = cust.service_no
            line = db.get(NetworkStatus, service_no)

    ont_status = (
        (cust.ont_status_override if cust and cust.ont_status_override else None)
        or (line.onu_link_status if line and line.onu_link_status else None)
        or "ONLINE"
    )
    rx_power = line.onu_rx_dbm if line else None
    speed_str = cust.package_speed if cust else (
        f"{int(line.profile_down_mbps)} Mbps" if line and line.profile_down_mbps else "100 Mbps"
    )

    if cust is not None:
        user = CustomerUserOut(
            customer_id=cust.customer_id,
            service_no=cust.service_no,
            name=cust.name,
            package_name=cust.package_name,
            package_speed=speed_str,
            billing_amount=cust.billing_amount,
            billing_status=cust.billing_status,
            billing_due_date=cust.billing_due_date,
            modem_ip=cust.modem_ip,
            ssid_name=cust.ssid_name,
            ont_status=ont_status,
            optical_rx_power=rx_power,
        )
        devices = [
            DeviceOut(
                id=d.id,
                name=d.device_name,
                type=d.device_type,
                ip=d.ip_address,
                mac=d.mac_address,
                band=d.band,
                is_blocked=d.is_blocked,
                last_active=d.last_active,
            )
            for d in cust.devices
        ]
        return user, devices

    # Synthesize a profile when queried directly by an anonymised SVC-xxxx ID.
    user = CustomerUserOut(
        customer_id=service_no,
        service_no=service_no,
        name=f"Pelanggan {service_no}",
        package_name=f"IndiHome Fiber {speed_str}",
        package_speed=speed_str,
        billing_amount=385000,
        billing_status="LUNAS",
        billing_due_date="20 November 2026",
        modem_ip="192.168.1.1",
        ssid_name=f"IndiHome-{service_no}",
        ont_status=ont_status,
        optical_rx_power=rx_power,
    )
    return user, []
