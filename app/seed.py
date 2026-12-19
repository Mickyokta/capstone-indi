"""Create tables and load seed data (intents, steps, technicians, mock iBooster)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import Base
from app.models import CustomerAccount, CustomerDevice, Intent, NetworkStatus, Technician, TroubleshootStep
from app.services.knowledge import DEMO_CUSTOMERS, DEMO_TECHNICIANS, INTENT_CATALOGUE

log = logging.getLogger(__name__)


def _none(v):
    return None if pd.isna(v) else v


def seed_intents(db: Session) -> None:
    if db.scalar(select(func.count()).select_from(Intent)):
        return
    for item in INTENT_CATALOGUE:
        intent = Intent(
            code=item["code"], name=item["name"], description=item["description"],
            needs_network_check=item["needs_network_check"], default_priority=item["default_priority"],
        )
        intent.steps = [TroubleshootStep(step_order=i, instruction=s) for i, s in enumerate(item["steps"])]
        db.add(intent)


def seed_technicians(db: Session) -> None:
    if db.scalar(select(func.count()).select_from(Technician)):
        return
    db.add_all(Technician(**t, available=True, active_tickets=0) for t in DEMO_TECHNICIANS)


def seed_network(db: Session, csv_path: Path) -> None:
    if db.scalar(select(func.count()).select_from(NetworkStatus)):
        return
    if not csv_path.exists():
        log.warning("Network CSV %s not found; network_status table left empty", csv_path)
        return
    df = pd.read_csv(csv_path, parse_dates=["last_seen"])
    cols = [c.key for c in NetworkStatus.__table__.columns]
    for rec in df.to_dict(orient="records"):
        row = {k: _none(rec.get(k)) for k in cols}
        if row.get("last_seen") is not None:
            row["last_seen"] = pd.Timestamp(row["last_seen"]).to_pydatetime()
        db.add(NetworkStatus(**row))


def seed_customers(db: Session) -> None:
    if db.scalar(select(func.count()).select_from(CustomerAccount)):
        return
    for item in DEMO_CUSTOMERS:
        data = {k: v for k, v in item.items() if k != "devices"}
        customer = CustomerAccount(**data)
        customer.devices = [CustomerDevice(**d) for d in item.get("devices", [])]
        db.add(customer)


def init_db(engine, db: Session, network_csv: Path) -> None:
    Base.metadata.create_all(engine)
    seed_intents(db)
    seed_technicians(db)
    seed_network(db, network_csv)
    seed_customers(db)
    db.commit()
