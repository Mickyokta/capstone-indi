"""FastAPI entry point.

Run (from the project root):
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs for the Swagger UI.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import SessionLocal, engine
from app.routers import chat, mobile, network, tickets
from app.seed import init_db
from app.services.anomaly import AnomalyDetector
from app.services.chat_service import ChatService
from app.services.dialogue import DialogueConfig
from app.services.nlu import load_classifier
from app.services.outage import make_outage_provider

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    with SessionLocal() as db:
        init_db(engine, db, settings.network_data_csv)
    app.state.chat_service = ChatService(
        classifier=load_classifier(settings.nlu_backend, settings.indobert_model_dir, settings.rf_model_path),
        detector=AnomalyDetector.load_or_train(
            settings.isolation_forest_path, settings.network_data_csv, settings.rx_warning_dbm, settings.rx_critical_dbm
        ),
        outage_provider=make_outage_provider(settings.cloudflare_radar_token, settings.telkom_asn),
        cfg=DialogueConfig(settings.confidence_threshold, settings.max_clarifications),
    )
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

# The mobile app (and a local test page) call the API from another origin.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

app.include_router(chat.router, prefix=settings.api_prefix)
app.include_router(network.router, prefix=settings.api_prefix)
app.include_router(tickets.router, prefix=settings.api_prefix)
app.include_router(mobile.router, prefix=settings.api_prefix)


@app.get("/health", tags=["health"])
def health():
    svc = getattr(app.state, "chat_service", None)
    return {
        "status": "ok",
        "nlu_model": svc.classifier.name if svc else None,
        "rf_model_loaded": settings.rf_model_path.exists(),
        "isolation_forest_loaded": bool(svc and svc.detector.bundle),
        "mass_outage_check": bool(settings.cloudflare_radar_token),
    }
