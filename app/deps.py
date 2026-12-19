"""FastAPI dependencies for the ML services loaded at startup."""

from __future__ import annotations

from fastapi import Request

from app.services.anomaly import AnomalyDetector
from app.services.chat_service import ChatService
from app.services.nlu import IntentClassifier


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


def get_classifier(request: Request) -> IntentClassifier:
    return request.app.state.chat_service.classifier


def get_detector(request: Request) -> AnomalyDetector:
    return request.app.state.chat_service.detector
