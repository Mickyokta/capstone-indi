from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session, selectinload
from sqlalchemy import select

from app.database import get_db
from app.deps import get_chat_service, get_classifier
from app.models import ChatSession
from app.schemas import ChatMessageIn, ChatMessageOut, PredictIn, PredictOut, SessionOut, TicketBrief
from app.services.chat_service import ChatService
from app.services.nlu import IntentClassifier
from app.services.preprocess import normalize

router = APIRouter(tags=["chat"])


@router.post("/chat/message", response_model=ChatMessageOut, summary="Send one customer message to the bot")
def post_message(body: ChatMessageIn, db: Session = Depends(get_db), svc: ChatService = Depends(get_chat_service)):
    result = svc.handle_message(
        db, session_id=body.session_id, service_no=body.service_no, text=body.text, customer_name=body.customer_name
    )
    d, t = result.decision, result.ticket
    return ChatMessageOut(
        session_id=result.session.id,
        reply=d.reply,
        action=d.action,
        state=result.session.state,
        intent=d.intent,
        confidence=d.confidence,
        model=d.model,
        quick_replies=d.quick_replies,
        diagnosis=d.diagnosis,
        ticket=TicketBrief(
            ticket_no=t.ticket_no, status=t.status, priority=t.priority,
            technician_name=t.technician.name if t.technician else None,
        ) if t else None,
    )


@router.get("/chat/sessions/{session_id}", response_model=SessionOut, summary="Conversation history")
def get_session(session_id: str, db: Session = Depends(get_db)):
    sess = db.scalars(
        select(ChatSession).options(selectinload(ChatSession.messages)).where(ChatSession.id == session_id)
    ).first()
    if not sess:
        raise HTTPException(404, "Session not found")
    return sess


@router.post("/nlu/predict", response_model=PredictOut, summary="Classify a text (debugging & evaluation)")
def predict(body: PredictIn, clf: IntentClassifier = Depends(get_classifier)):
    p = clf.predict(body.text)
    return PredictOut(text=body.text, normalized=normalize(body.text), intent=p.intent,
                      confidence=p.confidence, scores=p.scores, model=p.model)
