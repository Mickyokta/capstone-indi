from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import get_detector
from app.schemas import NetworkOut
from app.services.anomaly import AnomalyDetector
from app.services.chat_service import network_row

router = APIRouter(tags=["network"])


@router.get("/network/{service_no}", response_model=NetworkOut, summary="Mock iBooster line status + diagnosis")
def get_network(service_no: str, db: Session = Depends(get_db), detector: AnomalyDetector = Depends(get_detector)):
    row = network_row(db, service_no)
    return NetworkOut(service_no=service_no, found=row is not None, data=row, diagnosis=detector.diagnose(row).to_dict())
