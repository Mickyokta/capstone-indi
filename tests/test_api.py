"""API tests with FastAPI's TestClient on a throw-away SQLite database.

Run: pytest -q   (requires fastapi, httpx, sqlalchemy)
"""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("sqlalchemy")


@pytest.fixture(scope="module")
def client():
    # conftest.py already pointed DATABASE_URL at a temporary SQLite file.
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


def _find_service(client, link_status):
    """Pick a demo line with the given ONU status from the seeded mock data."""
    import pandas as pd
    from app.config import settings

    df = pd.read_csv(settings.network_data_csv)
    rows = df[df["onu_link_status"] == link_status]
    if rows.empty:
        pytest.skip(f"no {link_status} line in data")
    return rows.iloc[0]["service_no"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_intents_seeded(client):
    codes = {i["code"] for i in client.get("/api/v1/intents").json()}
    assert {"NO_INTERNET", "INTERNET_LAMBAT", "OUT_OF_SCOPE"} <= codes


def test_predict(client):
    r = client.post("/api/v1/nlu/predict", json={"text": "inet lemot bgt"}).json()
    assert r["intent"] == "INTERNET_LAMBAT"


def test_los_line_creates_ticket(client):
    svc = _find_service(client, "LOS")
    r = client.post("/api/v1/chat/message", json={"service_no": svc, "text": "internet mati total"}).json()
    assert r["action"] == "ESCALATE"
    assert r["ticket"]["priority"] == "HIGH"
    t = client.get(f"/api/v1/tickets/{r['ticket']['ticket_no']}").json()
    assert t["status"] == "ASSIGNED" and t["technician"] is not None


def test_full_troubleshooting_flow(client):
    svc = "SVC-0001"  # ONLINE line with normal optics in the demo data
    r = client.post("/api/v1/chat/message", json={"service_no": svc, "text": "internet lemot banget"}).json()
    assert r["action"] == "TROUBLESHOOT"
    sid = r["session_id"]
    while r["action"] == "TROUBLESHOOT":
        r = client.post("/api/v1/chat/message", json={"service_no": svc, "text": "belum", "session_id": sid}).json()
    assert r["action"] == "ESCALATE" and r["ticket"] is not None
    r2 = client.post("/api/v1/chat/message", json={"service_no": svc, "text": "kapan datang?", "session_id": sid}).json()
    assert r2["action"] == "ALREADY_ESCALATED"
    hist = client.get(f"/api/v1/chat/sessions/{sid}").json()
    assert len(hist["messages"]) >= 4


def test_ticket_status_lifecycle(client):
    svc = _find_service(client, "LOS")
    r = client.post("/api/v1/chat/message", json={"service_no": svc, "text": "internet mati total"}).json()
    no = r["ticket"]["ticket_no"]
    assert client.patch(f"/api/v1/tickets/{no}/status", json={"status": "ON_THE_WAY"}).status_code == 200
    assert client.patch(f"/api/v1/tickets/{no}/status", json={"status": "RESOLVED", "note": "kabel diganti"}).status_code == 200
    bad = client.patch(f"/api/v1/tickets/{no}/status", json={"status": "OPEN"})
    assert bad.status_code == 400


def test_network_endpoint(client):
    r = client.get("/api/v1/network/SVC-0001").json()
    assert r["found"] is True and "status" in r["diagnosis"]
    assert client.get("/api/v1/network/NOPE").json()["diagnosis"]["status"] == "UNKNOWN"


def test_mobile_login_and_customer_profile(client):
    r = client.post("/api/v1/auth/login", json={"customer_id": "122488910341", "password": "password123"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "SUCCESS"
    assert body["user"]["service_no"] == "SVC-0001"

    prof = client.get("/api/v1/customer/1224 8891 0341").json()
    assert prof["user"]["name"] == "Namira Winona"
    assert len(prof["devices"]) >= 1

    los_prof = client.get("/api/v1/customer/SVC-0247").json()
    assert los_prof["user"]["service_no"] == "SVC-0247"
    assert los_prof["user"]["ont_status"] == "LOS"


def test_mobile_diagnose_contract(client):
    slow = client.post(
        "/api/v1/diagnose",
        json={"text": "Koneksi Wi-Fi sangat lambat dan buffering saat nonton.", "customer_id": "1224 8891 0341"},
    ).json()
    assert slow["category"] == "INTERNET_LAMBAT"
    assert slow["action_type"] == "OPTIMIZE_BAND"
    assert len(slow["recommended_steps"]) >= 1
    assert slow["diagnosis"]["status"] == "NORMAL"

    reboot = client.post(
        "/api/v1/diagnose",
        json={"text": "Tolong restart modem saya dari jauh.", "customer_id": "1224 8891 0341"},
    ).json()
    assert reboot["action_type"] == "REMOTE_REBOOT"

    billing = client.post(
        "/api/v1/diagnose",
        json={"text": "kenapa internet diisolir padahal mau bayar tagihan", "customer_id": "1224 8891 0341"},
    ).json()
    assert billing["action_type"] == "BILLING_INFO"

    los = client.post(
        "/api/v1/diagnose",
        json={"text": "Lampu LOS di modem berkedip merah dan internet mati total.", "customer_id": "1224 8891 0247"},
    ).json()
    assert los["action_type"] == "CREATE_TICKET"
    assert los["severity"] == "CRITICAL"
    assert los["ticket_data"] is not None
    tno = los["ticket_data"]["ticket_number"]

    tickets = client.get("/api/v1/tickets?customer_id=1224 8891 0247").json()
    match = next(t for t in tickets if t["ticket_no"] == tno)
    assert match["ticket_number"] == tno
    assert match["current_step"] == 2
    assert match["technician_name"] is not None
    assert match["diagnostic_summary"]

    step_res = client.patch(f"/api/v1/tickets/{match['id']}/step", json={"step": 4, "note": "Selesai"}).json()
    assert step_res["current_step"] == 4
    assert step_res["ticket_status"] == "RESOLVED"


def test_mobile_ticket_create_and_actions(client):
    created = client.post(
        "/api/v1/tickets",
        json={
            "customer_id": "1224 8891 0341",
            "title": "Uji Tiket Manual",
            "category": "NO_INTERNET",
            "priority": "MEDIUM",
            "diagnostic_summary": "Pengujian kompatibilitas",
        },
    )
    assert created.status_code == 200
    assert created.json()["service_no"] == "SVC-0001"

    assert client.post("/api/v1/modem/reboot?customer_id=1224 8891 0341").status_code == 200
    assert client.post("/api/v1/billing/pay?customer_id=1224 8891 0341").status_code == 200
    prof = client.get("/api/v1/customer/1224 8891 0341").json()
    assert prof["user"]["billing_status"] == "LUNAS"

    dev_id = prof["devices"][0]["id"]
    toggled = client.post(f"/api/v1/devices/{dev_id}/toggle-block").json()
    assert toggled["status"] == "SUCCESS"
    assert toggled["is_blocked"] is True

    tno = created.json()["ticket_no"]
    msg = client.post(f"/api/v1/tickets/{tno}/messages", json={"sender": "pelanggan", "text": "Sudah di jalan?"})
    assert msg.status_code == 200
    assert len(client.get(f"/api/v1/tickets/{tno}/messages").json()) == 1

    client.patch(f"/api/v1/tickets/{tno}/status", json={"status": "RESOLVED", "note": "Selesai"})
    confirmed = client.patch(f"/api/v1/tickets/{tno}/confirm", json={"teratasi": True})
    assert confirmed.status_code == 200 and confirmed.json()["status"] == "CLOSED"


def test_docs_openapi_and_swagger_in_sync(client):
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    docs_spec = json.loads((root / "docs" / "openapi.json").read_text(encoding="utf-8"))
    live_spec = client.get("/openapi.json").json()
    assert set(docs_spec["paths"].keys()) == set(live_spec["paths"].keys())
    for path, methods in live_spec["paths"].items():
        assert set(docs_spec["paths"][path].keys()) == set(methods.keys())

    html = (root / "docs" / "swagger.html").read_text(encoding="utf-8")
    spec_line = next(line for line in html.splitlines() if line.startswith("const SPEC = "))
    embedded = json.loads(spec_line[len("const SPEC = ") : -1])
    assert set(embedded["paths"].keys()) == set(docs_spec["paths"].keys())


def _diagnose(client, text, customer_id, **extra):
    r = client.post("/api/v1/diagnose", json={"text": text, "customer_id": customer_id, **extra})
    assert r.status_code == 200
    return r.json()


def test_mobile_follow_up_without_session_id_creates_ticket(client):
    first = _diagnose(client, "internet lemot banget", "SVC-0002")
    assert first["action"] == "TROUBLESHOOT"
    second = _diagnose(client, "belum", "SVC-0002")
    assert second["session_id"] == first["session_id"]
    assert second["action_type"] == "CREATE_TICKET"
    tickets = client.get("/api/v1/tickets?customer_id=SVC-0002").json()
    assert second["ticket_data"]["ticket_number"] in [t["ticket_number"] for t in tickets]
    # Repeating it must report the same ticket, not open another one.
    assert _diagnose(client, "masih belum bisa", "SVC-0002")["action"] == "ALREADY_ESCALATED"
    assert len(client.get("/api/v1/tickets?customer_id=SVC-0002").json()) == len(tickets)


def test_mobile_new_complaint_and_other_customer_do_not_resume(client):
    first = _diagnose(client, "internet lemot banget", "SVC-0003")
    assert _diagnose(client, "belum", "SVC-0004")["session_id"] != first["session_id"]
    assert _diagnose(client, "internet mati total", "SVC-0003")["session_id"] != first["session_id"]


def test_mobile_resolved_without_session_id(client):
    first = _diagnose(client, "internet lemot banget", "SVC-0005")
    done = _diagnose(client, "sudah normal", "SVC-0005")
    assert done["session_id"] == first["session_id"]
    assert done["action"] == "RESOLVED"


def test_mobile_with_session_id_walks_steps(client):
    first = _diagnose(client, "internet lemot banget", "1224 8891 0341")
    nxt = _diagnose(client, "belum", "1224 8891 0341", session_id=first["session_id"])
    assert nxt["recommended_steps"] == first["recommended_steps"][1:2]
