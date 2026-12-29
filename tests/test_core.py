"""Unit tests for the framework-free core (NLU, anomaly rules, dialogue routing).

Run: pytest -q
"""

from pathlib import Path

import pytest

from app.services.anomaly import AnomalyDetector, LineDiagnosis, normalize_dbm
from app.services.dialogue import DialogueConfig, SessionSnapshot, decide, yes_no
from app.services.nlu import HybridClassifier, KeywordClassifier, Prediction, RandomForestClassifierNLU
from app.services.outage import OutageInfo
from app.services.preprocess import is_unreadable, normalize

ROOT = Path(__file__).resolve().parent.parent
STEPS = {"NO_INTERNET": ["s1", "s2", "s3"], "INTERNET_LAMBAT": ["l1", "l2"], "GANGGUAN_PERANGKAT": ["p1"]}


# ---------------------------------------------------------------- preprocess
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Inet gw LEMOT bgt!!!", "internet saya lambat banget!"),
        ("wifi putus2 trs", "wifi putus-putus terus"),
        ("gk bisa konek", "tidak bisa terhubung"),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


# ----------------------------------------------------------------- keyword NLU
@pytest.mark.parametrize(
    "text,intent",
    [
        ("internet saya mati total dari pagi", "NO_INTERNET"),
        ("lampu los merah kedip", "NO_INTERNET"),
        ("wifi lemot banget tiap malam", "INTERNET_LAMBAT"),
        ("koneksi putus-putus terus", "KONEKSI_TIDAK_STABIL"),
        ("modem rusak tidak mau nyala", "GANGGUAN_PERANGKAT"),
        ("mau tanya tagihan bulan ini", "OUT_OF_SCOPE"),
    ],
)
def test_keyword_classifier(text, intent):
    p = KeywordClassifier().predict(text)
    assert p.intent == intent
    assert p.confidence >= 0.6


@pytest.mark.parametrize("text", ["asdf qwerty", "zxcvbnm", "wkwkwk", "hahahaha", "???", "12345", "modar xqzt pfkx"])
def test_unreadable_text(text):
    assert is_unreadable(text, {"halo", "saya", "modar", "wkwkwk", "hahahaha"})


@pytest.mark.parametrize("text", ["halo", "los merah", "intrnet mti", "interner lemott", "wfi xqzt pfkx", "gk bs", "netflix buffering terus"])
def test_readable_text(text):
    assert not is_unreadable(text, {"halo", "saya", "los"})


def test_keyword_low_confidence_when_no_hit():
    p = KeywordClassifier().predict("sinyal jelek")
    assert p.confidence < 0.6


# --------------------------------------------------------------------- anomaly
@pytest.mark.parametrize("raw,val", [("-20.75", -20.75), ("-20750", -20.75), (-22292, -22.29), ("-", None), ("0", None), (None, None)])
def test_normalize_dbm(raw, val):
    assert normalize_dbm(raw) == val


def _det():
    return AnomalyDetector(rx_warning=-25.0, rx_critical=-27.0, bundle=None)


def test_hard_fault_link():
    d = _det().diagnose({"onu_link_status": "LOS", "connection_status": "STOP"})
    assert d.status == "FAULT" and d.needs_technician


def test_rx_thresholds():
    assert _det().diagnose({"onu_link_status": "ONLINE", "connection_status": "ONLINE", "onu_rx_dbm": -28.1}).status == "FAULT"
    assert _det().diagnose({"onu_link_status": "ONLINE", "connection_status": "ONLINE", "onu_rx_dbm": -26.0}).status == "DEGRADED"
    assert _det().diagnose({"onu_link_status": "ONLINE", "connection_status": "ONLINE", "onu_rx_dbm": -20.0}).status == "NORMAL"


def test_missing_data_is_unknown_not_zero():
    assert _det().diagnose(None).status == "UNKNOWN"
    assert _det().diagnose({"onu_link_status": None, "connection_status": "ONLINE"}).status == "UNKNOWN"


def test_isolation_forest_trains_from_csv(tmp_path):
    csv = ROOT / "data" / "processed" / "network_status.csv"
    if not csv.exists():
        pytest.skip("processed telemetry not available")
    det = AnomalyDetector.load_or_train(tmp_path / "if.joblib", csv, -25.0, -27.0)
    assert det.bundle is not None
    healthy = {"onu_link_status": "ONLINE", "connection_status": "ONLINE", "onu_rx_dbm": -20.8, "onu_tx_dbm": 2.34,
               "olt_rx_dbm": -21.8, "olt_tx_dbm": 3.76, "fiber_length_m": 4200}
    assert det.diagnose(healthy).status == "NORMAL"


# -------------------------------------------------------------------- dialogue
def run(snap, text, diag_status="NORMAL", outage=None, pred=None):
    clf = (lambda _t: pred) if pred else KeywordClassifier().predict
    return decide(
        snap, text,
        classify=clf,
        diagnose=lambda: LineDiagnosis(status=diag_status, reasons=["test"]),
        get_steps=lambda c: STEPS.get(c, []),
        intent_priority=lambda c: "HIGH" if c == "NO_INTERNET" else "MEDIUM",
        outage=lambda: outage,
        cfg=DialogueConfig(0.6, 2),
    )


def test_yes_no():
    assert yes_no(normalize("sudah normal kak")) == "YES"
    assert yes_no(normalize("belum, masih mati")) == "NO"
    assert yes_no(normalize("gak bisa juga")) == "NO"
    assert yes_no(normalize("ok tapi masih lemot")) == "NO"


def test_greeting_vs_complaint():
    assert run(SessionSnapshot(), "halo kak").action == "GREET"
    assert run(SessionSnapshot(), "halo admin internet saya mati total").action != "GREET"


def test_normal_line_starts_troubleshooting():
    d = run(SessionSnapshot(), "internet mati total dari pagi")
    assert d.action == "TROUBLESHOOT" and d.intent == "NO_INTERNET" and d.max_steps == 3


def test_fault_line_escalates_immediately():
    d = run(SessionSnapshot(), "internet mati total dari pagi", diag_status="FAULT")
    assert d.action == "ESCALATE" and d.priority == "HIGH"


def test_suspect_line_gets_one_step_then_escalates():
    d = run(SessionSnapshot(), "internet lemot banget", diag_status="SUSPECT")
    assert d.action == "TROUBLESHOOT" and d.max_steps == 1
    snap = SessionSnapshot(state="TROUBLESHOOTING", current_intent="INTERNET_LAMBAT", current_step=0, max_steps=1, line_status="SUSPECT")
    d2 = run(snap, "belum")
    assert d2.action == "ESCALATE" and d2.priority == "HIGH"


def test_steps_exhausted_escalate():
    snap = SessionSnapshot(state="TROUBLESHOOTING", current_intent="NO_INTERNET", current_step=1, max_steps=3, line_status="NORMAL")
    assert run(snap, "belum bisa").action == "TROUBLESHOOT"
    snap.current_step = 2
    assert run(snap, "masih mati").action == "ESCALATE"


def test_resolved():
    snap = SessionSnapshot(state="TROUBLESHOOTING", current_intent="NO_INTERNET", current_step=0, max_steps=3)
    assert run(snap, "sudah normal, makasih").action == "RESOLVED"


def test_low_confidence_clarifies_then_hands_off():
    low = Prediction("INTERNET_LAMBAT", 0.4, {}, "test")
    d = run(SessionSnapshot(), "sinyal jelek", pred=low)
    assert d.action == "CLARIFY" and d.clarification_count == 1
    d = run(SessionSnapshot(state="CLARIFYING", clarification_count=2), "hmm", pred=low)
    assert d.action == "ESCALATE" and d.intent == "UNCLASSIFIED"


def test_out_of_scope():
    assert run(SessionSnapshot(), "mau bayar tagihan").action == "OUT_OF_SCOPE"


def test_mass_outage_short_circuits():
    d = run(SessionSnapshot(), "internet mati total", outage=OutageInfo(active=True, detail="AS7713"))
    assert d.action == "MASS_OUTAGE"


def test_explicit_technician_request():
    snap = SessionSnapshot(state="TROUBLESHOOTING", current_intent="INTERNET_LAMBAT", current_step=0, max_steps=2)
    assert run(snap, "tolong kirim teknisi saja").action == "ESCALATE"


def test_already_escalated():
    snap = SessionSnapshot(state="ESCALATED", ticket_no="IND1", ticket_status="ASSIGNED")
    assert run(snap, "kapan teknisinya datang?").action == "ALREADY_ESCALATED"


def test_random_forest_and_hybrid_nlu():
    rf_path = ROOT / "models" / "random_forest_v2.pkl"
    if not rf_path.exists():
        pytest.skip("random_forest_v2.pkl not available")
    rf = RandomForestClassifierNLU(rf_path)
    p = rf.predict("Lampu LOS di modem berkedip merah dan internet mati total.")
    assert p.intent == "NO_INTERNET" and p.confidence >= 0.6

    hyb = HybridClassifier(rf, KeywordClassifier())
    assert hyb.predict("mau bayar tagihan bulan ini").intent == "OUT_OF_SCOPE"
    assert hyb.predict("Tolong restart modem saya dari jauh.").intent == "GANGGUAN_PERANGKAT"
    assert hyb.predict("Koneksi Wi-Fi sangat lambat dan buffering").intent == "INTERNET_LAMBAT"


@pytest.mark.parametrize("text,seen", [("ont mati", "modem mati"), ("modem ont rusak", "modem rusak"), ("kontrak", "kontrak")])
def test_indobert_reads_ont_as_modem(text, seen):
    from app.services.nlu import _ONT

    assert _ONT.sub("modem", text) == seen
