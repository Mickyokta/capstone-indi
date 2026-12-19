"""13-feature binary keyword extractor ported from indicare-capstone (Random Forest v2)."""

from __future__ import annotations

import re

MODEL_FEATURES_V2 = [
    "f_no_internet",
    "f_slow",
    "f_unstable",
    "f_device",
    "f_los",
    "f_cable_physical",
    "f_voice_issue",
    "f_device_old",
    "f_device_replace",
    "f_device_broken",
    "f_no_signal",
    "f_buffering",
    "f_power",
]

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("f_no_internet", re.compile(r"mati total|tidak bisa|tidak ada internet|no internet|mati\b")),
    ("f_slow", re.compile(r"lambat|lemot|loading")),
    ("f_unstable", re.compile(r"putus|intermitten|kadang")),
    ("f_device", re.compile(r"modem|ont|router|stb|perangkat")),
    ("f_los", re.compile(r"\blos\b")),
    ("f_cable_physical", re.compile(r"kabel|odp|odc|fisik")),
    ("f_voice_issue", re.compile(r"telepon|nada|voice")),
    ("f_device_old", re.compile(r"usang|jadul|lawas|\blama\b|\btua\b|obsolete")),
    ("f_device_replace", re.compile(r"ganti|perbarui|pembaruan|penggantian|pergantian|upgrade|tukar")),
    ("f_device_broken", re.compile(r"rusak|error|bermasalah|tidak berfungsi|tidak bisa dipakai")),
    ("f_no_signal", re.compile(r"tidak ada sinyal|sinyal hilang|no signal|sinyal lemah")),
    ("f_buffering", re.compile(r"buffering|\bbuffer\b")),
    ("f_power", re.compile(r"listrik|\bpln\b|mati lampu")),
]


def extract_rf_features(text: str) -> dict[str, int]:
    """Extract the 13 binary features expected by random_forest_v2.pkl."""
    cleaned = re.sub(r"\s+", " ", re.sub(r"null\s*\|\s*", " ", (text or "").lower())).strip()
    return {name: int(bool(rx.search(cleaned))) for name, rx in _PATTERNS}
