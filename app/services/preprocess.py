"""Light text normalisation for informal Indonesian complaint messages.

Kept deliberately light: IndoBERT needs natural sentences, so we only lowercase,
tidy whitespace/punctuation repeats and expand common chat abbreviations. No
stemming or stop-word removal.
"""

from __future__ import annotations

import re

# Common informal spellings -> standard form. Extend as the dataset grows.
SLANG_MAP: dict[str, str] = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak", "tdk": "tidak", "g": "tidak",
    "blm": "belum", "udh": "sudah", "udah": "sudah", "sdh": "sudah", "dah": "sudah",
    "bgt": "banget", "bngt": "banget", "sy": "saya", "aku": "saya", "gw": "saya", "gue": "saya",
    "inet": "internet", "internetnya": "internet", "wifinya": "wifi", "wi-fi": "wifi",
    "modemnya": "modem", "lemot": "lambat", "lelet": "lambat", "lola": "lambat",
    "dc": "putus", "diskonek": "putus", "disconnect": "putus",
    "konek": "terhubung", "nyambung": "terhubung", "connect": "terhubung",
    "jg": "juga", "yg": "yang", "dgn": "dengan", "krn": "karena", "karna": "karena",
    "sm": "sama", "tp": "tapi", "trs": "terus", "trus": "terus", "lg": "lagi",
    "dr": "dari", "utk": "untuk", "knp": "kenapa", "gmn": "bagaimana", "gimana": "bagaimana",
    "min": "admin", "mimin": "admin", "kak": "kak", "pdhl": "padahal",
}

_REPEAT_CHARS = re.compile(r"(.)\1{2,}")          # "lambaaaat" -> "lambaat"
_REPEAT_PUNCT = re.compile(r"([!?.,])\1+")
_TOKEN = re.compile(r"[a-z0-9\-]+|[^\sa-z0-9]")
_DOUBLE_WORD = re.compile(r"\b(\w+)2\b")            # "putus2" -> "putus-putus"


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = _DOUBLE_WORD.sub(r"\1-\1", text)
    text = _REPEAT_CHARS.sub(r"\1\1", text)
    text = _REPEAT_PUNCT.sub(r"\1", text)
    tokens = _TOKEN.findall(text)
    tokens = [SLANG_MAP.get(t, t) for t in tokens]
    out = " ".join(tokens)
    out = re.sub(r"\s+([!?.,])", r"\1", out)
    return re.sub(r"\s+", " ", out).strip()
