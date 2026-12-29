"""Light text normalisation for informal Indonesian complaint messages.

Kept deliberately light: IndoBERT needs natural sentences, so we only lowercase,
tidy whitespace/punctuation repeats and expand common chat abbreviations. No
stemming or stop-word removal.
"""

from __future__ import annotations

import re
from collections.abc import Container
from difflib import get_close_matches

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


# Words customers often misspell; one near match is enough to treat a message as readable.
DOMAIN_WORDS: tuple[str, ...] = (
    "internet", "internetan", "wifi", "modem", "router", "indihome", "jaringan", "koneksi", "sinyal",
    "lambat", "lemot", "lelet", "putus", "mati", "rusak", "gangguan", "lampu", "merah", "kabel",
    "tagihan", "bayar", "isolir", "paket", "teknisi", "tidak", "bisa",
    "buffering", "loading", "streaming", "download", "upload", "speedtest", "netflix", "youtube",
    "browsing", "reconnect", "ngelag", "reboot", "restart", "adaptor",
)
_WORD = re.compile(r"[a-z]{3,}")
_LAUGHTER = re.compile(r"(?:[wk]{3,}|(?:h?[aeiu]h?){2,}|(?:h[aeiu]){2,}h?)")


def is_unreadable(text: str, vocab: Container[str]) -> bool:
    """True for keyboard mashing, laughter or symbols only ("asdf qwerty", "???").

    A message is readable if it has a (possibly misspelled) service word, or if
    at least half of its words are known.

    `vocab` holds known whole words. A softmax classifier can be confident on
    random letters, so this is checked separately from the confidence threshold.
    """
    words = _WORD.findall(normalize(text))
    if any(get_close_matches(w, DOMAIN_WORDS, n=1, cutoff=0.8) for w in words):
        return False
    known = sum(w in vocab and not _LAUGHTER.fullmatch(w) for w in words)
    return known == 0 or known / len(words) < 0.5
