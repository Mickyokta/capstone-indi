"""Intent classification.

Two interchangeable classifiers share one interface:

* KeywordClassifier - rule-based baseline. Used (1) as a placeholder so the API
  works before IndoBERT is trained and (2) as the "keyword" baseline in the
  RQ1 model comparison.
* IndoBERTClassifier - fine-tuned `indobenchmark/indobert-base-p1`, loaded from a
  local folder produced by the Colab training notebook.

`load_classifier()` picks one based on settings and falls back to the keyword
model if the IndoBERT folder or libraries are missing.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.services.preprocess import is_unreadable, normalize
from app.services.rf_features import MODEL_FEATURES_V2, extract_rf_features

log = logging.getLogger(__name__)

INTENTS = [
    "NO_INTERNET",
    "INTERNET_LAMBAT",
    "KONEKSI_TIDAK_STABIL",
    "GANGGUAN_PERANGKAT",
    "OUT_OF_SCOPE",
]


@dataclass
class Prediction:
    intent: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    model: str = ""


class IntentClassifier(Protocol):
    name: str

    def predict(self, text: str) -> Prediction: ...


# --------------------------------------------------------------------------- #
# Keyword baseline
# --------------------------------------------------------------------------- #
# (regex, weight). Patterns run on normalised text (see preprocess.normalize).
KEYWORD_RULES: dict[str, list[tuple[str, float]]] = {
    "NO_INTERNET": [
        (r"mati total", 3.0), (r"\blos\b", 3.0), (r"lampu (los )?merah", 2.5),
        (r"tidak (bisa|ada) (internet|browsing|akses|koneksi|sinyal)", 2.5),
        (r"internet (mati|tidak jalan|hilang)", 2.5), (r"no internet", 2.5),
        (r"tidak bisa (buka|terhubung)", 1.5), (r"wifi .*tidak ada internet", 2.5),
        (r"\bmati\b", 1.0), (r"offline", 1.5),
    ],
    "INTERNET_LAMBAT": [
        (r"\blambat\b", 3.0), (r"pelan", 2.0), (r"buffer", 2.0), (r"loading (lama|terus)", 2.0),
        (r"\blag\b|nge-?lag", 2.0), (r"ping (tinggi|gede|besar)", 2.0),
        (r"speed(test)? (kecil|turun|rendah|jelek)", 2.5), (r"tidak sesuai paket", 2.5),
        (r"kecepatan", 1.5), (r"\bmbps\b", 1.0),
    ],
    "KONEKSI_TIDAK_STABIL": [
        (r"putus-putus", 3.0), (r"putus (terus|lagi|nyambung)", 3.0), (r"sering putus", 3.0),
        (r"\bputus\b", 1.5), (r"tidak stabil", 3.0), (r"naik turun", 2.5),
        (r"kadang (bisa|terhubung|jalan)", 2.5), (r"intermit+en", 3.0), (r"hilang timbul", 2.5),
        (r"re-?connect", 1.5),
    ],
    "GANGGUAN_PERANGKAT": [
        (r"modem (rusak|mati|panas|bunyi|restart sendiri)", 3.0), (r"(restart|reboot) (modem|ont|router)", 2.5),
        (r"\bont\b", 2.0),
        (r"router", 1.5), (r"adaptor|charger modem|kabel power", 2.5),
        (r"ssid|nama wifi (hilang|tidak muncul)", 2.5), (r"(lupa|ganti|ubah) (password|kata sandi)", 3.0),
        (r"\bstb\b|set ?top ?box", 2.5), (r"\bremote\b", 2.0), (r"lampu power", 2.0),
        (r"\brusak\b", 1.5), (r"\bmodem\b", 1.0), (r"\bperangkat\b", 1.0),
    ],
    "OUT_OF_SCOPE": [
        (r"tagihan|bayar|pembayaran|billing|denda", 3.0), (r"pasang baru|daftar baru|berlangganan", 3.0),
        (r"upgrade|downgrade|ganti paket|promo|harga paket", 3.0), (r"berhenti langganan|cabut layanan", 3.0),
        (r"pindah alamat|mutasi", 2.5), (r"poin|reward|voucher", 2.0),
    ],
}

_COMPILED = {k: [(re.compile(p), w) for p, w in v] for k, v in KEYWORD_RULES.items()}


class KeywordClassifier:
    """Weighted keyword matching with a softmax over intent scores.

    With no keyword hit at all, every intent scores 0 and the softmax is flat,
    so confidence is low and the dialogue manager asks a clarifying question.
    """

    name = "keyword"

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = temperature

    def predict(self, text: str) -> Prediction:
        norm = normalize(text)
        raw = {intent: sum(w for rx, w in rules if rx.search(norm)) for intent, rules in _COMPILED.items()}
        exps = {k: math.exp(v / self.temperature) for k, v in raw.items()}
        total = sum(exps.values())
        probs = {k: round(v / total, 4) for k, v in exps.items()}
        best = max(probs, key=probs.get)
        if raw[best] == 0:
            best = "OUT_OF_SCOPE"
        return Prediction(intent=best, confidence=probs[best], scores=probs, model=self.name)


# --------------------------------------------------------------------------- #
# Random Forest v2 (indicare-capstone) & Hybrid (RF v2 + keyword OOS/fallback)
# --------------------------------------------------------------------------- #
class RandomForestClassifierNLU:
    """Random Forest v2 intent classifier ported from indicare-capstone."""

    name = "random_forest_v2"

    def __init__(self, model_path: Path) -> None:
        import joblib
        import pandas as pd

        self._pd = pd
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.features = list(bundle.get("features") or MODEL_FEATURES_V2)
        self.classes = [str(c) for c in self.model.classes_]

    def predict(self, text: str) -> Prediction:
        norm = normalize(text)
        # Check both raw and normalized text so RF sees slang-normalized tokens too.
        feats = extract_rf_features(f"{text} {norm}")
        row = self._pd.DataFrame([[feats[k] for k in self.features]], columns=self.features)
        probs = self.model.predict_proba(row)[0]
        scores = {cls: round(float(p), 4) for cls, p in zip(self.classes, probs)}
        scores.setdefault("OUT_OF_SCOPE", 0.0)
        best = max(scores, key=scores.get)
        return Prediction(intent=best, confidence=scores[best], scores=scores, model=self.name)


class HybridClassifier:
    """Combines Random Forest v2 with KeywordClassifier for OUT_OF_SCOPE & low-recall guards."""

    name = "hybrid_rf_v2"

    def __init__(self, rf: RandomForestClassifierNLU, kw: KeywordClassifier, threshold: float = 0.60) -> None:
        self.rf = rf
        self.kw = kw
        self.threshold = threshold

    def predict(self, text: str) -> Prediction:
        kw_pred = self.kw.predict(text)
        if kw_pred.intent == "OUT_OF_SCOPE" and kw_pred.confidence >= self.threshold:
            return Prediction(
                intent="OUT_OF_SCOPE", confidence=kw_pred.confidence, scores=kw_pred.scores, model=self.name
            )
        rf_pred = self.rf.predict(text)
        if rf_pred.confidence >= self.threshold:
            return Prediction(intent=rf_pred.intent, confidence=rf_pred.confidence, scores=rf_pred.scores, model=self.name)
        if kw_pred.confidence >= self.threshold:
            return Prediction(intent=kw_pred.intent, confidence=kw_pred.confidence, scores=kw_pred.scores, model=self.name)
        return rf_pred if rf_pred.confidence >= kw_pred.confidence else kw_pred


# --------------------------------------------------------------------------- #
# IndoBERT
# --------------------------------------------------------------------------- #
# Customers use "ONT" for the modem, but the training data has few examples, so
# IndoBERT rejects "ont mati" as off-topic. It sees the familiar word instead.
_ONT = re.compile(r"\b(?:modem )?ont(?: modem)?\b")


class IndoBERTClassifier:
    """Fine-tuned IndoBERT sequence classifier loaded from a local folder.

    The folder must contain the files saved by `trainer.save_model()` and
    `tokenizer.save_pretrained()` (config.json with id2label, model weights,
    tokenizer files).
    """

    name = "indobert"

    def __init__(self, model_dir: Path, max_length: int = 128) -> None:
        import torch  # imported lazily: heavy, optional dependency
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.max_length = max_length
        self.vocab = frozenset(self.tokenizer.get_vocab())

    def predict(self, text: str) -> Prediction:
        if is_unreadable(text, self.vocab):
            # Same result as the keyword model without a hit: low confidence, so the bot asks to clarify.
            flat = round(1 / len(self.id2label), 4)
            return Prediction(intent="OUT_OF_SCOPE", confidence=flat,
                              scores=dict.fromkeys(self.id2label.values(), flat), model=self.name)
        norm = _ONT.sub("modem", normalize(text))
        enc = self.tokenizer(norm, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            logits = self.model(**enc).logits[0]
        probs = self._torch.softmax(logits, dim=-1).tolist()
        scores = {self.id2label[i]: round(p, 4) for i, p in enumerate(probs)}
        best = max(scores, key=scores.get)
        return Prediction(intent=best, confidence=scores[best], scores=scores, model=self.name)


def load_classifier(backend: str, model_dir: Path, rf_model_path: Path | None = None) -> IntentClassifier:
    if backend == "indobert":
        if not model_dir.exists():
            log.warning("IndoBERT folder %s not found; falling back", model_dir)
        else:
            try:
                return IndoBERTClassifier(model_dir)
            except ImportError:
                log.warning("transformers/torch not installed; falling back")
    if backend in {"random_forest", "hybrid"} and rf_model_path and rf_model_path.exists():
        rf = RandomForestClassifierNLU(rf_model_path)
        return rf if backend == "random_forest" else HybridClassifier(rf, KeywordClassifier())
    if backend in {"random_forest", "hybrid"}:
        log.warning("Random Forest model %s not found; falling back to keyword classifier", rf_model_path)
    return KeywordClassifier()
