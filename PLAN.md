# PLAN: IndoBERT + Isolation Forest Conversational Agent Backend

Single source of truth for the backend design. Any agent or teammate working on this repo should follow it and update the roadmap checkboxes.

**Title:** Rancang Bangun Backend Conversational Agent IndoBERT-Isolation Forest untuk Klasifikasi Keluhan dan Deteksi Anomali IndiHome

**Scope (this repo):** backend API, ML models (IndoBERT intent classifier, Isolation Forest line-anomaly detector), dialogue/escalation logic, evaluation scripts.
**Out of scope:** the mobile app (teammate, separate repo/title, Naive Bayes), real Telkom system integration, billing/administrative complaints.

---

## 1. Architecture

```
Mobile app ──HTTP/JSON──> FastAPI (/api/v1)
                              │
          ┌───────────────────┼─────────────────────────┐
          ▼                   ▼                         ▼
   NLU (IndoBERT /      Dialogue manager          Ticketing
   keyword baseline)    (pure routing rules)      (assign technician,
          │                   │                    status lifecycle)
          │          ┌────────┴─────────┐
          │          ▼                  ▼
          │   Mass-outage check   Line diagnosis
          │   (Cloudflare Radar,  (mock iBooster + rules
          │    optional)           + Isolation Forest)
          └──────────────► SQLite / PostgreSQL ◄───────┘
```

### Routing for one message (`app/services/dialogue.py`)

1. Explicit "kirim teknisi" request → ticket.
2. While troubleshooting: "sudah normal" → RESOLVED; "belum" → next step, or ticket when the steps run out.
3. Greeting / thanks → small-talk reply.
4. Classify. Confidence < τ (0.60) → clarifying question with quick replies; after 2 tries → ticket for a human agent (intent `UNCLASSIFIED`). `OUT_OF_SCOPE` → redirect to 188 / myIndiHome.
5. Technical intent → mass-outage check → line diagnosis:

| Line status | Source | Action |
|---|---|---|
| FAULT | LOS / dying gasp / offline / session STOP, or Rx < -27 dBm | Ticket immediately, HIGH |
| DEGRADED | Rx < -25 dBm | Ticket immediately, MEDIUM |
| SUSPECT | Isolation Forest outlier only | 1 self-help step, then ticket (HIGH) |
| NORMAL / UNKNOWN | — | All self-help steps, then ticket (intent default priority) |

**Why SUSPECT is not an instant escalation:** the Isolation Forest flags statistical outliers in *both* directions, including unusually strong signal (e.g. -14 dBm), which is not a fault. Treating it as a "shorten self-help" signal is a deliberate design choice to discuss in the paper.

**Rx thresholds (-25 / -27 dBm) are placeholders.** Confirm them against Telkom SOP or the ITU-T G.984 class B+ power budget and cite the source. They are configurable in `.env`.

### Data model (`app/models.py`)

`intents`, `troubleshoot_steps`, `network_status` (mock iBooster), `technicians`, `chat_sessions`, `chat_messages` (also the prediction log: intent, confidence, model per bot turn), `tickets`, `ticket_logs`.

---

## 2. Data

| Source | Use | Not used for |
|---|---|---|
| Ticket export (9,017 tickets, Witel Jakarta Pusat, Jan–Okt 2026) | Intent taxonomy, symptom → steps mapping, class distribution (NO_INTERNET ≈76%) | Training IndoBERT: the text field is operator symptom codes (~45 unique strings), not customer language |
| iBooster telemetry (758 lines) | Mock `network_status`, Isolation Forest training (705 ONLINE lines with complete optics) | Supervised fault prediction: not linked to tickets |
| Utterance dataset (to build) | IndoBERT training: ~300–500 utterances per intent, human-written + LLM paraphrases, reviewed and deduplicated | — |
| Real public complaints (to collect) | **Independent test set** (~50–100 per intent), e.g. replies to @IndiHomeCare, myIndiHome Play Store reviews, Google Form | Training (keep strictly separate) |

Telemetry cleaning (`ml/prepare_telemetry.py`): two power scales unified (`-20750` → `-20.75` dBm); sentinels (`0`, `-`, `65.53`, `-40.5`) become missing and are never imputed as 0; profile `DOWN-337920KB0` → 330 Mbps; session time → hours; identifiers removed.

---

## 3. Research mapping

| RQ | Question | How this repo answers it |
|---|---|---|
| RQ1 | How well does fine-tuned IndoBERT classify complaint intents vs baselines? | Keyword baseline (`KeywordClassifier`) + TF-IDF/SVM + IndoBERT evaluated on the same **real** test set: accuracy, precision, recall, **macro F1**, confusion matrix |
| RQ2 | Does combining intent + line diagnosis (rules + Isolation Forest) route complaints better than intent alone? | `python -m ml.eval_routing` → correct routing rate, wrong escalation rate, unnecessary self-help steps, turns (intent_only vs intent_network) |
| RQ3 | Does the API meet its functional and performance requirements? | `pytest` (functional / black-box via TestClient), Postman collection, response-time measurement |

Starter routing result (keyword NLU, 18 scenarios written by us, so optimistic): intent_network 100% correct routing vs intent_only 55.6%, with 21 unnecessary self-help steps on broken lines. **The final scenario set must be built independently**, with expected outcomes checked against SOP or by a technician, and should grow to ~50 scenarios with realistic customer wording.

---

## 4. Roadmap

### Phase 1: Backend skeleton ✅
- [x] FastAPI project, SQLite, seed data, Swagger
- [x] Keyword classifier (placeholder + baseline)
- [x] Telemetry anonymisation + Isolation Forest + rule layer
- [x] Dialogue manager with confidence threshold, self-help, escalation
- [x] Ticketing with area-based least-loaded technician assignment and status lifecycle
- [x] Unit tests (core) + API tests
- [x] Routing evaluation script + starter scenarios

### Phase 2: IndoBERT
- [ ] Intent labelling guideline (definitions + borderline examples per intent)
- [x] Seed utterance dataset: `data/utterances/train_seed.csv` (350 lines, 70 per intent, from ticket symptom codes; LLM-written, needs team review)
- [ ] Expand to 300–500 per intent: team-written sentences + paraphrases → `train_extra*.csv` (`text,intent`)
- [ ] Collect + label real test set (`data/utterances/test_real.csv`); optional second annotator → Cohen's kappa
- [x] Colab notebook `ml/indobert_colab.ipynb` (generated by `ml/make_notebook.py`): Experiment 0 on ticket codes, keyword + TF-IDF/SVM baselines, IndoBERT fine-tuning (lr 3e-5, batch 16, ≤8 epochs, early stopping), macro F1, confusion matrices, McNemar, τ calibration, export → `models/indobert-intent/`
- [ ] Run the notebook on Colab (T4 GPU) and commit `ringkasan_hasil.json` + figures to `docs/`
- [ ] Switch `NLU_BACKEND=indobert`, re-run `ml.eval_routing --nlu indobert`

### Phase 3: Hardening and integration
- [ ] Auth (JWT) for customer / technician / admin roles
- [ ] Agree on the API contract with the mobile app (export `openapi.json`)
- [ ] Postman collection + response-time test
- [ ] Cloudflare Radar token → verify `outage.py` against the real response
- [ ] Isolation Forest: try per-OLT-type models or add `olt_type` (flagged lines have higher OLT Tx, suggesting vendor differences)
- [ ] Docker (optional), PostgreSQL (optional)

### Later / Tugas Akhir delta
- Optional LLM rewriter on top of template replies (with on/off switch and user rating)
- M-Lab speed test result as evidence for `INTERNET_LAMBAT`
- Urgency/sentiment model for ticket priority

---

## 5. Conventions

- Run everything from the project root: `python -m ml.<script>`, `uvicorn app.main:app`.
- Keep `app/services/dialogue.py` free of database and web code so it stays unit-testable.
- Never commit `data/raw/`, `.env`, or model weights. Tokens (Kaggle, Hugging Face, Cloudflare) go in `.env` only.
- Every bot turn is logged in `chat_messages` with intent, confidence and model, so the evaluation can use real usage logs later.
