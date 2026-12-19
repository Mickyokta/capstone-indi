# capstone-indi

Capstone Project Kelompok: backend for an IndiHome complaint chatbot.

**Judul:** Rancang Bangun Backend Conversational Agent IndoBERT-Isolation Forest untuk Klasifikasi Keluhan dan Deteksi Anomali IndiHome

A FastAPI service that:

1. **Classifies** a customer's free-text complaint into an intent (IndoBERT; keyword baseline until the model is trained).
2. **Checks the customer's line** in a mock iBooster table using rules plus an **Isolation Forest** anomaly model.
3. **Routes** the complaint: guided self-troubleshooting, or an automatic ticket assigned to a technician.

The mobile app (frontend) consumes this API. See [PLAN.md](PLAN.md) for the architecture, roadmap and how each part maps to the research questions.

---

## Quick start (Windows, VS Code terminal)

Requires **Python 3.10+**.

```powershell
cd "C:\mek\important\2. college\semester 7\6. capstone project\capstone-kelompok\capstone-indi"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs** (Swagger UI) to try every endpoint.

On first start the app creates `indihome.db` (SQLite), seeds the intents, troubleshooting steps, demo technicians and 758 anonymised lines, and trains the Isolation Forest if `models/isolation_forest.joblib` is missing (a few seconds).

Run the tests:

```powershell
pytest -q
```

## Try a conversation

`POST /api/v1/chat/message`

```json
{ "service_no": "SVC-0001", "text": "internet lemot banget dari tadi pagi" }
```

Send the returned `session_id` with every following message (e.g. `"text": "belum"`).

Demo lines (anonymised; diagnosis computed from the real telemetry):

| service_no | Line condition | Expected bot behaviour |
|---|---|---|
| `SVC-0001` | Normal (Rx -18.2 dBm) | Self-help steps |
| `SVC-0247` | ONU **LOS** | Ticket immediately, priority HIGH |
| `SVC-0023` | **Dying gasp** (power loss) | Ticket immediately, priority HIGH |
| `SVC-0094` | Weak signal (Rx -25.7 dBm) | Ticket immediately, priority MEDIUM |
| `SVC-0086` | Isolation Forest outlier | One self-help step, then ticket |

The Isolation Forest flags may differ slightly between scikit-learn versions.

## Main endpoints (`/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| POST | `/chat/message` | Send a customer message, get the bot reply, intent, confidence, quick replies, ticket |
| GET | `/chat/sessions/{id}` | Conversation history |
| POST | `/nlu/predict` | Classify a text (debugging / evaluation) |
| GET | `/network/{service_no}` | Mock iBooster data + line diagnosis |
| GET | `/tickets` | List tickets (`?status=`, `?service_no=`, `?technician_id=`) |
| GET | `/tickets/{ticket_no}` | Ticket detail with diagnosis and status log |
| PATCH | `/tickets/{ticket_no}/status` | Technician updates status (`ON_THE_WAY`, `IN_PROGRESS`, `RESOLVED`, `CLOSED`) |
| GET | `/technicians` | Technicians and their workload |
| GET | `/intents` | Intent catalogue with troubleshooting steps |
| GET | `/health` | Which models are loaded |

## Project layout

```
app/
  main.py            FastAPI app, startup (DB init, model loading)
  config.py          Settings (env vars / .env)
  models.py          Database tables
  schemas.py         API request/response models (contract with the mobile app)
  seed.py            Seed data loader
  routers/           chat, network, tickets/technicians/intents
  services/
    preprocess.py    Informal Indonesian text normalisation
    nlu.py           IndoBERT + keyword baseline classifiers
    anomaly.py       Line diagnosis: rules + Isolation Forest
    dialogue.py      Dialogue manager (pure routing logic)
    chat_service.py  Connects dialogue, models and database
    ticketing.py     Tickets, technician assignment, status lifecycle
    outage.py        Optional Cloudflare Radar mass-outage check
    knowledge.py     Intents and troubleshooting steps
    responses.py     Bot reply templates
ml/
  prepare_telemetry.py      Raw Excel -> anonymised CSV
  train_isolation_forest.py Train + report
  eval_routing.py           Scenario evaluation for RQ2 (intent-only vs intent+network)
data/
  raw/               Internal Excel files (git-ignored, never commit)
  processed/         Anonymised network_status.csv
  scenarios/         Routing evaluation scenarios
docs/                Generated reports
tests/               Unit + API tests
```

## Data and privacy

The raw iBooster export contains real service numbers, IP addresses and MAC addresses. Keep it in `data/raw/` (git-ignored). Only the anonymised `data/processed/network_status.csv` is committed: identifiers are replaced with `SVC-xxxx`, and IP, MAC, serial and port columns are dropped.

To regenerate it:

```powershell
python -m ml.prepare_telemetry "data\raw\Dataset_Final_Review_IndiHome_RF.xlsx"
python -m ml.train_isolation_forest
```
