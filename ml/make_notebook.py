"""Generate ml/indobert_colab.ipynb (run from project root: python ml/make_notebook.py).

The text-normalisation code and keyword rules are copied verbatim from the backend so that
training, evaluation and serving use exactly the same preprocessing.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
preprocess_src = (ROOT / "app/services/preprocess.py").read_text(encoding="utf-8")
preprocess_src = preprocess_src.split('"""', 2)[2].replace("from __future__ import annotations\n", "").strip()
nlu_src = (ROOT / "app/services/nlu.py").read_text(encoding="utf-8")
rules_src = re.search(r"KEYWORD_RULES: .*?^_COMPILED = .*?$", nlu_src, re.S | re.M).group(0)

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text, tags=()):
    cells.append({"cell_type": "code", "metadata": {"tags": list(tags)}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md("""
# Fine-tuning IndoBERT untuk Klasifikasi Intent Keluhan IndiHome

Notebook Capstone **"Rancang Bangun Backend Conversational Agent IndoBERT-Isolation Forest untuk Klasifikasi Keluhan dan Deteksi Anomali IndiHome"**.

Isi notebook:
- **A.** Analisis dataset tiket yang sudah ada (`Dataset_Final_Review_IndiHome_RF.xlsx`) dan Eksperimen 0: mengapa kode gejala tiket tidak bisa langsung dipakai melatih model.
- **B.** Memuat dataset ujaran keluhan (`train_seed.csv` + tambahan dari tim) dan data uji riil (`test_real.csv`, jika ada).
- **C.** Baseline: pengklasifikasi kata kunci (sama persis dengan backend) dan TF-IDF + SVM.
- **D.** Fine-tuning `indobenchmark/indobert-base-p1`.
- **E.** Evaluasi: accuracy, precision, recall, macro F1, confusion matrix, uji McNemar.
- **F.** Kalibrasi ambang confidence τ.
- **G.** Menyimpan model dalam format yang langsung dibaca backend (`models/indobert-intent/`).

**Sebelum mulai:** menu *Runtime → Change runtime type → T4 GPU*, lalu *Runtime → Run all*.

**File yang dibutuhkan** (taruh di Google Drive folder `MyDrive/capstone-indi-colab/`, atau unggah saat diminta):
| File | Wajib | Asal |
|---|---|---|
| `Dataset_Final_Review_IndiHome_RF.xlsx` | ya | `data/raw/` di repo |
| `train_seed.csv` | ya | `data/utterances/` di repo |
| `train_extra*.csv` | tidak | ujaran tambahan dari tim (kolom `text,intent`) |
| `test_real.csv` | sangat disarankan | keluhan riil berlabel (kolom `text,intent`) untuk evaluasi akhir |
""")

md("## 0. Setup")
code("""
# Versi dipatok agar hasil dapat direproduksi (catat di laporan).
!pip -q install "transformers==4.46.3" "accelerate==1.1.1"
""", tags=["colab"])
code("""
import json, os, random, re, shutil, glob, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
random.seed(SEED); np.random.seed(SEED)
INTENTS = ["NO_INTERNET", "INTERNET_LAMBAT", "KONEKSI_TIDAK_STABIL", "GANGGUAN_PERANGKAT", "OUT_OF_SCOPE"]
label2id = {l: i for i, l in enumerate(INTENTS)}
id2label = {i: l for l, i in label2id.items()}

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
print("Colab:", IN_COLAB)
""")

md("### Lokasi data")
code("""
DRIVE_DIR = "/content/drive/MyDrive/capstone-indi-colab"
if IN_COLAB:
    from google.colab import drive, files
    drive.mount("/content/drive")
    DATA_DIR = Path(DRIVE_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    needed = ["Dataset_Final_Review_IndiHome_RF.xlsx", "train_seed.csv"]
    missing = [f for f in needed if not (DATA_DIR / f).exists()]
    if missing:
        print("File belum ada di Drive:", missing, "-> silakan unggah sekarang (boleh sekaligus test_real.csv / train_extra*.csv).")
        for name, content in files.upload().items():
            (DATA_DIR / name).write_bytes(content)
else:
    DATA_DIR = Path(os.environ.get("DATA_DIR", "."))
OUT_DIR = DATA_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(sorted(p.name for p in DATA_DIR.iterdir()))
""")

md("""
### Normalisasi teks (disalin dari `app/services/preprocess.py`)
Teks latih, teks uji, dan teks saat backend berjalan dinormalisasi dengan fungsi yang sama.
""")
code(preprocess_src + "\n\nprint(normalize('Inet gw LEMOT bgt!!! putus2 trs'))")

md("## A. Dataset tiket yang sudah ada")
code("""
XLSX = DATA_DIR / "Dataset_Final_Review_IndiHome_RF.xlsx"
tickets = pd.read_excel(XLSX, sheet_name="KANDIDAT_RF_REVIEW")
tickets = tickets.dropna(subset=["FITUR_GEJALA_TEKSTUAL", "TARGET_LABEL"])
print("Tiket berlabel:", len(tickets))
dist = tickets["TARGET_LABEL"].value_counts().rename("jumlah").to_frame()
dist["persen"] = (dist["jumlah"] / dist["jumlah"].sum() * 100).round(2)
dist["teks_unik"] = tickets.groupby("TARGET_LABEL")["FITUR_GEJALA_TEKSTUAL"].nunique()
display(dist) if "display" in globals() else print(dist)
print("Total teks unik:", tickets["FITUR_GEJALA_TEKSTUAL"].nunique())
""")
code("""
# Taksonomi gejala -> intent (dasar penyusunan ujaran dan langkah self-help), disimpan untuk laporan.
taxonomy = (tickets.assign(gejala=tickets["FITUR_GEJALA_TEKSTUAL"].str.split("|").str[-1].str.strip())
            .groupby(["TARGET_LABEL", "gejala"]).size().rename("jumlah").reset_index()
            .sort_values(["TARGET_LABEL", "jumlah"], ascending=[True, False]))
taxonomy.to_csv(OUT_DIR / "taksonomi_gejala_intent.csv", index=False)
taxonomy.head(15)
""")

md("""
### Eksperimen 0: melatih langsung pada kode gejala tiket
Kolom teks tiket berisi kode gejala pilihan petugas (hanya puluhan teks unik), bukan kalimat pelanggan. Eksperimen ini mengukur tiga hal dengan TF-IDF + SVM:
- **Split acak:** teks yang sama muncul di data latih dan uji, sehingga skor tampak sempurna (kebocoran data).
- **Split per teks unik:** skor tetap tinggi karena kode gejala berpola seragam (mis. "Bisa Browsing - Lambat" dan "Bisa Browsing (FISIK) - Lambat").
- **Transfer ke kalimat pelanggan** (dihitung di bagian B): model yang dilatih pada kode gejala diuji pada ujaran keluhan. Skor inilah yang menunjukkan apakah data tiket cukup untuk memahami bahasa pelanggan.
""")
code("""
X0 = tickets["FITUR_GEJALA_TEKSTUAL"].map(normalize).values
y0 = tickets["TARGET_LABEL"].values
svm0 = lambda: make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True), LinearSVC(C=1.0))

Xtr, Xte, ytr, yte = train_test_split(X0, y0, test_size=0.2, stratify=y0, random_state=SEED)
m = svm0().fit(Xtr, ytr)
rand_f1 = precision_recall_fscore_support(yte, m.predict(Xte), average="macro", zero_division=0)[2]

gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
tr_idx, te_idx = next(gss.split(X0, y0, groups=X0))
m = svm0().fit(X0[tr_idx], y0[tr_idx])
grp_f1 = precision_recall_fscore_support(y0[te_idx], m.predict(X0[te_idx]), average="macro", zero_division=0)[2]
exp0 = {"split_acak_macro_f1": round(float(rand_f1), 4), "split_per_teks_unik_macro_f1": round(float(grp_f1), 4),
        "teks_unik_uji": int(len(set(X0[te_idx])))}
print(exp0)
""")

md("## B. Dataset ujaran keluhan")
code("""
frames = [pd.read_csv(DATA_DIR / "train_seed.csv")]
for extra in sorted(glob.glob(str(DATA_DIR / "train_extra*.csv"))):
    frames.append(pd.read_csv(extra).assign(source=Path(extra).stem))
utt = pd.concat(frames, ignore_index=True)[["text", "intent"] + (["source"] if "source" in frames[0] else [])]
bad = sorted(set(utt["intent"]) - set(INTENTS))
assert not bad, f"Label tidak dikenal: {bad}"
utt["text_norm"] = utt["text"].astype(str).map(normalize)
before = len(utt)
utt = utt.drop_duplicates("text_norm").reset_index(drop=True)
print(f"Ujaran: {len(utt)} (duplikat dibuang: {before - len(utt)})")
print(utt["intent"].value_counts().to_string())

TEST_REAL = DATA_DIR / "test_real.csv"
if TEST_REAL.exists():
    test = pd.read_csv(TEST_REAL)
    test["text_norm"] = test["text"].astype(str).map(normalize)
    test = test[~test["text_norm"].isin(set(utt["text_norm"]))].reset_index(drop=True)  # cegah kebocoran
    train, val = train_test_split(utt, test_size=0.15, stratify=utt["intent"], random_state=SEED)
    TEST_KIND = "keluhan riil (test_real.csv)"
else:
    train, rest = train_test_split(utt, test_size=0.30, stratify=utt["intent"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["intent"], random_state=SEED)
    TEST_KIND = "SEMENTARA: potongan dari data seed (bukan keluhan riil)"
    print("\\nPERINGATAN: test_real.csv belum ada. Skor di bawah hanya untuk uji coba pipeline, "
          "bukan hasil akhir penelitian.\\n")
train, val, test = (d.reset_index(drop=True) for d in (train, val, test))
print(f"train={len(train)}  val={len(val)}  test={len(test)}  | data uji: {TEST_KIND}")
""")
code("""
# Eksperimen 0 (lanjutan): model yang dilatih pada kode gejala tiket, diuji pada kalimat pelanggan.
m_codes = svm0().fit(X0, y0)
tech = utt[utt["intent"] != "OUT_OF_SCOPE"]
p_tr = m_codes.predict(tech["text_norm"])
exp0["transfer_ke_ujaran_macro_f1"] = round(float(precision_recall_fscore_support(tech["intent"], p_tr, average="macro", zero_division=0)[2]), 4)
exp0["transfer_ke_ujaran_n"] = int(len(tech))
print(exp0)
""")

md("## C. Baseline")
code("""
# Aturan kata kunci disalin dari app/services/nlu.py (baseline sekaligus placeholder backend).
import math
""" + rules_src + """


def keyword_predict(text):
    norm = normalize(text)
    raw = {i: sum(w for rx, w in rules if rx.search(norm)) for i, rules in _COMPILED.items()}
    exps = {k: math.exp(v) for k, v in raw.items()}
    tot = sum(exps.values())
    probs = {k: v / tot for k, v in exps.items()}
    best = max(probs, key=probs.get)
    return ("OUT_OF_SCOPE" if raw[best] == 0 else best), probs[best]

kw_pred = np.array([keyword_predict(t)[0] for t in test["text"]])

svm = make_pipeline(
    make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
               TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    LinearSVC(C=1.0))
svm.fit(train["text_norm"], train["intent"])
svm_pred = svm.predict(test["text_norm"])

def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=INTENTS, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p, "macro_recall": r, "macro_f1": f}

results = {"Kata kunci": scores(test["intent"], kw_pred), "TF-IDF + SVM": scores(test["intent"], svm_pred)}
pd.DataFrame(results).T.round(4)
""")

md("## D. Fine-tuning IndoBERT")
code("""
import torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments,
                          EarlyStoppingCallback, set_seed)
set_seed(SEED)
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LEN = 128
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "TIDAK ADA (aktifkan T4 GPU)")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class IntentDataset(torch.utils.data.Dataset):
    def __init__(self, df):
        self.enc = tokenizer(list(df["text_norm"]), truncation=True, max_length=MAX_LEN)
        self.labels = [label2id[l] for l in df["intent"]]
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item

ds_train, ds_val, ds_test = IntentDataset(train), IntentDataset(val), IntentDataset(test)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(labels, preds), "macro_f1": f}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(INTENTS), id2label=id2label, label2id=label2id)

args = TrainingArguments(
    output_dir=str(OUT_DIR / "checkpoints"),
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
    load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
    num_train_epochs=8, learning_rate=3e-5, per_device_train_batch_size=16, per_device_eval_batch_size=32,
    weight_decay=0.01, warmup_ratio=0.1, logging_steps=20,
    fp16=torch.cuda.is_available(), report_to="none", seed=SEED)

trainer = Trainer(model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
                  processing_class=tokenizer, compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
train_out = trainer.train()
print(train_out)
""", tags=["gpu"])
code("""
def predict_proba(df):
    logits = trainer.predict(IntentDataset(df)).predictions
    return torch.softmax(torch.tensor(logits), dim=-1).numpy()

test_proba = predict_proba(test)
bert_pred = np.array([id2label[i] for i in test_proba.argmax(1)])
results["IndoBERT"] = scores(test["intent"], bert_pred)
log_hist = pd.DataFrame(trainer.state.log_history)
log_hist[log_hist["eval_macro_f1"].notna()][["epoch", "eval_loss", "eval_accuracy", "eval_macro_f1"]] if "eval_macro_f1" in log_hist else log_hist.tail()
""", tags=["gpu"])

md(f"## E. Evaluasi\nData uji yang dipakai ditampilkan di bawah. Gunakan **macro F1** sebagai metrik utama.")
code("""
print("Data uji:", TEST_KIND, "| n =", len(test))
comparison = pd.DataFrame(results).T.round(4)
comparison
""")
code("""
for name, pred in [("Kata kunci", kw_pred), ("TF-IDF + SVM", svm_pred), ("IndoBERT", bert_pred)]:
    print(f"===== {name} =====")
    print(classification_report(test["intent"], pred, labels=INTENTS, digits=4, zero_division=0))

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for ax, (name, pred) in zip(axes, [("Kata kunci", kw_pred), ("TF-IDF + SVM", svm_pred), ("IndoBERT", bert_pred)]):
    cm = confusion_matrix(test["intent"], pred, labels=INTENTS)
    ConfusionMatrixDisplay(cm, display_labels=[l.replace("_", "\\n") for l in INTENTS]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name); ax.tick_params(axis="x", labelrotation=0, labelsize=8); ax.tick_params(axis="y", labelsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "confusion_matrices.png", dpi=200); plt.show()
""")
code("""
# Uji McNemar: apakah perbedaan IndoBERT vs TF-IDF + SVM signifikan pada data uji yang sama?
from scipy.stats import binomtest, chi2
y = test["intent"].values
b = int(((bert_pred == y) & (svm_pred != y)).sum())   # IndoBERT benar, SVM salah
c = int(((bert_pred != y) & (svm_pred == y)).sum())   # IndoBERT salah, SVM benar
if b + c == 0:
    mcnemar = {"b": b, "c": c, "p_value": 1.0, "metode": "tidak ada perbedaan"}
elif b + c < 25:
    mcnemar = {"b": b, "c": c, "p_value": float(binomtest(b, b + c, 0.5).pvalue), "metode": "exact (binomial)"}
else:
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    mcnemar = {"b": b, "c": c, "p_value": float(chi2.sf(stat, 1)), "metode": "chi-square dengan koreksi kontinuitas"}
print(mcnemar, "-> signifikan (alpha 0,05)" if mcnemar["p_value"] < 0.05 else "-> tidak signifikan (alpha 0,05)")
""")

md("""
## F. Kalibrasi ambang confidence τ
Untuk setiap τ: **coverage** = proporsi pesan yang diterima model (confidence ≥ τ), **akurasi diterima** = akurasi pada pesan yang diterima. Pesan di bawah τ akan dijawab bot dengan pertanyaan klarifikasi.
""")
code("""
val_proba = predict_proba(val)
val_conf, val_pred = val_proba.max(1), np.array([id2label[i] for i in val_proba.argmax(1)])
rows = []
for tau in np.round(np.arange(0.30, 0.96, 0.05), 2):
    acc_mask = val_conf >= tau
    rows.append({"tau": tau, "coverage": acc_mask.mean(),
                 "akurasi_diterima": (val_pred[acc_mask] == val["intent"].values[acc_mask]).mean() if acc_mask.any() else np.nan})
tau_table = pd.DataFrame(rows)
ok = tau_table[(tau_table["akurasi_diterima"] >= 0.95) & (tau_table["coverage"] >= 0.80)]
TAU = float(ok["tau"].min()) if len(ok) else 0.60
print("τ terpilih:", TAU, "(aturan: τ terkecil dengan akurasi diterima ≥ 0,95 dan coverage ≥ 0,80; jika tidak ada, 0,60)")
ax = tau_table.plot(x="tau", y=["coverage", "akurasi_diterima"], marker="o", figsize=(7, 4), grid=True)
ax.axvline(TAU, ls="--", c="gray"); plt.savefig(OUT_DIR / "kalibrasi_tau.png", dpi=200); plt.show()
tau_table.round(3)
""", tags=["gpu"])

md("## G. Simpan model untuk backend")
code("""
MODEL_OUT = OUT_DIR / "indobert-intent"
trainer.save_model(str(MODEL_OUT))
tokenizer.save_pretrained(str(MODEL_OUT))

summary = {
    "model": MODEL_NAME, "max_len": MAX_LEN, "seed": SEED,
    "data": {"train": len(train), "val": len(val), "test": len(test), "test_kind": TEST_KIND},
    "hasil_uji": {k: {m: round(float(v), 4) for m, v in d.items()} for k, d in results.items()},
    "mcnemar_indobert_vs_svm": mcnemar, "tau_terpilih": TAU, "eksperimen_0_kode_gejala": exp0,
    "epoch_terbaik": trainer.state.best_model_checkpoint,
}
(OUT_DIR / "ringkasan_hasil.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
pd.DataFrame({"text": test["text"], "intent": test["intent"], "kata_kunci": kw_pred, "svm": svm_pred,
              "indobert": bert_pred, "confidence": test_proba.max(1)}).to_csv(OUT_DIR / "prediksi_uji.csv", index=False)
shutil.make_archive(str(OUT_DIR / "indobert-intent"), "zip", MODEL_OUT)
print(json.dumps(summary, indent=2, ensure_ascii=False))
print("\\nTersimpan di:", OUT_DIR)
if IN_COLAB:
    files.download(str(OUT_DIR / "indobert-intent.zip"))
""", tags=["gpu"])

md("""
## H. Memakai model di backend
1. Ekstrak `indobert-intent.zip` ke folder repo `models/indobert-intent/` (berisi `config.json`, `model.safetensors`, file tokenizer).
2. Di laptop: `pip install -r requirements-ml.txt` (torch versi CPU sudah cukup untuk inferensi).
3. Di `.env`: `NLU_BACKEND=indobert` dan `CONFIDENCE_THRESHOLD=<τ terpilih>`.
4. Jalankan `uvicorn app.main:app --reload`, lalu cek `/health` → `"nlu_model": "indobert"`.
5. Ulangi evaluasi routing: `python -m ml.eval_routing --nlu indobert`.

Catat di laporan: versi library, jumlah data per split, jenis data uji, hasil Eksperimen 0, tabel perbandingan, confusion matrix, hasil McNemar, dan τ terpilih.
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4, "nbformat_minor": 0,
}
for c in nb["cells"]:
    c["source"] = [line for line in c["source"].splitlines(keepends=True)]
out = ROOT / "ml" / "indobert_colab.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out, "cells:", len(cells))
