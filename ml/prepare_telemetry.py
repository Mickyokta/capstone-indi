"""Clean and anonymise the iBooster telemetry sheet into data/processed/network_status.csv.

Usage (from the project root):
    python -m ml.prepare_telemetry data/raw/Dataset_Final_Review_IndiHome_RF.xlsx

What it does
* Drops identifying columns: real service numbers, IP addresses, MAC, ONU serial,
  OLT port path (Calling_Station_ID), NE/BRAS/embassy IPs, realm.
* Replaces each line with a synthetic service number (SVC-0001 ...) and a
  deterministic demo area (kecamatan in Jakarta Pusat).
* Normalises optical power to dBm (two scales in the export), parses package
  speed from the traffic profile, converts session time to hours.

The raw Excel file stays in data/raw/ (git-ignored) and must not be committed.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from app.services.anomaly import normalize_dbm

SHEET = "IBOOSTER_RAW_TERPISAH"
AREAS = ["Gambir", "Sawah Besar", "Kemayoran", "Senen", "Cempaka Putih", "Menteng", "Tanah Abang", "Johar Baru"]


def parse_profile_mbps(raw) -> float | None:
    """'DOWN-337920KB0' -> 330.0 (provisioned profile in Mbps; KB/1024)."""
    m = re.search(r"(\d+)KB", str(raw))
    return round(int(m.group(1)) / 1024, 1) if m else None


def parse_session_hours(raw) -> float | None:
    """'12:49:54' -> 12.83 h; Excel day fractions like 5.03 -> 120.8 h."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip()
    if ":" in s:
        try:
            h, m, sec = (int(float(x)) for x in s.split(":"))
            return round(h + m / 60 + sec / 3600, 2)
        except ValueError:
            return None
    try:
        return round(float(s) * 24, 2)
    except ValueError:
        return None


# Physically plausible ranges (dBm). Values outside are export sentinels
# (e.g. 65.53 from 65535, -40.5) and are treated as "no reading".
VALID_RANGE = {
    "onu_rx_dbm": (-40.0, 0.0),
    "olt_rx_dbm": (-40.0, 0.0),
    "onu_tx_dbm": (-5.0, 10.0),
    "olt_tx_dbm": (-5.0, 10.0),
}


def in_range(value: float | None, lo: float, hi: float) -> float | None:
    return value if value is not None and lo <= value <= hi else None


def clean_status(raw) -> str | None:
    s = str(raw).strip().upper()
    return None if s in {"", "-", "NAN", "NONE"} else s


def prepare(xlsx: Path, out_csv: Path) -> pd.DataFrame:
    raw = pd.read_excel(xlsx, sheet_name=SHEET)
    df = pd.DataFrame(
        {
            "service_no": [f"SVC-{i:04d}" for i in range(1, len(raw) + 1)],
            "area": [AREAS[i % len(AREAS)] for i in range(len(raw))],
            "onu_link_status": raw["ONU_Link_Status"].map(clean_status),
            "connection_status": raw["Connection_Status"].map(clean_status),
            "onu_rx_dbm": raw["ONU_Rx_dBm_raw"].map(normalize_dbm),
            "onu_tx_dbm": raw["ONU_Tx_dBm_raw"].map(normalize_dbm),
            "olt_rx_dbm": raw["OLT_Rx_dBm_raw"].map(normalize_dbm),
            "olt_tx_dbm": raw["OLT_Tx_dBm_raw"].map(normalize_dbm),
            "fiber_length_m": pd.to_numeric(raw["Fiber_Length_m"], errors="coerce"),
            "olt_type": raw["OLT_Type"].where(raw["OLT_Type"].notna(), None),
            "onu_type": raw["ONU_Type"].where(raw["ONU_Type"].notna(), None),
            "profile_down_mbps": raw["Traffic_Profile_DOWN"].map(parse_profile_mbps),
            "profile_up_mbps": raw["Traffic_Profile_UP"].map(parse_profile_mbps),
            "session_hours": raw["AcctSessionTime"].map(parse_session_hours),
            "last_seen": pd.to_datetime(raw["Last_Seen"], errors="coerce"),
        }
    )
    for col, (lo, hi) in VALID_RANGE.items():
        df[col] = df[col].map(lambda v, lo=lo, hi=hi: in_range(v, lo, hi)).astype(float)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("xlsx", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/processed/network_status.csv"))
    args = ap.parse_args(argv)
    df = prepare(args.xlsx, args.out)
    print(f"Wrote {len(df)} rows to {args.out}")
    print(df["onu_link_status"].value_counts(dropna=False).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
