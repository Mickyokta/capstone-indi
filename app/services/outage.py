"""Optional mass-outage (GAMAS) check via the Cloudflare Radar API.

Disabled unless CLOUDFLARE_RADAR_TOKEN is set. Results are cached for 15
minutes so the API is not called on every chat message. Cloudflare Radar data is
CC BY-NC 4.0: credit Cloudflare Radar in the app/report.

NOTE: written against the documented /radar/annotations/outages endpoint but not
yet run with a real token. Verify the response shape once a token is available.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone

log = logging.getLogger(__name__)

RADAR_URL = "https://api.cloudflare.com/client/v4/radar/annotations/outages"


@dataclass
class OutageInfo:
    active: bool
    detail: str = ""
    source: str = "cloudflare_radar"


class NullOutageProvider:
    def current(self) -> OutageInfo | None:
        return None


class CloudflareRadarOutageProvider:
    def __init__(self, token: str, asn: int, ttl_seconds: int = 900, timeout: float = 5.0) -> None:
        self.token = token
        self.asn = asn
        self.ttl = ttl_seconds
        self.timeout = timeout
        self._cache: tuple[float, OutageInfo | None] | None = None

    def _fetch(self) -> OutageInfo | None:
        qs = urllib.parse.urlencode({"asn": self.asn, "dateRange": "1d", "format": "json"})
        req = urllib.request.Request(f"{RADAR_URL}?{qs}", headers={"Authorization": f"Bearer {self.token}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.load(resp)
        now = datetime.now(timezone.utc)
        for ann in payload.get("result", {}).get("annotations", []):
            end = ann.get("endDate")
            ongoing = end is None or datetime.fromisoformat(end.replace("Z", "+00:00")) > now
            if ongoing:
                detail = ann.get("description") or ann.get("outage", {}).get("outageCause") or "gangguan terdeteksi"
                return OutageInfo(active=True, detail=str(detail))
        return OutageInfo(active=False)

    def current(self) -> OutageInfo | None:
        if self._cache and time.monotonic() - self._cache[0] < self.ttl:
            return self._cache[1]
        try:
            info = self._fetch()
        except Exception as exc:  # network errors must never break the chat
            log.warning("Cloudflare Radar check failed: %s", exc)
            info = None
        self._cache = (time.monotonic(), info)
        return info


def make_outage_provider(token: str, asn: int):
    return CloudflareRadarOutageProvider(token, asn) if token else NullOutageProvider()
