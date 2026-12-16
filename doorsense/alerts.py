"""Capacity and loitering alerts with optional webhook delivery."""
from __future__ import annotations

import json
import threading
import urllib.request
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Alert:
    kind: str
    message: str
    value: float
    when: datetime
    stream_t: float


class AlertManager:
    def __init__(self, storage, max_capacity: int = 0, webhook_url: str | None = None, cooldown_s: float = 30.0):
        self.storage = storage
        self.max_capacity = int(max_capacity or 0)
        self.webhook_url = webhook_url
        self.cooldown_s = cooldown_s
        self._over = False
        self._last: dict[str, float] = {}

    def on_occupancy(self, occupancy: int, when: datetime, t: float):
        if not self.max_capacity:
            return None
        if occupancy > self.max_capacity and not self._over:
            self._over = True
            return self._emit("capacity_exceeded", f"Occupancy {occupancy} exceeds limit {self.max_capacity}", occupancy, when, t)
        if occupancy <= self.max_capacity:
            self._over = False
        return None

    def on_loiter(self, visitor_id: int, seconds: float, when: datetime, t: float):
        return self._emit("loitering", f"V{visitor_id:06d} has stayed in the door zone for {seconds:.0f}s", seconds, when, t,
                          key=f"loitering:{visitor_id}")

    def _emit(self, kind: str, message: str, value: float, when: datetime, t: float, key: str | None = None):
        key = key or kind
        last = self._last.get(key)
        if kind != "capacity_exceeded" and last is not None and (t - last) < self.cooldown_s:
            return None
        self._last[key] = t
        alert = Alert(kind, message, float(value), when, t)
        self.storage.log_alert(when, kind, message, float(value))
        if self.webhook_url:
            threading.Thread(target=self._post, args=(alert,), daemon=True).start()
        return alert

    def _post(self, a: Alert) -> None:
        body = json.dumps({"text": f"[DoorSense] {a.message}", "kind": a.kind, "value": a.value,
                           "timestamp": a.when.isoformat(timespec="seconds")}).encode()
        req = urllib.request.Request(self.webhook_url, data=body, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=5).read()
        except Exception as e:  # never let alert delivery break the counter
            print(f"[alerts] webhook failed: {e}")
