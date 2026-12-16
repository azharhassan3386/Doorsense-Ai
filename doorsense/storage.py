"""SQLite + CSV logging."""
from __future__ import annotations

import csv
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS crossings(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    run_id TEXT,
    visitor_id INTEGER,
    direction TEXT NOT NULL,
    occupancy INTEGER,
    snapshot TEXT
);
CREATE TABLE IF NOT EXISTS dwell_sessions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    visitor_id INTEGER,
    start_ts TEXT NOT NULL,
    end_ts TEXT NOT NULL,
    duration_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    run_id TEXT,
    kind TEXT NOT NULL,
    message TEXT,
    value REAL
);
CREATE INDEX IF NOT EXISTS idx_crossings_ts ON crossings(ts);
CREATE INDEX IF NOT EXISTS idx_dwell_start ON dwell_sessions(start_ts);
"""

FMT = "%Y-%m-%d %H:%M:%S"


def fmt(dt: datetime) -> str:
    return dt.strftime(FMT)


class Storage:
    def __init__(self, out_dir: str | Path, run_id: str | None = None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.db_path = self.out_dir / "doorsense.db"
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.executescript(SCHEMA)
        self._csv = {
            "crossings": self._open_csv("crossings.csv", ["timestamp", "run_id", "visitor_id", "direction", "occupancy", "snapshot"]),
            "dwell": self._open_csv("dwell_sessions.csv", ["run_id", "visitor_id", "start", "end", "duration_s"]),
            "alerts": self._open_csv("alerts.csv", ["timestamp", "run_id", "kind", "message", "value"]),
        }

    def _open_csv(self, name: str, header: list[str]):
        path = self.out_dir / name
        new = not path.exists() or path.stat().st_size == 0
        f = open(path, "a", newline="", encoding="utf-8")
        w = csv.writer(f)
        if new:
            w.writerow(header)
            f.flush()
        return f, w

    def _write_csv(self, key: str, row: list) -> None:
        f, w = self._csv[key]
        w.writerow(row)
        f.flush()

    def log_crossing(self, when: datetime, visitor_id: int, direction: str, occupancy: int, snapshot: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO crossings(ts, run_id, visitor_id, direction, occupancy, snapshot) VALUES (?,?,?,?,?,?)",
                (fmt(when), self.run_id, visitor_id, direction, occupancy, snapshot))
            self._db.commit()
            self._write_csv("crossings", [fmt(when), self.run_id, f"V{visitor_id:06d}", direction, occupancy, snapshot])

    def log_dwell(self, start: datetime, end: datetime, visitor_id: int, duration_s: float) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO dwell_sessions(run_id, visitor_id, start_ts, end_ts, duration_s) VALUES (?,?,?,?,?)",
                (self.run_id, visitor_id, fmt(start), fmt(end), round(duration_s, 3)))
            self._db.commit()
            self._write_csv("dwell", [self.run_id, f"V{visitor_id:06d}", fmt(start), fmt(end), round(duration_s, 3)])

    def log_alert(self, when: datetime, kind: str, message: str, value: float = 0.0) -> None:
        with self._lock:
            self._db.execute("INSERT INTO alerts(ts, run_id, kind, message, value) VALUES (?,?,?,?,?)",
                             (fmt(when), self.run_id, kind, message, value))
            self._db.commit()
            self._write_csv("alerts", [fmt(when), self.run_id, kind, message, value])

    def close(self) -> None:
        with self._lock:
            self._db.commit()
            self._db.close()
            for f, _ in self._csv.values():
                f.close()


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """For the dashboard and reports."""
    return sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
