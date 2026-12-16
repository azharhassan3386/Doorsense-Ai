"""End-to-end: scripted people -> engine -> SQLite/CSV/snapshots/report."""
import sqlite3

import numpy as np
import pytest

from doorsense.config import load_config
from doorsense.report import generate_report
from doorsense.simulate import run_simulation

cv2 = pytest.importorskip("cv2")


def cfg_for(tmp_path, **extra):
    over = {"output": {"dir": str(tmp_path), "heatmap_every_s": 0}, "dwell": {"loiter_alert_s": 5},
            "occupancy": {"max_capacity": 3}}
    for k, v in extra.items():
        over.setdefault(k, {}).update(v)
    return load_config("config.yaml", over)


def test_counts_match_script(tmp_path):
    r = run_simulation(cfg_for(tmp_path))
    s = r.summary
    assert s["in"] == r.expected_in == 10
    assert s["out"] == r.expected_out == 6
    assert s["occupancy"] == 4
    assert s["unique_visitors"] == 20          # one id per scripted person
    assert s["stitched_ids"] == 3              # the three tracker id switches were repaired
    assert s["dwell_sessions"] == 20
    assert s["max_dwell_s"] >= 8.0             # the loiterers


def test_persistence_and_audit_trail(tmp_path):
    r = run_simulation(cfg_for(tmp_path))
    con = sqlite3.connect(tmp_path / "doorsense.db")
    rows = con.execute("SELECT direction, snapshot FROM crossings").fetchall()
    assert len(rows) == r.expected_in + r.expected_out
    assert all((tmp_path / snap).exists() for _, snap in rows)          # one snapshot per count
    kinds = {k for (k,) in con.execute("SELECT kind FROM alerts")}
    assert {"capacity_exceeded", "loitering"} <= kinds
    assert (tmp_path / "crossings.csv").read_text().count("\n") == len(rows) + 1
    assert (tmp_path / "heatmap.jpg").exists() and (tmp_path / "summary.json").exists()


def test_without_stitching_id_switches_lose_counts(tmp_path):
    r = run_simulation(cfg_for(tmp_path, identity={"stitch": False}))
    assert r.summary["in"] == r.expected_in - 2     # 2 "in_switch" people missed
    assert r.summary["out"] == r.expected_out - 1   # 1 "out_switch" person missed


def test_report_is_generated(tmp_path):
    run_simulation(cfg_for(tmp_path))
    p = generate_report(tmp_path, "2026-10-16")
    text = p.read_text()
    assert "<svg" in text and "Entered" in text and "capacity_exceeded" in text


def test_privacy_blur_changes_head_region(tmp_path):
    from doorsense.snapshots import SnapshotWriter
    from datetime import datetime
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
    box = (100, 60, 180, 240)
    plain = SnapshotWriter(tmp_path / "a", blur=False, quality=100).save(frame, box, 1, "IN", datetime(2026, 1, 1))
    blur = SnapshotWriter(tmp_path / "b", blur=True, quality=100).save(frame, box, 1, "IN", datetime(2026, 1, 1))
    a = cv2.imread(str(tmp_path / "a" / plain))[70:110, 110:170]
    b = cv2.imread(str(tmp_path / "b" / blur))[70:110, 110:170]
    assert b.std() < a.std() * 0.5
