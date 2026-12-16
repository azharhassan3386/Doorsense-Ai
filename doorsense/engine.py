"""DoorSenseEngine: turns per-frame tracked detections into counts, dwell times, logs and alerts.

The engine is independent of the detector, so it runs the same on live YOLO output or on the
synthetic simulator.
"""
from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from .alerts import Alert, AlertManager
from .dwell import DwellSession, DwellTracker
from .gate import CrossingEvent, TwoLineGate
from .geometry import Line, denorm, point_in_polygon
from .heatmap import Heatmap
from .identity import IdStitcher
from .snapshots import SnapshotWriter
from .storage import Storage


@dataclass
class Detection:
    track_id: int
    xyxy: tuple[float, float, float, float]
    conf: float = 1.0


@dataclass
class FrameResult:
    crossings: list[CrossingEvent] = field(default_factory=list)
    sessions: list[DwellSession] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)


class DoorSenseEngine:
    def __init__(self, cfg, frame_size: tuple[int, int], wall_start: datetime | None = None, run_id: str | None = None):
        self.cfg = cfg
        self.w, self.h = frame_size
        self.wall_start = wall_start or datetime.now()
        g = cfg.geometry
        pa, pb = denorm(g.line_a, self.w, self.h), denorm(g.line_b, self.w, self.h)
        self.line_a, self.line_b = Line(*pa), Line(*pb)
        self.zone = denorm(g.zone, self.w, self.h)
        self.anchor = g.anchor

        self.gate = TwoLineGate(self.line_a, self.line_b, g.a_to_b, cfg.gate.max_gap_s, cfg.gate.margin_px, cfg.gate.deadband_px)
        self.dwell = DwellTracker(cfg.dwell.exit_grace_s, cfg.dwell.min_session_s, cfg.dwell.loiter_alert_s)
        self.ids = IdStitcher(cfg.identity.stitch, cfg.identity.max_gap_s, cfg.identity.max_dist_frac * self.w,
                              frame_size=(self.w, self.h))

        out = Path(cfg.output.dir)
        self.out_dir = out
        self.storage = Storage(out, run_id)
        self.snaps = SnapshotWriter(out, cfg.privacy.blur_snapshots, cfg.output.snapshot_quality)
        self.alerts = AlertManager(self.storage, cfg.occupancy.max_capacity, cfg.alerts.webhook_url, cfg.alerts.cooldown_s)
        self.heat = Heatmap(self.w, self.h)
        self.heat.load(out)

        self.count_in = 0
        self.count_out = 0
        self.initial_occupancy = int(cfg.occupancy.initial)
        self.peak_occupancy = self.initial_occupancy
        self.inside_now: set[int] = set()
        self.current: dict[int, Detection] = {}
        self.trails: dict[int, deque] = {}
        self._trail_seen: dict[int, float] = {}
        self.last_crossing: tuple[str, float] | None = None
        self.recent_alert: tuple[Alert, float] | None = None
        self._last_t: float | None = None
        self._last_heat_save = 0.0
        self._last_live_write = -1e9
        self._frame_no = 0
        self._last_frame = None

    # -------------------------------------------------------------- helpers
    def wall(self, t: float) -> datetime:
        return self.wall_start + timedelta(seconds=t)

    def anchor_point(self, d: Detection) -> tuple[float, float]:
        x1, y1, x2, y2 = d.xyxy
        cx = (x1 + x2) / 2
        return (cx, (y1 + y2) / 2) if self.anchor == "center" else (cx, y2)

    @property
    def occupancy(self) -> int:
        return max(0, self.initial_occupancy + self.count_in - self.count_out)

    # -------------------------------------------------------------- main step
    def process(self, frame, dets: list[Detection], t: float) -> FrameResult:
        res = FrameResult()
        self._frame_no += 1
        self._last_frame = frame
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 1.0)
        self._last_t = t

        pts = {d.track_id: self.anchor_point(d) for d in dets}
        vmap = self.ids.resolve_frame([(d.track_id, pts[d.track_id]) for d in dets], t)

        self.current = {}
        inside: set[int] = set()
        for d in dets:
            vid = vmap[d.track_id]
            if vid in self.current:
                continue
            self.current[vid] = d
            p = pts[d.track_id]
            trail = self.trails.setdefault(vid, deque(maxlen=45))
            trail.append(p)
            self._trail_seen[vid] = t
            self.heat.add(p[0], p[1], dt)
            if point_in_polygon(p, self.zone):
                inside.add(vid)
            ev = self.gate.update(vid, p, t)
            if ev:
                self._on_crossing(ev, d, frame, res)

        closed, loiter = self.dwell.update(inside, t)
        for s in closed:
            self._log_session(s, res)
        for vid, secs in loiter:
            a = self.alerts.on_loiter(vid, secs, self.wall(t), t)
            if a:
                res.alerts.append(a)
                self.recent_alert = (a, t)
        self.inside_now = inside

        for vid in [v for v, seen in self._trail_seen.items() if t - seen > 2.0]:
            self.trails.pop(vid, None)
            del self._trail_seen[vid]
        if self._frame_no % 200 == 0:
            self.gate.prune(t)

        every = self.cfg.output.heatmap_every_s
        if every and t - self._last_heat_save >= every:
            self._last_heat_save = t
            self.heat.save(self.out_dir, frame)
        if t - self._last_live_write >= 1.0:
            self._last_live_write = t
            self._write_live(t)
        return res

    def _on_crossing(self, ev: CrossingEvent, d: Detection, frame, res: FrameResult) -> None:
        if ev.direction == "IN":
            self.count_in += 1
        else:
            self.count_out += 1
        self.peak_occupancy = max(self.peak_occupancy, self.occupancy)
        when = self.wall(ev.t)
        others = [o.xyxy for vid, o in self.current.items() if o is not d]
        snap = self.snaps.save(frame, d.xyxy, ev.visitor_id, ev.direction, when, others)
        self.storage.log_crossing(when, ev.visitor_id, ev.direction, self.occupancy, snap)
        self.last_crossing = (ev.direction, ev.t)
        res.crossings.append(ev)
        a = self.alerts.on_occupancy(self.occupancy, when, ev.t)
        if a:
            res.alerts.append(a)
            self.recent_alert = (a, ev.t)

    def _log_session(self, s: DwellSession, res: FrameResult) -> None:
        self.storage.log_dwell(self.wall(s.start_t), self.wall(s.end_t), s.visitor_id, s.duration)
        res.sessions.append(s)

    # -------------------------------------------------------------- state / shutdown
    def stats(self) -> dict:
        ds = self.dwell.stats()
        return {
            "in": self.count_in, "out": self.count_out, "occupancy": self.occupancy,
            "peak_occupancy": self.peak_occupancy,
            "unique_visitors": self.ids.total_visitors, "stitched_ids": self.ids.stitched,
            "in_zone_now": len(self.inside_now),
            "dwell_sessions": ds["sessions"], "avg_dwell_s": round(ds["avg_s"], 2),
            "max_dwell_s": round(ds["max_s"], 2), "median_dwell_s": round(ds["median_s"], 2),
        }

    def reset_counts(self) -> None:
        self.count_in = self.count_out = 0
        self.peak_occupancy = self.initial_occupancy

    def _write_live(self, t: float) -> None:
        tmp = self.out_dir / "live.json.tmp"
        data = {"updated": self.wall(t).strftime("%Y-%m-%d %H:%M:%S"), **self.stats()}
        try:
            tmp.write_text(json.dumps(data))
            os.replace(tmp, self.out_dir / "live.json")
        except OSError:
            pass

    def close(self, t: float | None = None) -> dict:
        t = self._last_t if t is None else t
        for s in self.dwell.flush():
            self.storage.log_dwell(self.wall(s.start_t), self.wall(s.end_t), s.visitor_id, s.duration)
        self.heat.save(self.out_dir, self._last_frame)
        if t is not None:
            self._write_live(t)
        summary = self.stats()
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        self.storage.close()
        return summary
