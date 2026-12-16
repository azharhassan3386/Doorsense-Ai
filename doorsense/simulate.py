"""Synthetic top-down scene for demos and tests (no camera, no model, no GPU needed).

It feeds scripted people straight into the engine, including awkward cases: people who turn
back between the gate lines, people who loiter at the door, people who pause inside the gate,
and tracker ID switches in the middle of a crossing (to prove the ID stitching works).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .engine import Detection, DoorSenseEngine

SCHEDULE = ["in", "out", "in", "in_switch", "out", "bounce", "in", "loiter", "out_switch", "in_pause",
            "out", "in", "loiter", "bounce", "in", "out", "in_pause", "in", "out", "in_switch"]
SPEED = 0.20     # frame heights per second
LOITER_SECONDS = 8.0
PAUSE_SECONDS = 3.0


@dataclass
class _Person:
    pid: int
    kind: str
    x: float
    kp: list                       # [(time_s, y_px)]
    track_id: int
    switch_t: float | None = None
    switched: bool = False
    hidden_until: float = -1.0

    @property
    def end(self) -> float:
        return self.kp[-1][0]

    def y_at(self, t: float):
        if t < self.kp[0][0] or t > self.kp[-1][0]:
            return None
        for (t0, y0), (t1, y1) in zip(self.kp, self.kp[1:]):
            if t0 <= t <= t1:
                return y0 if t1 == t0 else y0 + (y1 - y0) * (t - t0) / (t1 - t0)
        return self.kp[-1][1]


@dataclass
class SimResult:
    summary: dict
    expected_in: int
    expected_out: int
    expected_loiter: int
    frames: int
    log: list = field(default_factory=list)


def _build(kind: str, pid: int, x: float, t: float, H: int) -> _Person:
    v = SPEED * H
    # people walk in from / out to beyond the frame border, like real footage
    top, bottom, mid, near = -0.06 * H, 1.06 * H, 0.50 * H, 0.36 * H
    base = kind.replace("_switch", "")
    if base == "in":
        kp = [(t, top), (t + (bottom - top) / v, bottom)]
    elif base == "out":
        kp = [(t, bottom), (t + (bottom - top) / v, top)]
    elif base == "bounce":
        d = (mid - top) / v
        kp = [(t, top), (t + d, mid), (t + 2 * d, top)]
    elif base == "loiter":
        d = (near - top) / v
        kp = [(t, top), (t + d, near), (t + d + LOITER_SECONDS, near), (t + 2 * d + LOITER_SECONDS, top)]
    elif base == "in_pause":
        d1, d2 = (mid - top) / v, (bottom - mid) / v
        kp = [(t, top), (t + d1, mid), (t + d1 + PAUSE_SECONDS, mid), (t + d1 + PAUSE_SECONDS + d2, bottom)]
    else:
        raise ValueError(kind)
    p = _Person(pid, kind, x, kp, track_id=pid)
    if kind.endswith("_switch"):
        for (t0, y0), (t1, y1) in zip(kp, kp[1:]):
            if y0 != y1 and (y0 - mid) * (y1 - mid) <= 0:
                p.switch_t = t0 + (mid - y0) / (y1 - y0) * (t1 - t0)
                break
    return p


def _background(W: int, H: int) -> np.ndarray:
    import cv2
    img = np.full((H, W, 3), 38, np.uint8)
    for x in range(0, W, 80):
        cv2.line(img, (x, 0), (x, H), (46, 46, 46), 1)
    for y in range(0, H, 80):
        cv2.line(img, (0, y), (W, y), (46, 46, 46), 1)
    return img


def _draw_person(img, cx, cy, bw, bh, color) -> None:
    import cv2
    cv2.ellipse(img, (int(cx), int(cy)), (int(bw * 0.5), int(bh * 0.28)), 0, 0, 360, color, -1)
    cv2.circle(img, (int(cx), int(cy)), int(bw * 0.2), (225, 205, 180), -1)


def run_simulation(cfg, size=(960, 540), fps: int = 25, seed: int = 7, show: bool = False,
                   save_video: str | None = None, render: bool = True, wall_start: datetime | None = None) -> SimResult:
    import cv2
    from .overlay import Overlay

    W, H = size
    rng = random.Random(seed)
    people, t = [], 1.0
    for i, kind in enumerate(SCHEDULE, start=1):
        people.append(_build(kind, i, rng.uniform(0.25, 0.75) * W, t, H))
        t += rng.uniform(1.2, 2.5)

    exp_in = sum(1 for p in people if p.kind.startswith(("in", )))
    exp_out = sum(1 for p in people if p.kind.startswith("out"))
    exp_loiter = sum(1 for p in people if p.kind == "loiter")
    total = max(p.end for p in people) + 3.0
    next_track = 1000

    engine = DoorSenseEngine(cfg, (W, H), wall_start or datetime(2026, 10, 16, 9, 0, 0), run_id="simulation")
    overlay = Overlay(cfg)
    writer = None
    if save_video:
        from pathlib import Path
        Path(save_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    bg = _background(W, H) if render else None
    scale = W / 960
    bw, bh = 56 * scale, 120 * scale
    palette = [(120, 160, 230), (140, 200, 140), (210, 160, 120), (170, 140, 210), (110, 190, 200)]

    n = int(total * fps)
    for f in range(n):
        t = f / fps
        dets = []
        for p in people:
            y = p.y_at(t)
            if y is None or not (0 <= y <= H):      # detections exist only while the person is in frame
                continue
            if p.switch_t is not None and not p.switched and t >= p.switch_t:
                p.switched = True
                p.track_id = next_track
                next_track += 1
                p.hidden_until = t + 2.0 / fps
            if t < p.hidden_until:
                continue
            cx, cy = p.x + rng.gauss(0, 1.2), y + rng.gauss(0, 1.2)
            dets.append((Detection(p.track_id, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), 0.9), p))

        frame = None
        if render:
            frame = bg.copy()
            for d, p in dets:
                x1, y1, x2, y2 = d.xyxy
                _draw_person(frame, (x1 + x2) / 2, (y1 + y2) / 2, bw, bh, palette[p.pid % len(palette)])
        engine.process(frame, [d for d, _ in dets], t)

        if render and (show or writer):
            vis = overlay.render(frame, engine, t, fps)
            if writer:
                writer.write(vis)
            if show:
                cv2.imshow("DoorSense AI - simulation", vis)
                if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF in (ord("q"), 27):
                    break
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    summary = engine.close(total)
    return SimResult(summary, exp_in, exp_out, exp_loiter, n)
