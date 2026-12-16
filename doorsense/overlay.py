"""Drawing: gate lines, door zone, tracks, trails, HUD."""
from __future__ import annotations

import cv2
import numpy as np

YELLOW, MAGENTA, CYAN = (0, 215, 255), (255, 0, 200), (255, 200, 0)
GREEN, ORANGE, RED, WHITE = (80, 200, 80), (0, 140, 255), (60, 60, 230), (245, 245, 245)


def _fmt_s(sec: float) -> str:
    return f"{sec:.1f}s" if sec < 60 else f"{int(sec // 60)}m{int(sec % 60):02d}s"


class Overlay:
    def __init__(self, cfg):
        self.cfg = cfg
        self.show_heat = False
        self.show_zone = bool(cfg.display.draw_zone)

    def render(self, frame, engine, t: float, fps: float = 0.0):
        out = frame.copy()
        if self.show_heat:
            out = engine.heat.render(out)
        if self.show_zone:
            self._zone(out, engine)
        self._lines(out, engine)
        self._tracks(out, engine, t)
        self._hud(out, engine, t, fps)
        self._banners(out, engine, t)
        return out

    # ---------------------------------------------------------------- parts
    def _zone(self, img, e):
        pts = np.array(e.zone, np.int32)
        layer = img.copy()
        cv2.fillPoly(layer, [pts], CYAN)
        cv2.addWeighted(layer, 0.14, img, 0.86, 0, img)
        cv2.polylines(img, [pts], True, CYAN, 1, cv2.LINE_AA)

    def _lines(self, img, e):
        for name, line, color in (("A", e.line_a, YELLOW), ("B", e.line_b, MAGENTA)):
            a, b = tuple(int(v) for v in line.a), tuple(int(v) for v in line.b)
            cv2.line(img, a, b, color, 2, cv2.LINE_AA)
            cv2.putText(img, name, (b[0] + 8, b[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        # arrow shows the IN direction
        ma, mb = e.line_a.mid, e.line_b.mid
        start, end = (ma, mb) if e.gate.a_to_b == "IN" else (mb, ma)
        cv2.arrowedLine(img, tuple(int(v) for v in start), tuple(int(v) for v in end), GREEN, 2, cv2.LINE_AA, tipLength=0.25)
        cv2.putText(img, "IN", (int(end[0]) + 8, int(end[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2, cv2.LINE_AA)

    def _tracks(self, img, e, t):
        dwell = e.dwell.current(t)
        for vid, d in e.current.items():
            x1, y1, x2, y2 = (int(v) for v in d.xyxy)
            in_zone = vid in e.inside_now
            color = ORANGE if in_zone else GREEN
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"V{vid}" + (f"  {_fmt_s(dwell[vid])}" if in_zone and vid in dwell else "")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 8, y1), color, -1)
            cv2.putText(img, label, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1, cv2.LINE_AA)
            cx, cy = e.anchor_point(d)
            cv2.circle(img, (int(cx), int(cy)), 4, color, -1)
            if self.cfg.display.draw_trails:
                tr = e.trails.get(vid)
                if tr and len(tr) > 1:
                    cv2.polylines(img, [np.array(tr, np.int32)], False, color, 1, cv2.LINE_AA)

    def _hud(self, img, e, t, fps):
        s = e.stats()
        over = e.alerts.max_capacity and s["occupancy"] > e.alerts.max_capacity
        rows = [
            ("IN", str(s["in"]), GREEN),
            ("OUT", str(s["out"]), ORANGE),
            ("INSIDE", str(s["occupancy"]) + (f"/{e.alerts.max_capacity}" if e.alerts.max_capacity else ""), RED if over else WHITE),
            ("AT DOOR", str(s["in_zone_now"]), CYAN),
            ("AVG DWELL", _fmt_s(s["avg_dwell_s"]), WHITE),
            ("MAX DWELL", _fmt_s(s["max_dwell_s"]), WHITE),
            ("PEAK", str(s["peak_occupancy"]), WHITE),
        ]
        pw, rh = 230, 26
        layer = img.copy()
        cv2.rectangle(layer, (8, 8), (8 + pw, 8 + rh * len(rows) + 36), (18, 18, 18), -1)
        cv2.addWeighted(layer, 0.72, img, 0.28, 0, img)
        cv2.putText(img, f"DoorSense AI   {fps:4.1f} fps", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
        for i, (k, v, c) in enumerate(rows):
            y = 36 + rh * (i + 1) - 6
            cv2.putText(img, k, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
            cv2.putText(img, v, (130, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, c, 2, cv2.LINE_AA)
        stamp = e.wall(t).strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(img, stamp, (img.shape[1] - 230, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)

    def _banners(self, img, e, t):
        h, w = img.shape[:2]
        if e.last_crossing and t - e.last_crossing[1] < 1.0:
            d = e.last_crossing[0]
            txt, col = f"{d} +1", (GREEN if d == "IN" else ORANGE)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
            cv2.putText(img, txt, ((w - tw) // 2, 60 + th), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 3, cv2.LINE_AA)
        if e.recent_alert and t - e.recent_alert[1] < 6.0:
            msg = "ALERT: " + e.recent_alert[0].message
            cv2.rectangle(img, (0, h - 34), (w, h), (30, 30, 190), -1)
            cv2.putText(img, msg, (12, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)
