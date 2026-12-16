"""Click-to-calibrate: draw gate line A, gate line B and the door zone on a real frame, then save to config."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from .config import load_config
from .source import FrameSource

HELP = [
    "Click 2 points: gate line A (outer)",
    "Click 2 points: gate line B (inner)",
    "Click zone corners (3+), then press ENTER",
    "ENTER done  |  I flip IN direction  |  U undo  |  R reset  |  S save  |  Q quit",
]


def write_geometry_block(path: str | Path, geom: dict) -> None:
    """Replace (or append) the `geometry:` block in config.yaml, keeping comments elsewhere intact."""
    def pts(p):
        return "[" + ", ".join(f"[{x:.4f}, {y:.4f}]" for x, y in p) + "]"
    block = (
        "geometry:\n"
        f"  anchor: {geom['anchor']}\n"
        f"  line_a: {pts(geom['line_a'])}\n"
        f"  line_b: {pts(geom['line_b'])}\n"
        f"  a_to_b: {geom['a_to_b']}\n"
        f"  zone: {pts(geom['zone'])}\n"
    )
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    pattern = re.compile(r"^geometry:\n(?:[ \t]+.*\n|\s*#.*\n|\n)*", re.MULTILINE)
    if pattern.search(text):
        new = pattern.sub(lambda m: block + ("\n" if m.group(0).endswith("\n\n") else ""), text, count=1)
    else:
        new = text + ("\n" if text and not text.endswith("\n") else "") + block
    if path.exists():
        path.with_suffix(path.suffix + ".bak").write_text(text, encoding="utf-8")
    path.write_text(new, encoding="utf-8")


def run_calibration(source, config_path: str = "config.yaml") -> None:
    frame = FrameSource(source).first_frame()
    h, w = frame.shape[:2]
    cfg = load_config(config_path)
    state = {"a": [], "b": [], "zone": [], "zone_done": False, "a_to_b": cfg.geometry.a_to_b.upper(), "msg": ""}

    def on_mouse(event, x, y, flags, _):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(state["a"]) < 2:
            state["a"].append((x, y))
        elif len(state["b"]) < 2:
            state["b"].append((x, y))
        elif not state["zone_done"]:
            state["zone"].append((x, y))

    def draw():
        img = frame.copy()
        if len(state["zone"]) >= 2:
            cv2.polylines(img, [np.array(state["zone"], np.int32)], state["zone_done"], (255, 200, 0), 2, cv2.LINE_AA)
        for p in state["zone"]:
            cv2.circle(img, p, 4, (255, 200, 0), -1)
        for key, color, name in (("a", (0, 215, 255), "A"), ("b", (255, 0, 200), "B")):
            for p in state[key]:
                cv2.circle(img, p, 5, color, -1)
            if len(state[key]) == 2:
                cv2.line(img, state[key][0], state[key][1], color, 2, cv2.LINE_AA)
                cv2.putText(img, name, (state[key][1][0] + 8, state[key][1][1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if len(state["a"]) == 2 and len(state["b"]) == 2:
            ma = np.mean(state["a"], axis=0)
            mb = np.mean(state["b"], axis=0)
            s, e = (ma, mb) if state["a_to_b"] == "IN" else (mb, ma)
            cv2.arrowedLine(img, tuple(int(v) for v in s), tuple(int(v) for v in e), (80, 200, 80), 3, cv2.LINE_AA, tipLength=0.2)
            cv2.putText(img, "IN", (int(e[0]) + 10, int(e[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 200, 80), 2)
        step = 0 if len(state["a"]) < 2 else 1 if len(state["b"]) < 2 else 2 if not state["zone_done"] else 3
        cv2.rectangle(img, (0, 0), (w, 58), (20, 20, 20), -1)
        cv2.putText(img, HELP[step], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, HELP[3] + ("   " + state["msg"] if state["msg"] else ""), (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
        return img

    win = "DoorSense calibration"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        cv2.imshow(win, draw())
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if k in (13, 10) and len(state["zone"]) >= 3:
            state["zone_done"] = True
        elif k == ord("i"):
            state["a_to_b"] = "OUT" if state["a_to_b"] == "IN" else "IN"
        elif k == ord("r"):
            state.update(a=[], b=[], zone=[], zone_done=False, msg="")
        elif k == ord("u"):
            if state["zone"]:
                state["zone"].pop()
                state["zone_done"] = False
            elif state["b"]:
                state["b"].pop()
            elif state["a"]:
                state["a"].pop()
        elif k == ord("s"):
            if len(state["a"]) == 2 and len(state["b"]) == 2 and len(state["zone"]) >= 3:
                norm = lambda pts: [(x / w, y / h) for x, y in pts]
                write_geometry_block(config_path, {
                    "anchor": cfg.geometry.anchor, "line_a": norm(state["a"]), "line_b": norm(state["b"]),
                    "a_to_b": state["a_to_b"], "zone": norm(state["zone"])})
                print(f"Saved geometry to {config_path} (backup: {config_path}.bak)")
                break
            state["msg"] = "<- finish A, B and the zone first"
    cv2.destroyAllWindows()
