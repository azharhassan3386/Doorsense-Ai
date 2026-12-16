#!/usr/bin/env python3
"""DoorSense AI - command line entry point.

Examples
    python main.py --source store.mp4 --show --save-video output/annotated.mp4
    python main.py --source rtsp://user:pass@192.168.1.20/stream1 --headless
    python main.py --calibrate --source store.mp4         # draw lines/zone by clicking
    python main.py --simulate --show                      # no camera/model needed
    python main.py --report                               # HTML report for today
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

from doorsense.config import load_config


def parse_args():
    p = argparse.ArgumentParser(description="DoorSense AI - footfall and dwell-time analytics")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", help="webcam index, video file or rtsp:// URL (overrides config)")
    p.add_argument("--weights", help="YOLO weights, e.g. yolo26s.pt")
    p.add_argument("--out", help="output directory (overrides config)")
    p.add_argument("--save-video", help="write the annotated video here")
    p.add_argument("--show", action="store_true", help="show a live window")
    p.add_argument("--headless", action="store_true", help="no window (servers, RTSP boxes)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = unlimited)")
    p.add_argument("--start-time", help='wall-clock start of a video file, e.g. "2026-10-16 09:00:00"')
    p.add_argument("--capacity", type=int, help="max occupancy before an alert fires")
    p.add_argument("--blur", action="store_true", help="blur head area in saved snapshots")
    p.add_argument("--calibrate", action="store_true", help="click to draw gate lines and door zone")
    p.add_argument("--simulate", action="store_true", help="run the synthetic scene (no camera, no model)")
    p.add_argument("--report", nargs="?", const="today", metavar="YYYY-MM-DD", help="generate the HTML report")
    return p.parse_args()


def build_cfg(args):
    over: dict = {}
    if args.source is not None:
        over["source"] = int(args.source) if args.source.isdigit() else args.source
    if args.weights:
        over.setdefault("model", {})["weights"] = args.weights
    if args.out:
        over.setdefault("output", {})["dir"] = args.out
    if args.save_video:
        over.setdefault("output", {})["save_video"] = args.save_video
    if args.capacity is not None:
        over.setdefault("occupancy", {})["max_capacity"] = args.capacity
    if args.blur:
        over.setdefault("privacy", {})["blur_snapshots"] = True
    if args.show:
        over.setdefault("display", {})["show"] = True
    if args.headless:
        over.setdefault("display", {})["show"] = False
    return load_config(args.config, over)


def run_live(cfg, args):
    import cv2
    from doorsense.detector import YoloTracker
    from doorsense.engine import DoorSenseEngine
    from doorsense.overlay import Overlay
    from doorsense.source import FrameSource

    source = FrameSource(cfg.source)
    detector = YoloTracker(cfg.model, cfg.tracker.config)
    overlay = Overlay(cfg)
    wall_start = datetime.strptime(args.start_time, "%Y-%m-%d %H:%M:%S") if args.start_time else datetime.now()
    engine, writer = None, None
    show = bool(cfg.display.show)
    fps_ema, last, paused = 0.0, time.perf_counter(), False
    every = max(1, int(cfg.process_every_n))
    t = 0.0
    print("DoorSense AI running. Keys: q quit | h heatmap | z zone | r reset counts | s screenshot | p pause")

    try:
        for frame, t, idx in source:
            if engine is None:
                h, w = frame.shape[:2]
                engine = DoorSenseEngine(cfg, (w, h), wall_start)
                if cfg.output.save_video:
                    Path(cfg.output.save_video).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(cfg.output.save_video, cv2.VideoWriter_fourcc(*"mp4v"), source.fps, (w, h))
            if args.max_frames and idx >= args.max_frames:
                break
            if idx % every:
                continue

            engine.process(frame, detector(frame), t)

            now = time.perf_counter()
            fps_ema = 0.9 * fps_ema + 0.1 / max(now - last, 1e-6) if fps_ema else 1 / max(now - last, 1e-6)
            last = now

            if show or writer:
                vis = overlay.render(frame, engine, t, fps_ema)
                if writer:
                    writer.write(vis)
                if show:
                    cv2.imshow("DoorSense AI", vis)
                    key = cv2.waitKey(1) & 0xFF
                    while paused and key != ord("p"):
                        key = cv2.waitKey(50) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    elif key == ord("h"):
                        overlay.show_heat = not overlay.show_heat
                    elif key == ord("z"):
                        overlay.show_zone = not overlay.show_zone
                    elif key == ord("r"):
                        engine.reset_counts()
                    elif key == ord("p"):
                        paused = True
                    elif key == ord("s"):
                        p = Path(cfg.output.dir) / f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                        cv2.imwrite(str(p), vis)
                        print("saved", p)
            elif idx % 300 == 0:
                s = engine.stats()
                print(f"[{engine.wall(t):%H:%M:%S}] IN {s['in']}  OUT {s['out']}  inside {s['occupancy']}  avg dwell {s['avg_dwell_s']}s  ({fps_ema:.1f} fps)")
    except KeyboardInterrupt:
        print("\nStopping ...")
    finally:
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        if engine is not None:
            summary = engine.close(t)
            print("\n=== Summary ===")
            for k, v in summary.items():
                print(f"{k:>16}: {v}")
            print(f"\nResults in: {Path(cfg.output.dir).resolve()}")
            print("Dashboard : streamlit run dashboard.py")


def main():
    args = parse_args()
    cfg = build_cfg(args)

    if args.report:
        from doorsense.report import generate_report
        print("Report written to", generate_report(cfg.output.dir, None if args.report == "today" else args.report))
        return
    if args.calibrate:
        from doorsense.calibrate import run_calibration
        run_calibration(cfg.source, args.config)
        return
    if args.simulate:
        from doorsense.simulate import run_simulation
        cfg2 = load_config(args.config, {"output": {"dir": args.out or "output/simulation"},
                                         "dwell": {"loiter_alert_s": 5}, "occupancy": {"max_capacity": 3}})
        res = run_simulation(cfg2, show=bool(args.show), save_video=args.save_video)
        print(f"Simulation: IN {res.summary['in']} (expected {res.expected_in}), OUT {res.summary['out']} (expected {res.expected_out})")
        print({k: v for k, v in res.summary.items()})
        return
    run_live(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
