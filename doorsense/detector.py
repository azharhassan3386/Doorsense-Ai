"""YOLO26 person detection + BoT-SORT (ReID) tracking via Ultralytics."""
from __future__ import annotations

from pathlib import Path

from .engine import Detection

ROOT = Path(__file__).resolve().parent.parent


class YoloTracker:
    def __init__(self, model_cfg, tracker_cfg: str):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise SystemExit("ultralytics is not installed. Run: pip install -r requirements.txt") from e
        self.model = YOLO(model_cfg.weights)
        tracker_path = Path(tracker_cfg)
        if not tracker_path.exists():
            tracker_path = ROOT / tracker_cfg
        self.tracker = str(tracker_path)
        self.kw = dict(imgsz=model_cfg.imgsz, conf=model_cfg.conf, iou=model_cfg.iou, half=model_cfg.half,
                       classes=[0], persist=True, verbose=False)
        if model_cfg.device is not None:
            self.kw["device"] = model_cfg.device

    def __call__(self, frame) -> list[Detection]:
        res = self.model.track(frame, tracker=self.tracker, **self.kw)[0]
        boxes = res.boxes
        if boxes is None or boxes.id is None:
            return []
        ids = boxes.id.int().cpu().tolist()
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        return [Detection(int(i), tuple(float(v) for v in b), float(c)) for i, b, c in zip(ids, xyxy, conf)]
