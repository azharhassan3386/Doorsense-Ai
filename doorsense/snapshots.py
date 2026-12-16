"""Audit snapshots: one annotated JPEG per counted crossing."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2

COLORS = {"IN": (80, 200, 80), "OUT": (60, 140, 255)}


class SnapshotWriter:
    def __init__(self, out_dir: str | Path, blur: bool = False, quality: int = 90):
        self.root = Path(out_dir)
        self.blur = blur
        self.quality = int(quality)

    def save(self, frame, box, visitor_id: int, direction: str, when: datetime, others=()) -> str:
        """Returns the path relative to the output dir ('' if there is no frame)."""
        if frame is None:
            return ""
        img = frame.copy()
        if self.blur:
            for b in (box, *others):
                self._blur_head(img, b)
        x1, y1, x2, y2 = (int(v) for v in box)
        color = COLORS.get(direction, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        label = f"{direction}  V{visitor_id:06d}"
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (20, 20, 20), -1)
        cv2.putText(img, f"{label}   {when.strftime('%Y-%m-%d %H:%M:%S')}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        rel = Path("snapshots") / direction / when.strftime("%Y%m%d") / f"{when.strftime('%H%M%S')}_{when.microsecond // 1000:03d}_V{visitor_id:06d}.jpg"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return rel.as_posix()

    @staticmethod
    def _blur_head(img, box) -> None:
        x1, y1, x2, y2 = (int(v) for v in box)
        h = img.shape[0]
        w = img.shape[1]
        y2 = y1 + max(8, int((y2 - y1) * 0.35))
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        roi = img[y1:y2, x1:x2]
        k = max(7, (min(roi.shape[:2]) // 2) | 1)
        img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
