"""Dwell heatmap: accumulates person-seconds on a coarse grid."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class Heatmap:
    def __init__(self, width: int, height: int, scale: int = 4):
        self.w, self.h, self.scale = width, height, scale
        self.acc = np.zeros((max(1, height // scale), max(1, width // scale)), dtype=np.float32)

    def add(self, x: float, y: float, weight: float = 1.0) -> None:
        ix, iy = int(x / self.scale), int(y / self.scale)
        if 0 <= iy < self.acc.shape[0] and 0 <= ix < self.acc.shape[1]:
            self.acc[iy, ix] += weight

    def render(self, background: np.ndarray | None = None, alpha: float = 0.55) -> np.ndarray:
        import cv2
        blur = cv2.GaussianBlur(self.acc, (0, 0), sigmaX=3)
        peak = float(blur.max())
        norm = (blur / peak * 255).astype(np.uint8) if peak > 0 else np.zeros_like(blur, dtype=np.uint8)
        color = cv2.applyColorMap(cv2.resize(norm, (self.w, self.h), interpolation=cv2.INTER_CUBIC), cv2.COLORMAP_JET)
        if background is None:
            return color
        mask = cv2.resize(norm, (self.w, self.h)) > 12
        out = background.copy()
        blended = cv2.addWeighted(background, 1 - alpha, color, alpha, 0)
        out[mask] = blended[mask]
        return out

    def save(self, out_dir: str | Path, background: np.ndarray | None = None) -> Path:
        import cv2
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "heatmap.npy", self.acc)
        path = out_dir / "heatmap.jpg"
        cv2.imwrite(str(path), self.render(background))
        return path

    def load(self, out_dir: str | Path) -> bool:
        p = Path(out_dir) / "heatmap.npy"
        if p.exists():
            arr = np.load(p)
            if arr.shape == self.acc.shape:
                self.acc = arr.astype(np.float32)
                return True
        return False
