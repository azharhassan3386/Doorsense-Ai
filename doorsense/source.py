"""Frame source: webcam, video file or RTSP stream (with automatic reconnect)."""
from __future__ import annotations

import time
from typing import Iterator

import cv2


def _is_stream(src) -> bool:
    return isinstance(src, int) or str(src).startswith(("rtsp://", "rtmp://", "http://", "https://"))


class FrameSource:
    """Yields (frame, stream_time_seconds, frame_index).

    For video files the stream time is frame_index / fps, so dwell times are correct no matter
    how fast the model runs. For live sources it is wall-clock time since the start.
    """

    def __init__(self, source, reconnect: bool = True, max_reconnects: int = 0):
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        self.source = source
        self.live = _is_stream(source)
        self.reconnect = reconnect and self.live
        self.max_reconnects = max_reconnects      # 0 = retry forever
        self.cap = None
        self.fps = 25.0

    def _open(self) -> bool:
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            return False
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1 else 25.0
        return True

    def __iter__(self) -> Iterator[tuple]:
        if not self._open():
            raise SystemExit(f"Cannot open source: {self.source!r}")
        t0 = time.monotonic()
        idx = 0
        retries = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                if not self.reconnect:
                    break
                retries += 1
                if self.max_reconnects and retries > self.max_reconnects:
                    break
                print(f"[source] stream lost, reconnecting (attempt {retries}) ...")
                self.cap.release()
                time.sleep(min(2 * retries, 10))
                if not self._open():
                    continue
                continue
            retries = 0
            t = (time.monotonic() - t0) if self.live else idx / self.fps
            yield frame, t, idx
            idx += 1
        self.cap.release()

    def first_frame(self):
        if not self._open():
            raise SystemExit(f"Cannot open source: {self.source!r}")
        ok, frame = self.cap.read()
        self.cap.release()
        if not ok:
            raise SystemExit("Could not read a frame from the source.")
        return frame
