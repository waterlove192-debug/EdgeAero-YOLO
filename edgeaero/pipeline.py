# -*- coding: utf-8 -*-
"""Zero-copy ARM NEON NHWC ring-buffer preprocessing and seamless video streaming."""

import threading
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np


class FastLetterboxPool:
    """Bit-exact zero-copy NEON-SIMD letterbox preprocessor using pre-allocated NHWC ring buffers.

    Eliminates per-frame `copyMakeBorder` allocations and channel-reversing copies by resizing
    into a reusable BGR scratch buffer and writing RGB directly into the letterbox ROI via
    in-place `cv2.cvtColor(..., dst=roi)`.
    """

    def __init__(self, src_h: int = 1080, src_w: int = 1920, img_size: int = 640, pool_size: int = 4):
        self.src_h = src_h
        self.src_w = src_w
        self.img_size = img_size
        gain = min(img_size / src_h, img_size / src_w)
        self.nw = int(round(src_w * gain))
        self.nh = int(round(src_h * gain))
        dw = (img_size - self.nw) / 2.0
        dh = (img_size - self.nh) / 2.0
        self.top = int(round(dh - 0.1))
        self.left = int(round(dw - 0.1))
        self.pool = [np.full((1, img_size, img_size, 3), 114, dtype=np.uint8) for _ in range(pool_size)]
        self.tmp_bgr = np.empty((self.nh, self.nw, 3), dtype=np.uint8)
        self.idx = 0

    def process(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Resize + letterbox + BGR->RGB into the next pre-allocated NHWC uint8 tensor."""
        import cv2

        buf = self.pool[self.idx]
        self.idx = (self.idx + 1) % len(self.pool)
        cv2.resize(bgr_frame, (self.nw, self.nh), dst=self.tmp_bgr, interpolation=cv2.INTER_LINEAR)
        roi = buf[0, self.top : self.top + self.nh, self.left : self.left + self.nw]
        cv2.cvtColor(self.tmp_bgr, cv2.COLOR_BGR2RGB, dst=roi)
        return buf


def reference_letterbox_nhwc(bgr_frame: np.ndarray, img_size: int = 640) -> np.ndarray:
    """Standard OpenCV reference letterbox used for bit-exact equivalence verification."""
    import cv2

    h, w = bgr_frame.shape[:2]
    gain = min(img_size / h, img_size / w)
    nw, nh = int(round(w * gain)), int(round(h * gain))
    dw, dh = (img_size - nw) / 2.0, (img_size - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    resized = cv2.resize(bgr_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    bordered = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(bordered, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb[None, ...], dtype=np.uint8)


class SeamlessH264Stream:
    """Zero-stall, bounded-RSS seamless video reader with asynchronous standby pre-open."""

    def __init__(self, video_path: Union[str, Path], preopen_margin: int = 200):
        import cv2

        self.path = str(video_path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video stream: {self.path}")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.preopen_at = max(1, self.total_frames - preopen_margin) if self.total_frames > preopen_margin else -1
        self.standby: Optional[Tuple[object, bool, Optional[np.ndarray]]] = None
        self.count_in_clip = 0
        self.wraps = 0
        self._prep_thread: Optional[threading.Thread] = None

    def _prepare_standby(self):
        import cv2

        c = cv2.VideoCapture(self.path)
        ok, f0 = c.read()
        self.standby = (c, ok, f0)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        import cv2

        if self.preopen_at > 0 and self.count_in_clip == self.preopen_at and self.standby is None:
            self._prep_thread = threading.Thread(target=self._prepare_standby, daemon=True)
            self._prep_thread.start()

        ok, frm = self.cap.read()
        if ok:
            self.count_in_clip += 1
            return True, frm

        old = self.cap
        if self._prep_thread is not None:
            self._prep_thread.join(timeout=1.0)
        if self.standby is not None:
            self.cap, ok2, frm2 = self.standby
            self.standby = None
            self._prep_thread = None
            self.count_in_clip = 1
            self.wraps += 1
            old.release()
            return ok2, frm2

        old.release()
        self.cap = cv2.VideoCapture(self.path)
        self.count_in_clip = 1
        self.wraps += 1
        return self.cap.read()

    def release(self):
        if self._prep_thread is not None:
            self._prep_thread.join(timeout=1.0)
        if self.standby is not None:
            self.standby[0].release()
            self.standby = None
        self.cap.release()
