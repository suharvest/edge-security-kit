"""The Hailo half of :class:`esk_core.streams.StreamBackend`.

The Pi 5 has no H.264 decoder — VideoCore VII is HEVC-only — so decode is
ffmpeg on the CPU through OpenCV, and ``decode_primary`` is ``sw`` here rather
than being a fallback. That makes the per-stream CPU cost the thing that runs
out first on this board: the top-level README's figure of 8.7-13.0% of one core
buys decode as well as inference, and it is per stream.

A failed ``capture.read()`` is a lost source (unlike the GStreamer backends,
OpenCV has no "not yet" answer), so it raises rather than returning None.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from esk_core import SourceLost, StreamConfig

from .letterbox import LetterboxCanvas, letterbox

RTSP_STIMEOUT_US = 5_000_000
RTSP_TIMEOUT_MS = 5000


@dataclass
class FrameBundle:
    """One decoded frame plus the letterbox transform used to reach the model."""

    frame: np.ndarray
    canvas: np.ndarray
    transform: Any


class HailoBackend:
    """One HEF / VDevice, several streams, serialized by the lock.

    A second VDevice is not a cheap thing to hold on this part, and the teardown
    order matters (see the infer-wrapper teardown fix in the README). One device
    for the process keeps both problems to one instance.
    """

    class_name = "person"

    def __init__(self, cfg: Any, model: Any) -> None:
        self.cfg = cfg
        self.model = model
        self.lock = threading.Lock()
        self._open_lock = threading.Lock()
        self._tls = threading.local()
        self._closed = False

    def open(self, config: StreamConfig) -> Any:
        if config.source.startswith("rtsp://"):
            params: list[int] = []
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, RTSP_TIMEOUT_MS])
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, RTSP_TIMEOUT_MS])
            options = (
                f"rtsp_transport;{config.rtsp_transport}|stimeout;{RTSP_STIMEOUT_US}"
            )
            with self._open_lock:
                prev = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options
                try:
                    capture = (
                        cv2.VideoCapture(config.source, cv2.CAP_FFMPEG, params)
                        if params
                        else cv2.VideoCapture(config.source, cv2.CAP_FFMPEG)
                    )
                finally:
                    if prev is None:
                        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                    else:
                        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = prev
        else:
            capture = cv2.VideoCapture(config.source, cv2.CAP_FFMPEG)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"could not open {config.source}")
        return capture

    def read(self, source: Any) -> Any | None:
        ok, frame = source.read()
        if not ok or frame is None:
            # OpenCV has no "no frame yet" answer: a false here is the stream
            # having ended or dropped, which is a reopen.
            raise SourceLost("capture.read() returned no frame")
        size = int(self.model.input_size)
        if getattr(self.model, "opt_reuse_canvas", False):
            # Per-thread reusable canvas: each StreamWorker runs read() ->
            # detect() sequentially on its own thread, so thread-local storage
            # avoids cross-stream overwrite without contending on self.lock.
            canvas_obj = getattr(self._tls, "canvas", None)
            if canvas_obj is None or canvas_obj.dst_w != size or canvas_obj.dst_h != size:
                canvas_obj = LetterboxCanvas(size, size)
                self._tls.canvas = canvas_obj
            canvas, transform = canvas_obj.convert(frame)
        else:
            padded, transform = letterbox(frame, size, size)
            canvas = np.ascontiguousarray(padded[:, :, ::-1])
        return FrameBundle(frame=frame, canvas=canvas, transform=transform)

    def close(self, source: Any) -> None:
        source.release()

    def decode_path(self, source: Any) -> str:
        # There is no hardware H.264 decoder on this board to fall back from.
        return "sw"

    def frame_of(self, bundle: Any) -> Any:
        return bundle.frame

    def detect(self, bundle: Any, conf_threshold: float) -> tuple[list, float, int, int]:
        with self.lock:
            if self._closed:
                raise RuntimeError("Hailo model is closed")
            detections = self.model.detect(
                bundle.canvas, bundle.transform, conf_threshold=conf_threshold
            )
            inference_ms = self.model.last_inference_ms
        height, width = bundle.frame.shape[:2]
        return detections, inference_ms, width, height

    def close_model(self) -> None:
        """Close the shared Hailo model under the inference lock (idempotent).

        Holding ``self.lock`` guarantees any in-flight ``configured.run()`` has
        returned before ``configured.shutdown()`` and ``vdevice.release()`` run,
        preventing a native C++ use-after-free if a worker thread outlived
        ``join(timeout)``.
        """
        with self.lock:
            if self._closed:
                return
            self._closed = True
            close = getattr(self.model, "close", None)
            if callable(close):
                close()
