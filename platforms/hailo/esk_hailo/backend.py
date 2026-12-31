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

import math
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from esk_core import BackendClosedError, SourceLost, StreamConfig

from .letterbox import LetterboxCanvas, letterbox

RTSP_STIMEOUT_US = 5_000_000
RTSP_TIMEOUT_MS = 5000
DEFAULT_QUEUE_TIMEOUT_S = RTSP_TIMEOUT_MS / 1000.0

_IDLE = object()
_UNMODIFIED = object()


class OpenQueueTimeoutError(TimeoutError):
    """Timed out waiting for a conflicting ``OPENCV_FFMPEG_CAPTURE_OPTIONS`` value."""


class OpenCancelledError(RuntimeError):
    """Open was cancelled before or while waiting to construct ``VideoCapture``."""


class _FfmpegEnvGuard:
    """Process-wide shared-same-value guard for ``OPENCV_FFMPEG_CAPTURE_OPTIONS``.

    Streams asking for the identical options string (the common case where all
    RTSP cameras use ``rtsp_transport;tcp|stimeout;5000000``) enter
    ``cv2.VideoCapture`` concurrently with zero serial queuing. Only callers
    requesting a *different* value (e.g. mixed TCP/UDP or an uncontaminated
    non-RTSP open) wait, bounded by ``timeout_s`` and ``cancel_event``. The
    last holder restores the process's original environment value.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._active = 0
        self._current: Any = _IDLE
        self._saved_env: str | None = None
        self._has_saved = False

    @contextmanager
    def hold(
        self,
        desired: Any,
        *,
        timeout_s: float | None = DEFAULT_QUEUE_TIMEOUT_S,
        cancel_event: threading.Event | None = None,
    ):
        deadline = None if timeout_s is None else (time.monotonic() + timeout_s)
        with self._cond:
            while self._active > 0 and self._current != desired:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise OpenQueueTimeoutError(
                            "timed out waiting for conflicting ffmpeg capture options"
                        )
                    wait_s = min(remaining, 0.02)
                else:
                    wait_s = 0.02
                if cancel_event is not None and cancel_event.is_set():
                    raise OpenCancelledError("stream open cancelled while waiting for ffmpeg env")
                self._cond.wait(timeout=wait_s)
            if deadline is not None and time.monotonic() >= deadline:
                raise OpenQueueTimeoutError(
                    "timed out waiting for conflicting ffmpeg capture options"
                )
            if cancel_event is not None and cancel_event.is_set():
                raise OpenCancelledError("stream open cancelled")
            if self._active == 0:
                self._saved_env = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
                self._has_saved = True
                self._current = desired
                if desired is not _UNMODIFIED:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = desired
            self._active += 1
        try:
            yield
        finally:
            with self._cond:
                self._active -= 1
                if self._active == 0:
                    if self._has_saved:
                        if self._saved_env is None:
                            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                        else:
                            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = self._saved_env
                    self._current = _IDLE
                    self._saved_env = None
                    self._has_saved = False
                    self._cond.notify_all()


_FFMPEG_ENV_GUARD = _FfmpegEnvGuard()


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
        self._tls = threading.local()
        self._closed = False

    def open(
        self,
        config: StreamConfig,
        *,
        cancel_event: threading.Event | None = None,
        queue_timeout_s: float | None = DEFAULT_QUEUE_TIMEOUT_S,
    ) -> Any:
        if cancel_event is not None and cancel_event.is_set():
            raise OpenCancelledError("stream open cancelled")
        deadline = (
            None if queue_timeout_s is None else (time.monotonic() + queue_timeout_s)
        )

        if config.source.startswith("rtsp://"):
            # Note on OpenCV FFmpeg native serialization:
            # Default OpenCV 4.11 builds (without OPENCV_FFMPEG_IS_THREAD_SAFE)
            # serialize avformat_open_input() inside a global native mutex.
            # _FFMPEG_ENV_GUARD removes Python-level queuing for identical RTSP
            # options, while per-capture CAP_PROP_OPEN_TIMEOUT_MSEC is trimmed
            # to the caller's remaining budget so dynamic add_stream fails fast
            # rather than hanging for a full 5 s per queued stream.
            desired: Any = (
                f"rtsp_transport;{config.rtsp_transport}|stimeout;{RTSP_STIMEOUT_US}"
            )
            with _FFMPEG_ENV_GUARD.hold(
                desired, timeout_s=queue_timeout_s, cancel_event=cancel_event
            ):
                if cancel_event is not None and cancel_event.is_set():
                    raise OpenCancelledError("stream open cancelled")
                open_ms = RTSP_TIMEOUT_MS
                if deadline is not None:
                    rem_s = deadline - time.monotonic()
                    if rem_s <= 0:
                        raise OpenQueueTimeoutError(
                            "open budget expired before connecting"
                        )
                    open_ms = max(100, min(RTSP_TIMEOUT_MS, math.ceil(rem_s * 1000)))
                params: list[int] = []
                if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                    params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_ms])
                if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                    params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, RTSP_TIMEOUT_MS])
                capture = (
                    cv2.VideoCapture(config.source, cv2.CAP_FFMPEG, params)
                    if params
                    else cv2.VideoCapture(config.source, cv2.CAP_FFMPEG)
                )
        else:
            with _FFMPEG_ENV_GUARD.hold(
                _UNMODIFIED, timeout_s=queue_timeout_s, cancel_event=cancel_event
            ):
                if cancel_event is not None and cancel_event.is_set():
                    raise OpenCancelledError("stream open cancelled")
                capture = cv2.VideoCapture(config.source, cv2.CAP_FFMPEG)

        if cancel_event is not None and cancel_event.is_set():
            capture.release()
            raise OpenCancelledError("stream open cancelled")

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
                raise BackendClosedError("Hailo model is closed")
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
