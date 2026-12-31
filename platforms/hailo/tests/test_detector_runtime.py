"""Hardware-free runtime regression suite for ``esk_hailo``.

Exercises the real ``Detector``, ``HailoBackend``, ``preview`` HTTP server, and
``esk_core`` supervisor/workers together with fake HailoRT, OpenCV capture, and
MQTT doubles — zero Hailo hardware and zero real RTSP streams required.

What this catches that static wiring tests miss:
* instance attributes shadowing class/base methods (e.g. ``self.decode_path``);
* ``start_preview_server`` handler binding bugs (missing ``lookup``/``stream_ids``
  or un-wrapped callables binding ``self``);
* preview HTTP routes, CORS headers, 404 handling and XSS escaping;
* multi-stream concurrency: serialized NPU inference, per-thread ``LetterboxCanvas``
  isolation, ``open()`` env-var restoration and timeout flags;
* locked ``close_model()`` teardown, offline status publish wait, socket release;
* full MQTT schema conformance and ``--annotate`` output.
"""

from __future__ import annotations

import http.client
import inspect
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import jsonschema
import numpy as np
import pytest

from esk_core import BackendClosedError
from esk_hailo import backend as backend_mod
from esk_hailo import detector as detector_mod
from esk_hailo.config import Config
from esk_hailo.hailo_yolo import Detection
from esk_hailo.letterbox import frame_norm_to_pixels

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT.parents[1] / "contracts" / "mqtt-detection.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------- doubles


class FakePublishInfo:
    def __init__(self, record: dict[str, Any], *, published: bool = True) -> None:
        self.record = record
        self._published = published
        self.wait_calls: list[float | None] = []

    def wait_for_publish(self, timeout: float | None = None) -> None:
        self.wait_calls.append(timeout)
        self.record["waited_timeout"] = timeout

    def is_published(self) -> bool:
        return self._published


class FakeMqttClient:
    """In-memory paho.mqtt.client.Client double."""

    def __init__(self, client_id: str = "") -> None:
        self.client_id = client_id
        self.will: dict[str, Any] | None = None
        self.subscriptions: list[tuple[str, int]] = []
        self.published: list[dict[str, Any]] = []
        self.connected = False
        self.disconnected = False
        self.disconnected_after_wait = False
        self.loop_started = False
        self.loop_stopped = False
        self.loop_stopped_after_wait = False
        self.confirm_publish = True
        self.connect_error: Exception | None = None
        self.offline_publish_error: Exception | None = None
        self.on_connect = None
        self.on_message = None
        self._lock = threading.Lock()

    def username_pw_set(self, username: str, password: str | None = None) -> None:
        self.auth = (username, password)

    def will_set(self, topic: str, payload: str, qos: int = 0, retain: bool = False) -> None:
        self.will = {
            "topic": topic,
            "payload": json.loads(payload),
            "qos": qos,
            "retain": retain,
        }

    def connect(self, host: str, port: int, keepalive: int = 60) -> int:
        if self.connect_error is not None:
            raise self.connect_error
        self.connected = True
        self.host = host
        self.port = port
        return 0

    def loop_start(self) -> None:
        self.loop_started = True
        if callable(self.on_connect):
            self.on_connect(self, None, {}, 0)

    def loop_stop(self) -> None:
        with self._lock:
            self.loop_stopped = True
            offline_msgs = [
                m for m in self.published
                if m["topic"].endswith("/status")
                and isinstance(m["payload"], bytes | str)
                and json.loads(m["payload"]).get("online") is False
            ]
            if offline_msgs and offline_msgs[-1].get("waited_timeout") is not None:
                self.loop_stopped_after_wait = True

    def disconnect(self) -> None:
        with self._lock:
            self.disconnected = True
            offline_msgs = [
                m for m in self.published
                if m["topic"].endswith("/status")
                and isinstance(m["payload"], bytes | str)
                and json.loads(m["payload"]).get("online") is False
            ]
            if offline_msgs and offline_msgs[-1].get("waited_timeout") is not None:
                self.disconnected_after_wait = True

    def subscribe(self, topic: str, qos: int = 0) -> tuple[int, int]:
        with self._lock:
            self.subscriptions.append((topic, qos))
        return (0, len(self.subscriptions))

    def publish(self, topic: str, payload: Any, qos: int = 0, retain: bool = False) -> FakePublishInfo:
        if (
            self.offline_publish_error is not None
            and topic.endswith("/status")
            and isinstance(payload, str)
            and json.loads(payload).get("online") is False
        ):
            raise self.offline_publish_error
        record = {
            "topic": topic,
            "payload": payload,
            "qos": qos,
            "retain": retain,
            "waited_timeout": None,
        }
        with self._lock:
            self.published.append(record)
        return FakePublishInfo(record, published=self.confirm_publish)

    def deliver(self, topic: str, payload: dict[str, Any]) -> None:
        @dataclass
        class Msg:
            topic: str
            payload: bytes

        assert callable(self.on_message)
        self.on_message(self, None, Msg(topic=topic, payload=json.dumps(payload).encode("utf-8")))

    def json_messages(self, suffix: str | None = None) -> list[tuple[str, dict[str, Any]]]:
        with self._lock:
            items = list(self.published)
        out: list[tuple[str, dict[str, Any]]] = []
        for item in items:
            if suffix and not item["topic"].endswith(suffix):
                continue
            if isinstance(item["payload"], str):
                out.append((item["topic"], json.loads(item["payload"])))
        return out


class FakeHailoModel:
    """Fake HailoPersonDetector enforcing non-reentrant inference and canvas invariants."""

    def __init__(
        self,
        hef_path: str,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        timeout_ms: int = 5000,
        opt_reuse_canvas: bool = True,
    ) -> None:
        self.hef_path = hef_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = int(input_size)
        self.timeout_ms = int(timeout_ms)
        self.backend = "hailort-4.21.0-hailo8"
        self.optimizations = "abc" if opt_reuse_canvas else "ab"
        self.opt_uint8_output = True
        self.opt_reuse_bindings = True
        self.opt_reuse_canvas = opt_reuse_canvas
        self.last_inference_ms = 6.5

        self._busy_lock = threading.Lock()
        self.reentry_detected = False
        self.closed = False
        self.close_count = 0
        self.close_held_backend_lock = False
        self.backend_lock_ref: threading.Lock | None = None
        self.calls: list[dict[str, Any]] = []
        self._calls_lock = threading.Lock()

    def detect(
        self,
        rgb_canvas: np.ndarray,
        tf: Any,
        conf_threshold: float | None = None,
    ) -> list[Detection]:
        if not self._busy_lock.acquire(blocking=False):
            self.reentry_detected = True
            raise AssertionError("concurrent re-entry into HailoPersonDetector.detect()")
        try:
            assert rgb_canvas.shape == (self.input_size, self.input_size, 3)
            assert rgb_canvas.dtype == np.uint8
            assert rgb_canvas.flags["C_CONTIGUOUS"]
            time.sleep(0.003)  # encourage thread overlap if lock were missing
            thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
            # Active center pixel verifies BGR->RGB conversion landed in the canvas.
            center_rgb = tuple(int(v) for v in rgb_canvas[self.input_size // 2, self.input_size // 2])
            with self._calls_lock:
                self.calls.append(
                    {
                        "thread": threading.current_thread().name,
                        "canvas_id": id(rgb_canvas),
                        "conf_threshold": thr,
                        "src_wh": (tf.src_w, tf.src_h),
                        "center_rgb": center_rgb,
                    }
                )
            # Emit one person with score 0.85 when threshold allows it.
            if thr <= 0.85:
                return [Detection(box=[0.2, 0.25, 0.4, 0.75], score=0.85)]
            return []
        finally:
            self._busy_lock.release()

    def close(self) -> None:
        self.close_count += 1
        self.closed = True
        if self.backend_lock_ref is not None:
            self.close_held_backend_lock = self.backend_lock_ref.locked()


class FakeCaptureFactory:
    """Factory monkeypatched over ``cv2.VideoCapture``."""

    def __init__(self, fail_urls: set[str] | None = None) -> None:
        self.fail_urls = fail_urls or set()
        self.open_records: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._palette = {
            "cam-01": (20, 40, 220),   # BGR red-ish
            "cam-02": (220, 40, 20),   # BGR blue-ish
            "cam-03": (40, 220, 40),   # BGR green-ish
        }

    def __call__(self, source: str, api: int = 0, params: list[int] | None = None):
        env_val = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
        with self._lock:
            self.open_records.append(
                {
                    "source": source,
                    "api": api,
                    "params": list(params) if params is not None else None,
                    "env": env_val,
                }
            )
        opened = source not in self.fail_urls
        color = (80, 120, 160)
        for key, bgr in self._palette.items():
            if key in source:
                color = bgr
                break
        return _FakeCapture(source=source, opened=opened, bgr=color)


class _FakeCapture:
    def __init__(self, source: str, opened: bool, bgr: tuple[int, int, int]) -> None:
        self.source = source
        self._opened = opened
        self._bgr = bgr
        self.released = False
        self.release_count = 0
        self._n = 0

    def set(self, prop: int, value: float) -> bool:
        return True

    def isOpened(self) -> bool:  # noqa: N802 - cv2 API
        return self._opened and not self.released

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened():
            return False, None
        time.sleep(0.01)
        frame = np.full((720, 1280, 3), self._bgr, dtype=np.uint8)
        self._n += 1
        return True, frame

    def release(self) -> None:
        self.released = True
        self.release_count += 1


# ----------------------------------------------------------------- fixture


def _build_detector(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    streams: list[dict[str, Any]] | None = None,
    fail_urls: set[str] | None = None,
    opt_reuse_canvas: bool = True,
    preview_enabled: bool = True,
):
    model_holder: dict[str, FakeHailoModel] = {}
    client_holder: dict[str, FakeMqttClient] = {}
    cap_factory = FakeCaptureFactory(fail_urls=fail_urls)

    def make_model(*args, **kwargs):
        m = FakeHailoModel(*args, opt_reuse_canvas=opt_reuse_canvas, **kwargs)
        model_holder["model"] = m
        return m

    def make_client(*args, **kwargs):
        c = FakeMqttClient(client_id=kwargs.get("client_id", ""))
        client_holder["client"] = c
        return c

    monkeypatch.setattr(detector_mod, "HailoPersonDetector", make_model)
    monkeypatch.setattr(detector_mod, "model_identifier", lambda _p: "yolov8n@deadbeef1234")
    monkeypatch.setattr(detector_mod.mqtt, "Client", make_client)
    monkeypatch.setattr(backend_mod.cv2, "VideoCapture", cap_factory)

    cfg_path = tmp_path / "detector.yaml"
    stream_list = streams if streams is not None else [
        {"stream_id": "cam-01", "source": "rtsp://127.0.0.1:8554/cam-01", "rtsp_transport": "tcp"},
        {"stream_id": "cam-02", "source": "rtsp://127.0.0.1:8554/cam-02", "rtsp_transport": "udp"},
    ]
    cfg_data = {
        "device_id": "hailo-test-01",
        "streams": stream_list,
        "decode_primary": "sw",
        "model": str(tmp_path / "yolov8n.hef"),
        "preview_enabled": preview_enabled,
        "preview_bind": "127.0.0.1",
        "preview_port": 0,  # ephemeral port
        "preview_advertise_host": "127.0.0.1",
        "status_interval_s": 60.0,
    }
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    # Load as .json or .yaml; Config.load handles YAML (superset of JSON).
    cfg = Config.load(str(cfg_path))
    det = detector_mod.Detector(cfg)
    model_holder["model"].backend_lock_ref = det.backend.lock
    return det, model_holder["model"], client_holder["client"], cap_factory


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


def _http_request(port: int, method: str, path: str) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def _run_until_each_stream(
    det: detector_mod.Detector, min_per_stream: int, timeout: float = 5.0, annotate: str = ""
) -> int:
    """Run ``det.run()`` deterministically until every configured stream publishes N frames."""
    def stopper():
        _wait_until(
            lambda: all(w.published >= min_per_stream for w in det.workers()),
            timeout=timeout,
        )
        det.stop_event.set()

    t = threading.Thread(target=stopper, daemon=True)
    t.start()
    published = det.run(max_seconds=timeout, annotate=annotate)
    t.join(timeout=2.0)
    return published


# ------------------------------------------------------------ 1. MRO guard


def test_no_instance_attribute_shadows_any_mro_method(monkeypatch, tmp_path):
    """P0-1 regression guard: catches ``self.decode_path = 'sw'`` and any future collision."""
    monkeypatch.delenv("ESK_APP_VERSION", raising=False)
    assert Config().app_version == "0.2.1"
    monkeypatch.setenv("ESK_APP_VERSION", "9.9.9")
    assert Config().app_version == "9.9.9"

    det, _model, _client, _caps = _build_detector(monkeypatch, tmp_path, preview_enabled=False)
    try:
        method_names: set[str] = set()
        for cls in type(det).__mro__:
            if cls is object:
                continue
            for name, value in cls.__dict__.items():
                if name.startswith("__") and name.endswith("__"):
                    continue
                if inspect.isfunction(value) or isinstance(value, (staticmethod, classmethod)):
                    method_names.add(name)

        shadowed = [name for name in sorted(method_names) if not callable(getattr(det, name))]
        assert not shadowed, f"instance attributes shadowed class/base methods: {shadowed}"
        assert det.decode_path() == "sw"
        assert det.decode_path("cam-01") == "sw"
        health = det.health()
        assert health["decode"] == "sw"
        assert health["fallback_active"] is False
    finally:
        det.backend.close_model()


# ------------------------------------------- 2. E2E startup + MQTT schema


def test_two_stream_startup_and_mqtt_contract_schema(monkeypatch, tmp_path):
    monkeypatch.setenv("ESK_APP_VERSION", "0.2.1")
    det, _model, client, _caps = _build_detector(monkeypatch, tmp_path)
    try:
        # LWT registered at __init__ must validate against schema.
        assert client.will is not None
        jsonschema.validate(client.will["payload"], SCHEMA)
        assert client.will["payload"]["online"] is False
        assert "streams" not in client.will["payload"]

        published = _run_until_each_stream(det, min_per_stream=2)
        assert published >= 4

        # Subscriptions include both snapshot and control.
        sub_topics = {t for t, _qos in client.subscriptions}
        assert det.topic_cmd_snapshot in sub_topics
        assert det.topic_cmd_control in sub_topics

        # Check detection payloads from BOTH streams.
        det_msgs = [
            msg for topic, msg in client.json_messages()
            if "/detections/" in topic
        ]
        by_stream: dict[str, list[dict[str, Any]]] = {}
        for msg in det_msgs:
            jsonschema.validate(msg, SCHEMA)
            assert msg["health"]["decode"] == "sw"
            assert msg["health"]["fallback_active"] is False
            assert msg["health"]["backend"] == "hailort-4.21.0-hailo8"
            assert msg["frame"] == {"w": 1280, "h": 720}
            by_stream.setdefault(msg["stream_id"], []).append(msg)

        assert set(by_stream) == {"cam-01", "cam-02"}
        for sid, msgs in by_stream.items():
            assert len(msgs) >= 1, sid
            assert msgs[0]["frame_id"] == 1
            assert msgs[0]["detections"][0]["track_id"] == 1

        # Trigger one online status payload after frames arrived (verify streams[].frame).
        status_after = det.status_payload(online=True)
        jsonschema.validate(status_after, SCHEMA)
        assert status_after["versions"]["app"] == "0.2.1"
        assert status_after["health"]["decode"] == "sw"
        assert status_after["health"]["fallback_active"] is False
        entries = {e["stream_id"]: e for e in status_after["streams"]}
        assert entries["cam-01"]["frame"] == {"w": 1280, "h": 720}
        assert entries["cam-02"]["frame"] == {"w": 1280, "h": 720}

        # Every published status message (connect + offline) must validate.
        status_msgs = [msg for _t, msg in client.json_messages("/status")]
        assert len(status_msgs) >= 2
        for msg in status_msgs:
            jsonschema.validate(msg, SCHEMA)
        assert status_msgs[-1]["online"] is False
        assert "streams" not in status_msgs[-1]
    finally:
        det.stop_streams()
        det.backend.close_model()


# ----------------------------------------- 3. Preview HTTP routes + XSS


def test_preview_http_routes_cors_404_and_xss_escaping(monkeypatch, tmp_path):
    """P0-2 + P2-1 regression guard against real ThreadingHTTPServer."""
    det, _model, _client, _caps = _build_detector(monkeypatch, tmp_path)
    assert det.preview_server is not None
    port = det.preview_server.server_address[1]
    try:
        det.start_streams()
        assert _wait_until(
            lambda: det.frame_for("cam-01") is not None and det.frame_for("cam-02") is not None
        )

        # /healthz (used by Docker HEALTHCHECK)
        code, headers, body = _http_request(port, "GET", "/healthz")
        assert code == 200
        assert json.loads(body) == {"ok": True}
        assert headers["access-control-allow-origin"] == "*"

        # /preview.jpg and per-stream /preview/<id>.jpg
        for route in ("/preview.jpg", "/preview/cam-01.jpg", "/preview/cam-02.jpg"):
            code, headers, body = _http_request(port, "GET", route)
            assert code == 200, route
            assert headers["content-type"] == "image/jpeg"
            assert headers["access-control-allow-origin"] == "*"
            assert body[:2] == b"\xff\xd8"

        # Unknown stream -> 404
        code, _h, _b = _http_request(port, "GET", "/preview/unknown.jpg")
        assert code == 404

        # /live and /live/<valid> + m2 CSS single-% assertions
        for route in ("/", "/live", "/live/cam-01"):
            code, headers, body = _http_request(port, "GET", route)
            assert code == 200, route
            assert "text/html" in headers["content-type"]
            text = body.decode("utf-8")
            assert "cam-01" in text
            assert "height:100%" in text
            assert "calc(100% - 2.5rem)" in text
            assert "max-width:100%" in text
            assert "max-height:100%" in text
            assert "100%%" not in text

        # /live/<unknown> -> 404
        code, _h, _b = _http_request(port, "GET", "/live/unknown")
        assert code == 404

        # Reflected XSS attempt on unknown /live/<payload> -> 404 and no unescaped script tag
        code, _h, body = _http_request(port, "GET", "/live/%3Cscript%3Ealert(1)%3C/script%3E")
        assert code == 404
        assert b"<script>alert(1)</script>" not in body

        # Stored XSS defense if a stream_id with HTML/JS metacharacters is registered
        evil_id = "cam<1>'</script>"
        det._create_worker({"stream_id": evil_id, "source": "rtsp://127.0.0.1:8554/cam-01"})
        code, _h, body = _http_request(
            port, "GET", "/live/" + urllib.parse.quote(evil_id, safe="")
        )
        assert code == 200
        text = body.decode("utf-8")
        assert "cam<1>" not in text
        assert "cam&lt;1&gt;&#x27;&lt;/script&gt;" in text
        assert "'</script>" not in text

        # OPTIONS preflight
        code, headers, _body = _http_request(port, "OPTIONS", "/preview.jpg")
        assert code == 204
        assert headers["access-control-allow-origin"] == "*"
        assert "GET" in headers["access-control-allow-methods"]
    finally:
        det.stop_streams()
        det.backend.close_model()
        det.preview_server.shutdown()
        det.preview_server.server_close()


# ----------------------------------------- 4. cmd/control full loop


def test_cmd_control_threshold_add_remove_and_idempotency(monkeypatch, tmp_path):
    monkeypatch.setattr("esk_core.supervisor.OPEN_TIMEOUT_S", 0.5)
    fail_url = "rtsp://127.0.0.1:8554/unreachable"
    det, model, client, _caps = _build_detector(
        monkeypatch, tmp_path, fail_urls={fail_url}
    )
    assert det.preview_server is not None
    port = det.preview_server.server_address[1]
    try:
        det.start_streams()
        assert _wait_until(
            lambda: det.frame_for("cam-01") is not None and det.frame_for("cam-02") is not None
        )

        # 1) set_conf_threshold affects ONLY cam-01
        client.deliver(
            det.topic_cmd_control,
            {
                "schema": "sensecraft.command/1",
                "timestamp": 1000,
                "request_id": "req-thr-1",
                "device_id": det.cfg.device_id,
                "command": "set_conf_threshold",
                "params": {"stream_id": "cam-01", "conf_threshold": 0.72},
            },
        )
        acks = [m for _t, m in client.json_messages("/cmd/ack")]
        assert len(acks) == 1
        jsonschema.validate(acks[0], SCHEMA)
        assert acks[0]["ok"] is True
        assert acks[0]["applied"]["conf_threshold"] == 0.72
        assert acks[0]["applied"]["persisted"] is True
        assert det.worker("cam-01").conf_threshold == pytest.approx(0.72)
        assert det.worker("cam-02").conf_threshold == pytest.approx(0.35)
        assert _wait_until(
            lambda: any(
                c["thread"] == "stream-cam-01" and abs(c["conf_threshold"] - 0.72) < 1e-6
                for c in list(model.calls)
            )
        )
        assert all(
            abs(c["conf_threshold"] - 0.35) < 1e-6
            for c in list(model.calls)
            if c["thread"] == "stream-cam-02"
        )

        # 2) add_stream valid -> ok:true and immediately previewable
        client.deliver(
            det.topic_cmd_control,
            {
                "schema": "sensecraft.command/1",
                "timestamp": 1001,
                "request_id": "req-add-ok",
                "device_id": det.cfg.device_id,
                "command": "add_stream",
                "params": {
                    "stream_id": "cam-03",
                    "source": "rtsp://127.0.0.1:8554/cam-03",
                    "rtsp_transport": "tcp",
                },
            },
        )
        acks = [m for _t, m in client.json_messages("/cmd/ack")]
        assert acks[-1]["ok"] is True
        assert "cam-03" in det.stream_ids()
        code, _h, body = _http_request(port, "GET", "/preview/cam-03.jpg")
        assert code == 200 and body[:2] == b"\xff\xd8"

        # 3) Duplicate request_id is idempotent (acks again, does not fail with "already exists")
        client.deliver(
            det.topic_cmd_control,
            {
                "schema": "sensecraft.command/1",
                "timestamp": 1002,
                "request_id": "req-add-ok",
                "device_id": det.cfg.device_id,
                "command": "add_stream",
                "params": {
                    "stream_id": "cam-03",
                    "source": "rtsp://127.0.0.1:8554/cam-03",
                },
            },
        )
        acks = [m for _t, m in client.json_messages("/cmd/ack")]
        assert acks[-1]["ok"] is True
        assert acks[-1]["request_id"] == "req-add-ok"

        # 4) add_stream unreachable -> ok:false and NO zombie worker left behind
        client.deliver(
            det.topic_cmd_control,
            {
                "schema": "sensecraft.command/1",
                "timestamp": 1003,
                "request_id": "req-add-bad",
                "device_id": det.cfg.device_id,
                "command": "add_stream",
                "params": {"stream_id": "cam-bad", "source": fail_url},
            },
        )
        acks = [m for _t, m in client.json_messages("/cmd/ack")]
        jsonschema.validate(acks[-1], SCHEMA)
        assert acks[-1]["ok"] is False
        assert "cam-bad" not in det.stream_ids()

        # 5) remove_stream stops cam-03 and preview returns 404
        client.deliver(
            det.topic_cmd_control,
            {
                "schema": "sensecraft.command/1",
                "timestamp": 1004,
                "request_id": "req-rem-1",
                "device_id": det.cfg.device_id,
                "command": "remove_stream",
                "params": {"stream_id": "cam-03"},
            },
        )
        acks = [m for _t, m in client.json_messages("/cmd/ack")]
        assert acks[-1]["ok"] is True
        assert "cam-03" not in det.stream_ids()
        code, _h, _b = _http_request(port, "GET", "/preview/cam-03.jpg")
        assert code == 404
    finally:
        det.stop_streams()
        det.backend.close_model()
        det.preview_server.shutdown()
        det.preview_server.server_close()


# ----------------------------------------- 5. cmd/snapshot routing


def test_cmd_snapshot_with_and_without_stream_id(monkeypatch, tmp_path):
    det, _model, client, _caps = _build_detector(monkeypatch, tmp_path, preview_enabled=False)
    try:
        det.start_streams()
        assert _wait_until(
            lambda: det.frame_for("cam-01") is not None and det.frame_for("cam-02") is not None
        )

        client.deliver(det.topic_cmd_snapshot, {"event_id": "evt-explicit", "stream_id": "cam-02"})
        client.deliver(det.topic_cmd_snapshot, {"event_id": "evt-default"})
        client.deliver(det.topic_cmd_snapshot, {"event_id": "evt-unknown", "stream_id": "cam-99"})

        snaps = {
            m["topic"]: m["payload"]
            for m in client.published
            if m["topic"].startswith(f"{det.topic_snapshot}/")
        }
        assert f"{det.topic_snapshot}/evt-explicit" in snaps
        assert f"{det.topic_snapshot}/evt-default" in snaps
        assert f"{det.topic_snapshot}/evt-unknown" not in snaps

        for payload in snaps.values():
            assert isinstance(payload, bytes)
            assert payload[:2] == b"\xff\xd8"
            assert len(payload) <= 200 * 1024
            img = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert img is not None and img.shape[:2] == (720, 1280)
    finally:
        det.stop_streams()
        det.backend.close_model()


# --------------- 6. Concurrency lock, per-thread canvas, env & shutdown


def test_concurrency_per_thread_canvas_env_restore_and_locked_shutdown(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "sentinel;keepme")
    det, model, client, caps = _build_detector(monkeypatch, tmp_path, opt_reuse_canvas=True)
    assert det.preview_server is not None
    port = det.preview_server.server_address[1]

    published = _run_until_each_stream(det, min_per_stream=3)
    assert published >= 6
    assert model.reentry_detected is False

    # Each stream thread must have its own distinct LetterboxCanvas reused across frames,
    # with BGR->RGB conversion intact (cam-01 BGR=(20,40,220) -> RGB=(220,40,20)).
    by_thread: dict[str, set[int]] = {}
    rgb_by_thread: dict[str, set[tuple[int, int, int]]] = {}
    for call in model.calls:
        by_thread.setdefault(call["thread"], set()).add(call["canvas_id"])
        rgb_by_thread.setdefault(call["thread"], set()).add(call["center_rgb"])
    assert "stream-cam-01" in by_thread and "stream-cam-02" in by_thread
    assert len(by_thread["stream-cam-01"]) == 1
    assert len(by_thread["stream-cam-02"]) == 1
    assert by_thread["stream-cam-01"] != by_thread["stream-cam-02"]
    assert rgb_by_thread["stream-cam-01"] == {(220, 40, 20)}
    assert rgb_by_thread["stream-cam-02"] == {(20, 40, 220)}

    # open() passed rtsp_transport + stimeout + cv2 timeout params and restored env.
    assert os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS") == "sentinel;keepme"
    env_by_src = {r["source"]: r["env"] for r in caps.open_records}
    params_by_src = {r["source"]: r["params"] for r in caps.open_records}
    assert env_by_src["rtsp://127.0.0.1:8554/cam-01"] == "rtsp_transport;tcp|stimeout;5000000"
    assert env_by_src["rtsp://127.0.0.1:8554/cam-02"] == "rtsp_transport;udp|stimeout;5000000"
    for src in ("rtsp://127.0.0.1:8554/cam-01", "rtsp://127.0.0.1:8554/cam-02"):
        p = params_by_src[src]
        assert p is not None
        pairs = dict(zip(p[::2], p[1::2]))
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            assert pairs[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC] == backend_mod.RTSP_TIMEOUT_MS
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            assert pairs[cv2.CAP_PROP_READ_TIMEOUT_MSEC] == backend_mod.RTSP_TIMEOUT_MS

    # Shutdown closed model under backend.lock, idempotently, and blocks post-close detect().
    assert model.closed is True
    assert model.close_count == 1
    assert model.close_held_backend_lock is True
    det.backend.close_model()  # idempotent second call
    assert model.close_count == 1

    dummy_bundle = backend_mod.FrameBundle(
        frame=np.zeros((720, 1280, 3), dtype=np.uint8),
        canvas=np.zeros((640, 640, 3), dtype=np.uint8),
        transform=None,
    )
    with pytest.raises(BackendClosedError, match="closed"):
        det.backend.detect(dummy_bundle, 0.35)

    # Offline status published and waited before disconnect and loop_stop.
    assert client.disconnected is True
    assert client.disconnected_after_wait is True
    assert client.loop_stopped is True
    assert client.loop_stopped_after_wait is True

    # Preview socket is closed (server_close() called).
    with pytest.raises(OSError):
        _http_request(port, "GET", "/healthz")


def test_opt_reuse_canvas_false_fallback_path(monkeypatch, tmp_path):
    det, model, _client, _caps = _build_detector(
        monkeypatch, tmp_path, opt_reuse_canvas=False, preview_enabled=False
    )
    published = _run_until_each_stream(det, min_per_stream=2)
    assert published >= 4
    assert model.reentry_detected is False
    cam1_calls = [c for c in model.calls if c["thread"] == "stream-cam-01"]
    assert len(cam1_calls) >= 2
    assert {c["center_rgb"] for c in cam1_calls} == {(220, 40, 20)}


# ----------------------------------------- 7. --annotate E2E


def test_annotate_writes_valid_evidence_jpeg_with_pixels_and_box(monkeypatch, tmp_path):
    thread_errors: list[BaseException] = []
    orig_hook = threading.excepthook
    threading.excepthook = lambda args: thread_errors.append(args.exc_value)
    try:
        det, _model, _client, _caps = _build_detector(
            monkeypatch,
            tmp_path,
            streams=[{"stream_id": "cam-02", "source": "rtsp://127.0.0.1:8554/cam-02"}],
            preview_enabled=False,
        )
        out_jpg = tmp_path / "annotated.jpg"
        published = det.run(max_frames=4, max_seconds=5.0, annotate=str(out_jpg))
        assert published >= 4
        assert not thread_errors
        assert out_jpg.exists() and out_jpg.stat().st_size > 1000
        img = cv2.imdecode(np.frombuffer(out_jpg.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img is not None
        assert img.shape == (720, 1280, 3)

        # cam-02 background is solid blue BGR=(220, 40, 20); corner stays blue.
        corner = img[10, 10]
        assert int(corner[0]) > 190 and int(corner[2]) < 50

        # Expected box for Detection(box=[0.2, 0.25, 0.4, 0.75]) -> bbox [0.3, 0.5, 0.2, 0.5].
        x1, y1, x2, y2 = frame_norm_to_pixels([0.3, 0.5, 0.2, 0.5], 1280, 720)
        # Green rectangle (0, 220, 0) drawn on the top edge of the box.
        edge_patch = img[max(0, y1 - 2) : y1 + 3, (x1 + x2) // 2 - 5 : (x1 + x2) // 2 + 5]
        assert int(edge_patch[:, :, 1].max()) > 180
        assert int(edge_patch[:, :, 0].min()) < 60
    finally:
        threading.excepthook = orig_hook


# ---------------- M1: shutdown gate vs concurrent add_stream / reconnect


def test_m1_shutdown_gate_blocks_inflight_add_stream_and_reconnect(monkeypatch, tmp_path):
    """M1: in-flight add_stream & reconnect cannot overwrite retained status back to online=true."""
    monkeypatch.setattr("esk_core.supervisor.OPEN_TIMEOUT_S", 2.0)
    det, _model, client, _caps = _build_detector(
        monkeypatch,
        tmp_path,
        streams=[{"stream_id": "cam-01", "source": "rtsp://127.0.0.1:8554/cam-01"}],
        preview_enabled=False,
    )

    entered_open = threading.Event()
    release_open = threading.Event()
    orig_open = det.backend.open

    def gated_open(config, **kwargs):
        if config.stream_id == "cam-new":
            entered_open.set()
            release_open.wait(timeout=2.0)
        return orig_open(config, **kwargs)

    monkeypatch.setattr(det.backend, "open", gated_open)

    # Start detector in background thread so we can overlap in-flight add_stream + shutdown.
    run_done = threading.Event()
    run_errors: list[BaseException] = []

    def run_det():
        try:
            det.run(max_seconds=5.0)
        except BaseException as exc:
            run_errors.append(exc)
        finally:
            run_done.set()

    runner = threading.Thread(target=run_det, daemon=True)
    runner.start()
    assert _wait_until(lambda: det.published() >= 1)

    # Launch concurrent in-flight add_stream that blocks inside open().
    add_ack: list[Any] = []

    def do_add():
        add_ack.append(
            det.handle_control(
                {
                    "schema": "sensecraft.command/1",
                    "timestamp": 1,
                    "request_id": "req-race-add",
                    "device_id": det.cfg.device_id,
                    "command": "add_stream",
                    "params": {
                        "stream_id": "cam-new",
                        "source": "rtsp://127.0.0.1:8554/cam-03",
                    },
                }
            )
        )

    adder = threading.Thread(target=do_add, daemon=True)
    adder.start()
    assert entered_open.wait(timeout=2.0)

    # Trigger shutdown while add_stream is in-flight, and fire a concurrent reconnect.
    det.stop_event.set()
    assert _wait_until(lambda: det.is_shutting_down(), timeout=2.0)
    det._on_connect(client, None, {}, 0)  # reconnect callback during shutdown
    release_open.set()

    adder.join(timeout=3.0)
    runner.join(timeout=5.0)
    assert run_done.is_set() and not run_errors
    assert add_ack and add_ack[0]["ok"] is False

    # Direct _cmd_add_stream after shutdown must also be rejected (never leaks a thread).
    from esk_core import CommandError
    with pytest.raises(CommandError, match="shutting down"):
        det._cmd_add_stream({"stream_id": "cam-late", "source": "rtsp://127.0.0.1:8554/cam-03"})

    # Retained status sequence must end strictly with online=False (never true -> false -> true).
    statuses = [msg["online"] for _t, msg in client.json_messages("/status")]
    assert statuses[0] is True
    assert statuses[-1] is False
    # Once False appeared, True must never appear after it.
    first_false = statuses.index(False)
    assert all(s is False for s in statuses[first_false:])

    # No leaked live worker threads.
    for w in det.workers():
        assert w.stop_event.is_set()
        assert w.thread is None or not w.thread.is_alive()
    assert "cam-new" not in det.stream_ids()
    assert "cam-late" not in det.stream_ids()


def test_m1_offline_status_unconfirmed_puback_logs_warning(monkeypatch, tmp_path, caplog):
    det, _model, client, _caps = _build_detector(monkeypatch, tmp_path, preview_enabled=False)
    client.confirm_publish = False
    with caplog.at_level(logging.WARNING, logger="esk.hailo"):
        det.run(max_frames=2, max_seconds=5.0)
    assert any("PUBACK was not confirmed" in r.getMessage() for r in caplog.records)
    assert client.loop_stopped_after_wait is True


# ---------------- M2: cancel safety, quiet closed-model exit & same-ID re-add


def test_m2_cancelled_slow_read_exits_quietly_and_releases_once(monkeypatch, tmp_path):
    """M2: blocked read() released after stop(0.01) + close_model() raises zero thread exceptions."""
    thread_errors: list[BaseException] = []
    orig_hook = threading.excepthook
    threading.excepthook = lambda args: thread_errors.append(args.exc_value)

    det, model, client, _caps = _build_detector(
        monkeypatch,
        tmp_path,
        streams=[{"stream_id": "cam-01", "source": "rtsp://127.0.0.1:8554/cam-01"}],
        preview_enabled=False,
    )
    entered_read = threading.Event()
    release_read = threading.Event()
    held_sources: list[_FakeCapture] = []
    orig_open = det.backend.open

    def tracking_open(config, **kwargs):
        cap = orig_open(config, **kwargs)
        held_sources.append(cap)
        orig_read = cap.read

        def blocking_read():
            entered_read.set()
            release_read.wait(timeout=3.0)
            return orig_read()

        cap.read = blocking_read
        return cap

    monkeypatch.setattr(det.backend, "open", tracking_open)

    try:
        worker = det.worker("cam-01")
        assert worker is not None
        worker.start()
        assert entered_read.wait(timeout=2.0)

        worker.stop(join_timeout=0.01)
        det.backend.close_model()
        release_read.set()
        assert worker.thread is not None
        worker.thread.join(timeout=2.0)

        assert not worker.thread.is_alive()
        assert not thread_errors, f"unexpected uncaught thread errors: {thread_errors}"
        assert len(model.calls) == 0
        assert client.json_messages() == []
        assert len(held_sources) == 1
        assert held_sources[0].release_count == 1
    finally:
        threading.excepthook = orig_hook
        det.backend.close_model()


def test_m2_queued_detect_and_same_id_readd_prevents_stale_publish(monkeypatch, tmp_path):
    """M2: removed worker finishing a queued detect must not publish into a re-added stream."""
    thread_errors: list[BaseException] = []
    orig_hook = threading.excepthook
    threading.excepthook = lambda args: thread_errors.append(args.exc_value)

    det, model, client, _caps = _build_detector(
        monkeypatch,
        tmp_path,
        streams=[{"stream_id": "cam-01", "source": "rtsp://127.0.0.1:8554/cam-01"}],
        preview_enabled=False,
    )
    entered_detect = threading.Event()
    release_detect = threading.Event()
    orig_detect = model.detect
    blocked_once = {"done": False}

    def slow_first_detect(rgb_canvas, tf, conf_threshold=None):
        if not blocked_once["done"]:
            blocked_once["done"] = True
            entered_detect.set()
            release_detect.wait(timeout=3.0)
        return orig_detect(rgb_canvas, tf, conf_threshold=conf_threshold)

    monkeypatch.setattr(model, "detect", slow_first_detect)

    try:
        old_worker = det.worker("cam-01")
        assert old_worker is not None
        old_worker.start()
        assert entered_detect.wait(timeout=2.0)

        # Remove cam-01 without waiting for slow_first_detect (simulate join timeout),
        # then immediately re-add cam-01 with a different source color (cam-03 green).
        with det._workers_lock:
            det._workers.pop("cam-01")
        old_worker.stop(join_timeout=0.01)

        new_worker = det._create_worker(
            {"stream_id": "cam-01", "source": "rtsp://127.0.0.1:8554/cam-03"}
        )
        # Release old worker BEFORE starting new worker: old worker must publish nothing.
        release_detect.set()
        assert old_worker.thread is not None
        old_worker.thread.join(timeout=2.0)

        det_msgs_before_new = [
            m for t, m in client.json_messages() if t.endswith("/detections/cam-01")
        ]
        assert det_msgs_before_new == []
        assert old_worker.published == 0
        assert not thread_errors

        # Direct stale callback invocation against new_worker must also be dropped.
        assert det._publish_detections("cam-01", {"frame_id": 99, "detections": []}, worker=old_worker) is False
        assert new_worker.published == 0
    finally:
        det.stop_streams()
        det.backend.close_model()
        threading.excepthook = orig_hook


def test_m2_real_inference_error_is_not_swallowed_when_not_stopped(monkeypatch, tmp_path):
    """M2: non-shutdown inference faults must surface rather than exit silently."""
    thread_errors: list[BaseException] = []
    orig_hook = threading.excepthook
    threading.excepthook = lambda args: thread_errors.append(args.exc_value)
    det, model, _client, _caps = _build_detector(
        monkeypatch,
        tmp_path,
        streams=[{"stream_id": "cam-01", "source": "rtsp://127.0.0.1:8554/cam-01"}],
        preview_enabled=False,
    )

    def broken_detect(*_a, **_kw):
        raise ValueError("simulated NPU fault")

    monkeypatch.setattr(model, "detect", broken_detect)
    try:
        worker = det.worker("cam-01")
        assert worker is not None
        worker.start()
        assert worker.thread is not None
        worker.thread.join(timeout=2.0)
        assert len(thread_errors) == 1
        assert isinstance(thread_errors[0], ValueError)
        assert "simulated NPU fault" in str(thread_errors[0])
    finally:
        det.stop_streams()
        det.backend.close_model()
        threading.excepthook = orig_hook


# ---------------- M3: shared-same-value ffmpeg env guard + bounded queue


def test_m3_single_holder_open_queue_timeout_cancel_and_env_restore(monkeypatch, tmp_path):
    """M3 / R3 Major 1: single-holder FIFO guard bounds queued add_stream, honors cancel, restores env."""
    monkeypatch.setattr("esk_core.supervisor.OPEN_TIMEOUT_S", 0.35)
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)

    slow_entered = threading.Event()
    slow_release = threading.Event()
    queued_opened_count = {"n": 0}
    non_rtsp_seen_env: list[str | None] = []

    class CustomCapFactory(FakeCaptureFactory):
        def __call__(self, source: str, api: int = 0, params: list[int] | None = None):
            if "slow-tcp" in source:
                slow_entered.set()
                slow_release.wait(timeout=3.0)
            if "boom" in source:
                raise OSError("simulated VideoCapture constructor failure")
            if "queued-cam" in source:
                queued_opened_count["n"] += 1
            if not source.startswith("rtsp://"):
                non_rtsp_seen_env.append(os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS"))
            return super().__call__(source, api, params)

    det, _model, client, _orig_caps = _build_detector(
        monkeypatch,
        tmp_path,
        streams=[{"stream_id": "slow-tcp", "source": "rtsp://127.0.0.1:8554/slow-tcp", "rtsp_transport": "tcp"}],
        preview_enabled=False,
    )
    caps = CustomCapFactory()
    monkeypatch.setattr(backend_mod.cv2, "VideoCapture", caps)

    try:
        # 1) Start slow-tcp; it blocks inside VideoCapture holding the single-holder open guard.
        det.start_streams()
        assert slow_entered.wait(timeout=2.0)

        # 2) Queued dynamic add_stream MUST fail with explicit queue timeout within OPEN_TIMEOUT_S,
        # never enter VideoCapture, and never publish late detections!
        t0 = time.monotonic()
        ack_queued = det.handle_control(
            {
                "schema": "sensecraft.command/1",
                "timestamp": 11,
                "request_id": "req-queued",
                "device_id": det.cfg.device_id,
                "command": "add_stream",
                "params": {
                    "stream_id": "queued-cam",
                    "source": "rtsp://127.0.0.1:8554/queued-cam",
                    "rtsp_transport": "tcp",
                },
            }
        )
        elapsed = time.monotonic() - t0
        assert ack_queued is not None and ack_queued["ok"] is False
        assert "queue timeout" in ack_queued["error"]
        assert elapsed < 0.5, f"expected fast refusal without 5s join, took {elapsed:.2f}s"
        assert "queued-cam" not in det.stream_ids()

        # 3) Explicit cancel while waiting in queue aborts immediately without calling VideoCapture.
        from esk_core import StreamConfig
        cancel_ev = threading.Event()
        cancel_ev.set()
        with pytest.raises(backend_mod.OpenCancelledError):
            det.backend.open(
                StreamConfig(stream_id="c", source="rtsp://127.0.0.1:8554/queued-cam"),
                cancel_event=cancel_ev,
                queue_timeout_s=2.0,
            )

        # Release slow-tcp and confirm queued-cam never opened or published late.
        slow_release.set()
        time.sleep(0.15)
        assert queued_opened_count["n"] == 0
        assert not any(t.endswith("/detections/queued-cam") for t, _m in client.json_messages())

        # 4) Constructor exception + initial unset env leaves OPENCV_FFMPEG_CAPTURE_OPTIONS unset.
        det.stop_streams()
        assert "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ
        with pytest.raises(OSError, match="simulated VideoCapture constructor failure"):
            det.backend.open(StreamConfig(stream_id="err", source="rtsp://127.0.0.1:8554/boom"))
        assert "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ

        # 5) Non-RTSP open sees uncontaminated env.
        cap = det.backend.open(StreamConfig(stream_id="file", source="/tmp/sample.mp4"))
        cap.release()
        assert non_rtsp_seen_env == [None]
        assert "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ
    finally:
        slow_release.set()
        det.stop_streams()
        det.backend.close_model()


# ---------------- m1: annotate write failure & zero detections


def test_m1_annotate_write_failure_and_zero_detections_log_warnings(monkeypatch, tmp_path, caplog):
    # Case A: unwritable / nonexistent parent directory returns False, does not crash run().
    det_a, _m_a, _c_a, _caps_a = _build_detector(
        monkeypatch,
        tmp_path,
        streams=[{"stream_id": "cam-01", "source": "rtsp://127.0.0.1:8554/cam-01"}],
        preview_enabled=False,
    )
    bad_path = tmp_path / "no_such_dir" / "annotated.jpg"
    with caplog.at_level(logging.WARNING, logger="esk.hailo"):
        published = det_a.run(max_frames=3, max_seconds=5.0, annotate=str(bad_path))
    assert published >= 3
    assert not bad_path.exists()
    assert any("write failed" in r.getMessage() or "failed to write" in r.getMessage() for r in caplog.records)

    # Case B: zero detections across run logs explicit warning and creates no file.
    caplog.clear()
    det_b, _m_b, _c_b, _caps_b = _build_detector(
        monkeypatch,
        tmp_path,
        streams=[
            {
                "stream_id": "cam-01",
                "source": "rtsp://127.0.0.1:8554/cam-01",
                "conf_threshold": 0.99,  # > FakeHailoModel's 0.85 -> zero detections
            }
        ],
        preview_enabled=False,
    )
    zero_path = tmp_path / "zero_det.jpg"
    with caplog.at_level(logging.WARNING, logger="esk.hailo"):
        published_b = det_b.run(max_frames=3, max_seconds=5.0, annotate=str(zero_path))
    assert published_b >= 3
    assert not zero_path.exists()
    assert any("no detections observed" in r.getMessage() for r in caplog.records)


# ---------------- m3: special stream_id URL encoding roundtrip


def test_m3_status_urls_roundtrip_special_stream_ids(monkeypatch, tmp_path):
    """m3: status preview_url/live_url encode % and ? symmetrically with preview handler."""
    streams = [
        {"stream_id": "cam%20A", "source": "rtsp://127.0.0.1:8554/cam-01"},  # red BGR=(20,40,220)
        {"stream_id": "cam A", "source": "rtsp://127.0.0.1:8554/cam-03"},    # green BGR=(40,220,40)
        {"stream_id": "cam?x=1", "source": "rtsp://127.0.0.1:8554/cam-02"},  # blue BGR=(220,40,20)
    ]
    det, _model, _client, _caps = _build_detector(monkeypatch, tmp_path, streams=streams)
    assert det.preview_server is not None
    port = det.preview_server.server_address[1]
    det.cfg.preview_port = port
    try:
        det.start_streams()
        assert _wait_until(
            lambda: all(det.frame_for(s["stream_id"]) is not None for s in streams)
        )
        status = det.status_payload(online=True)
        by_id = {e["stream_id"]: e for e in status["streams"]}

        expected_channel = {
            "cam%20A": 2,  # red dominant in BGR
            "cam A": 1,    # green dominant in BGR
            "cam?x=1": 0,  # blue dominant in BGR
        }
        for sid, dom_ch in expected_channel.items():
            parsed_preview = urllib.parse.urlsplit(by_id[sid]["preview_url"])
            req_path = parsed_preview.path + (f"?{parsed_preview.query}" if parsed_preview.query else "")
            code, _h, body = _http_request(port, "GET", req_path)
            assert code == 200, (sid, by_id[sid]["preview_url"])
            img = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert img is not None
            mean_bgr = img.mean(axis=(0, 1))
            assert int(np.argmax(mean_bgr)) == dom_ch, (sid, mean_bgr)

            parsed_live = urllib.parse.urlsplit(by_id[sid]["live_url"])
            live_path = parsed_live.path + (f"?{parsed_live.query}" if parsed_live.query else "")
            code, _h, _body = _http_request(port, "GET", live_path)
            assert code == 200, (sid, by_id[sid]["live_url"])
    finally:
        det.stop_streams()
        det.backend.close_model()
        det.preview_server.shutdown()
        det.preview_server.server_close()


# ---------------- m4: complete exception cleanup chain


def test_m4_cleanup_chain_on_connect_start_and_offline_publish_errors(monkeypatch, tmp_path):
    # Sub-case A: connect() raises -> model still closed once, preview socket closed, error propagates.
    det_a, model_a, client_a, _caps_a = _build_detector(monkeypatch, tmp_path)
    port_a = det_a.preview_server.server_address[1]
    client_a.connect_error = ConnectionError("broker refused")
    with pytest.raises(ConnectionError, match="broker refused"):
        det_a.run(max_seconds=2.0)
    assert model_a.close_count == 1
    with pytest.raises(OSError):
        _http_request(port_a, "GET", "/healthz")

    # Sub-case B: start_streams() fails partway -> started worker stopped, model closed, socket closed.
    det_b, model_b, client_b, _caps_b = _build_detector(monkeypatch, tmp_path)
    port_b = det_b.preview_server.server_address[1]
    workers_b = det_b.workers()
    assert len(workers_b) == 2

    def failing_start():
        workers_b[0].start()
        raise RuntimeError("boom on second worker")

    monkeypatch.setattr(det_b, "start_streams", failing_start)
    with pytest.raises(RuntimeError, match="boom on second worker"):
        det_b.run(max_seconds=2.0)
    assert workers_b[0].stop_event.is_set()
    assert workers_b[0].thread is None or not workers_b[0].thread.is_alive()
    assert client_b.disconnected is True
    assert client_b.loop_stopped is True
    assert model_b.close_count == 1
    with pytest.raises(OSError):
        _http_request(port_b, "GET", "/healthz")

    # Sub-case C: offline publish raises -> disconnect, loop_stop, model.close, socket close still run.
    det_c, model_c, client_c, _caps_c = _build_detector(monkeypatch, tmp_path)
    port_c = det_c.preview_server.server_address[1]
    client_c.offline_publish_error = RuntimeError("broker gone")
    det_c.run(max_frames=2, max_seconds=5.0)
    assert client_c.disconnected is True
    assert client_c.loop_stopped is True
    assert model_c.close_count == 1
    with pytest.raises(OSError):
        _http_request(port_c, "GET", "/healthz")


# ---------------- R3 Major 1: 3-stream real OpenCV loopback under Hub 8s window


def test_r3_major1_three_stream_real_opencv_loopback_ack_under_hub_timeout(
    monkeypatch, tmp_path
):
    """Reproduces Codex R3's exact 2-blocking + 3rd dynamic add_stream loopback experiment
    with real cv2.VideoCapture and default OPEN_TIMEOUT_S=8.0: 3rd stream fails fast (<8.0s)
    with explicit queue-timeout reason, never opens, never publishes, and blockers exit cleanly."""
    import socket

    from esk_core import StreamConfig

    # Two hanging loopback listeners for blockers, plus one separate listener for stream 3
    # to prove stream 3 NEVER even connects once its queue budget expires.
    srv_hang = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_hang.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_hang.bind(("127.0.0.1", 0))
    hang_port = srv_hang.getsockname()[1]
    srv_hang.listen(8)

    srv_third = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_third.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_third.bind(("127.0.0.1", 0))
    third_port = srv_third.getsockname()[1]
    srv_third.listen(4)

    accepted: list[socket.socket] = []
    first_connected = threading.Event()
    third_connections = {"n": 0}

    def accept_hang():
        while True:
            try:
                conn, _ = srv_hang.accept()
                accepted.append(conn)
                first_connected.set()
            except OSError:
                break

    def accept_third():
        while True:
            try:
                conn, _ = srv_third.accept()
                third_connections["n"] += 1
                accepted.append(conn)
            except OSError:
                break

    threading.Thread(target=accept_hang, daemon=True).start()
    threading.Thread(target=accept_third, daemon=True).start()

    det, _model, client, _fake_caps = _build_detector(
        monkeypatch, tmp_path, streams=[], preview_enabled=False
    )
    # Restore real cv2.VideoCapture while keeping default OPEN_TIMEOUT_S = 8.0 and
    # RTSP_TIMEOUT_MS = 5000 completely unmodified!
    monkeypatch.undo()

    blockers: list[threading.Thread] = []
    blocker_cancel = threading.Event()

    def run_blocker(name: str):
        try:
            cap = det.backend.open(
                StreamConfig(stream_id=name, source=f"rtsp://127.0.0.1:{hang_port}/{name}"),
                cancel_event=blocker_cancel,
            )
            det.backend.close(cap)
        except Exception:
            pass

    try:
        # Start blocker 1, wait until OpenCV actually connects to loopback.
        t1 = threading.Thread(target=run_blocker, args=("blk-1",), daemon=True)
        t1.start()
        blockers.append(t1)
        assert first_connected.wait(timeout=3.0)

        # 100ms later start blocker 2 (queues FIFO behind blk-1).
        time.sleep(0.1)
        t2 = threading.Thread(target=run_blocker, args=("blk-2",), daemon=True)
        t2.start()
        blockers.append(t2)

        # 100ms later issue dynamic add_stream for stream 3 with unmodified OPEN_TIMEOUT_S=8.0.
        time.sleep(0.1)
        t0 = time.monotonic()
        ack = det.handle_control(
            {
                "schema": "sensecraft.command/1",
                "timestamp": 50,
                "request_id": "req-3rd-loopback",
                "device_id": det.cfg.device_id,
                "command": "add_stream",
                "params": {
                    "stream_id": "cam-3",
                    "source": f"rtsp://127.0.0.1:{third_port}/cam-3",
                    "rtsp_transport": "tcp",
                },
            }
        )
        elapsed = time.monotonic() - t0
        assert ack is not None and ack["ok"] is False
        assert elapsed < 7.8, f"ACK exceeded Hub 8s window: {elapsed:.2f}s"
        assert "queue timeout" in ack["error"]
        assert "cam-3" not in det.stream_ids()
        assert third_connections["n"] == 0
        assert not any(t.endswith("/detections/cam-3") for t, _ in client.json_messages())
    finally:
        blocker_cancel.set()
        srv_hang.close()
        srv_third.close()
        for c in accepted:
            try:
                c.close()
            except OSError:
                pass
        for t in blockers:
            t.join(timeout=6.0)
        assert all(not t.is_alive() for t in blockers)
        det.stop_streams()
        det.backend.close_model()
