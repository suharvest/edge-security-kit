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
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import jsonschema
import numpy as np
import pytest

from esk_hailo import backend as backend_mod
from esk_hailo import detector as detector_mod
from esk_hailo.config import Config
from esk_hailo.hailo_yolo import Detection

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT.parents[1] / "contracts" / "mqtt-detection.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------- doubles


class FakePublishInfo:
    def __init__(self, record: dict[str, Any]) -> None:
        self.record = record
        self.wait_calls: list[float | None] = []

    def wait_for_publish(self, timeout: float | None = None) -> None:
        self.wait_calls.append(timeout)
        self.record["waited_timeout"] = timeout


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
        self.connected = True
        self.host = host
        self.port = port
        return 0

    def loop_start(self) -> None:
        self.loop_started = True
        if callable(self.on_connect):
            self.on_connect(self, None, {}, 0)

    def loop_stop(self) -> None:
        self.loop_stopped = True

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
        record = {
            "topic": topic,
            "payload": payload,
            "qos": qos,
            "retain": retain,
            "waited_timeout": None,
        }
        with self._lock:
            self.published.append(record)
        return FakePublishInfo(record)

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

        # /live and /live/<valid>
        for route in ("/", "/live", "/live/cam-01"):
            code, headers, body = _http_request(port, "GET", route)
            assert code == 200, route
            assert "text/html" in headers["content-type"]
            assert b"cam-01" in body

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

    # open() passed rtsp_transport + stimeout and restored the prior environment variable.
    assert os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS") == "sentinel;keepme"
    env_by_src = {r["source"]: r["env"] for r in caps.open_records}
    assert env_by_src["rtsp://127.0.0.1:8554/cam-01"] == "rtsp_transport;tcp|stimeout;5000000"
    assert env_by_src["rtsp://127.0.0.1:8554/cam-02"] == "rtsp_transport;udp|stimeout;5000000"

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
    with pytest.raises(RuntimeError, match="closed"):
        det.backend.detect(dummy_bundle, 0.35)

    # Offline status published and waited before disconnect.
    assert client.disconnected is True
    assert client.disconnected_after_wait is True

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


def test_annotate_writes_valid_evidence_jpeg(monkeypatch, tmp_path):
    thread_errors: list[BaseException] = []
    orig_hook = threading.excepthook
    threading.excepthook = lambda args: thread_errors.append(args.exc_value)
    try:
        det, _model, _client, _caps = _build_detector(
            monkeypatch, tmp_path, preview_enabled=False
        )
        out_jpg = tmp_path / "annotated.jpg"
        published = det.run(max_frames=4, max_seconds=5.0, annotate=str(out_jpg))
        assert published >= 4
        assert not thread_errors
        assert out_jpg.exists() and out_jpg.stat().st_size > 1000
        img = cv2.imdecode(np.frombuffer(out_jpg.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img is not None
        assert img.shape == (720, 1280, 3)
    finally:
        threading.excepthook = orig_hook
