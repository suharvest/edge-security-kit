"""The shared capture loop's contract, with a fake backend.

No camera, no accelerator: what is tested is the part that is the same on every
board and that a one-camera run cannot show — the per-stream state that must not
be shared, the two read outcomes that must not be confused, and the config
write-back that decides whether a console change survives a restart.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esk_core import (  # noqa: E402
    CommandError, ControlHandler, FatalSourceError, SourceLost, StreamConfig,
    StreamWorker, config_streams, detection_items,
)


class Det:
    def __init__(self, box, score=0.9):
        self.box = box
        self.score = score


class Track:
    def __init__(self, track_id):
        self.track_id = track_id


class FakeTracker:
    """Hands out ids from 1, per instance. Mirrors IoUTracker's contract."""

    def __init__(self):
        self.next_id = 1

    def update(self, detections, _now):
        out = []
        for det in detections:
            out.append((Track(self.next_id), det))
            self.next_id += 1
        return out


class FakeBackend:
    class_name = "person"

    def __init__(self):
        self.seen = []
        self.opens = 0
        self.closes = 0
        self.script = []          # values read() yields in order
        self.open_raises = None
        self.decode = "hw"

    def open(self, config):
        self.opens += 1
        if self.open_raises:
            raise self.open_raises
        return {"config": config}

    def read(self, source):
        if not self.script:
            time.sleep(0.01)
            return None
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self, source):
        self.closes += 1

    def decode_path(self, source):
        return self.decode

    def frame_of(self, bundle):
        return bundle

    def detect(self, bundle, conf_threshold):
        self.seen.append(conf_threshold)
        return [Det([0.1, 0.1, 0.2, 0.3])], 1.5, 1280, 720


def worker(backend, stream_id="cam-0", threshold=0.35, published=None):
    return StreamWorker(
        config=StreamConfig(stream_id=stream_id, source="rtsp://x"),
        conf_threshold=threshold,
        backend=backend,
        publish=((lambda _sid, payload: published.append(payload))
                 if published is not None else (lambda *_: None)),
        tracker=FakeTracker(),
        decode_primary="hw",
    )


# -- per-stream state --------------------------------------------------------

def test_each_stream_infers_at_its_own_threshold():
    backend = FakeBackend()
    a, b = worker(backend, "cam-0", 0.35), worker(backend, "cam-1", 0.7)
    a.build_payload({}, 0.0)
    b.build_payload({}, 0.0)
    assert backend.seen == [0.35, 0.7]


def test_a_threshold_change_takes_effect_on_the_next_frame():
    backend = FakeBackend()
    w = worker(backend, threshold=0.35)
    w.build_payload({}, 0.0)
    w.conf_threshold = 0.6
    w.build_payload({}, 0.0)
    assert backend.seen == [0.35, 0.6]


def test_track_ids_and_frame_ids_are_per_stream():
    """A shared tracker would give cam-1's first person id 2, not 1."""
    backend = FakeBackend()
    a, b = worker(backend, "cam-0"), worker(backend, "cam-1")
    for _ in range(3):
        a.build_payload({}, 0.0)
    pa = a.build_payload({}, 0.0)
    pb = b.build_payload({}, 0.0)
    assert pa["frame_id"] == 4 and pb["frame_id"] == 1
    assert pa["detections"][0]["track_id"] == 4
    assert pb["detections"][0]["track_id"] == 1


def test_payload_reports_the_original_frame_size_not_the_model_input():
    payload = worker(FakeBackend()).build_payload({}, 0.0)
    assert payload["frame"] == {"w": 1280, "h": 720}
    assert payload["coordinate_space"] == "frame_norm"


def test_detection_items_convert_xyxy_to_centre_format():
    items = detection_items([(Track(3), Det([0.2, 0.1, 0.4, 0.5], 0.87654))])
    assert items[0]["bbox"] == [0.3, 0.3, 0.2, 0.4]
    assert items[0]["score"] == 0.8765
    assert items[0]["track_id"] == 3


def test_status_entry_reports_the_running_threshold_and_decode():
    w = worker(FakeBackend())
    w.conf_threshold = 0.62
    w.decode = "sw"
    entry = w.status_entry()
    assert entry["conf_threshold"] == 0.62
    assert entry["decode"] == "sw"
    assert entry["fallback_active"] is True


# -- the two read outcomes ---------------------------------------------------

def test_a_none_read_keeps_the_source_open():
    """A pull timeout on a paused 5 fps stream must not tear down the pipeline."""
    backend = FakeBackend()
    backend.script = [None, None, {"f": 1}]
    published = []
    w = worker(backend, published=published)
    w.start()
    deadline = time.monotonic() + 3
    while not published and time.monotonic() < deadline:
        time.sleep(0.02)
    w.stop()
    assert published, "the frame after two Nones was never published"
    assert backend.opens == 1, "the source was reopened over a pull timeout"


def test_source_lost_reopens():
    backend = FakeBackend()
    backend.script = [SourceLost("bus error"), {"f": 1}]
    published = []
    w = worker(backend, published=published)
    w.start()
    deadline = time.monotonic() + 3
    while not published and time.monotonic() < deadline:
        time.sleep(0.02)
    w.stop()
    assert backend.opens >= 2 and backend.closes >= 1


def test_a_fatal_source_error_is_not_retried():
    """No amount of waiting installs a decoder plugin."""
    backend = FakeBackend()
    backend.open_raises = FatalSourceError("libgstrockchipmpp.so is not installed")
    w = worker(backend)
    w.start()
    assert w.wait_until_open(2.0) is False
    w.stop()
    assert backend.opens == 1
    assert "libgstrockchipmpp" in w.open_error


def test_an_ordinary_open_failure_is_retried():
    backend = FakeBackend()
    backend.open_raises = RuntimeError("connection refused")
    w = worker(backend)
    w.start()
    assert w.wait_until_open(1.5) is False
    w.stop()
    assert backend.opens >= 2, "a camera that is rebooting deserves the backoff loop"


def test_the_pipeline_clock_starts_after_the_read():
    """Timing from before read() folds the idle wait into pipeline_ms.

    A 5 fps source would then report a steady ~200 ms regardless of how fast the
    board is, which disables pipeline_ms as the starved-tracker signal.
    """
    backend = FakeBackend()
    slow = {"f": 1}
    real_read = backend.read

    def read(source):
        time.sleep(0.15)
        return real_read(source)

    backend.read = read
    backend.script = [slow]
    published = []
    w = worker(backend, published=published)
    w.start()
    deadline = time.monotonic() + 3
    while not published and time.monotonic() < deadline:
        time.sleep(0.02)
    w.stop()
    assert published[0]["pipeline_ms"] < 100, published[0]["pipeline_ms"]


# -- config ------------------------------------------------------------------

class Cfg:
    def __init__(self, path=None, streams=None):
        self.path = path
        self.streams = streams or []
        self.stream_id = "cam-0"
        self.source = "rtsp://a"
        self.rtsp_transport = "tcp"


def test_a_single_stream_config_still_describes_one_stream():
    assert config_streams.stream_configs(Cfg()) == [
        {"stream_id": "cam-0", "source": "rtsp://a", "rtsp_transport": "tcp"}
    ]


def test_a_streams_list_wins_over_the_shorthand():
    cfg = Cfg(streams=[{"stream_id": "cam-1", "source": "rtsp://b"}])
    assert [s["stream_id"] for s in config_streams.stream_configs(cfg)] == ["cam-1"]


def test_persist_drops_the_contradicting_shorthand(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(
        {"device_id": "rk3588-01", "stream_id": "cam-0", "source": "rtsp://a",
         "conf_threshold": 0.35}))
    assert config_streams.persist_streams(Cfg(path=str(path)), [
        {"stream_id": "cam-0", "source": "rtsp://a", "conf_threshold": 0.6},
        {"stream_id": "cam-1", "source": "rtsp://b", "name": "North gate"},
    ]) is True
    written = yaml.safe_load(path.read_text())
    assert [s["stream_id"] for s in written["streams"]] == ["cam-0", "cam-1"]
    # Leaving the shorthand behind makes the file describe cam-0 twice.
    assert "source" not in written and "stream_id" not in written
    assert written["conf_threshold"] == 0.35   # the process default is untouched
    assert not (tmp_path / "config.yaml.tmp").exists()


def test_a_flag_configured_process_persists_nothing_and_says_so():
    assert config_streams.persist_streams(Cfg(), [{"stream_id": "a", "source": "b"}]) is False


# -- control -----------------------------------------------------------------

def test_a_redelivered_request_id_applies_once_and_acks_twice():
    calls = []
    handler = ControlHandler(
        "rk3588-01",
        set_threshold=lambda s, v: {"stream_id": s, "conf_threshold": v},
        add_stream=lambda e: calls.append(e) or {"stream_id": e["stream_id"]},
        remove_stream=lambda s: {"stream_id": s},
    )
    cmd = {"schema": "sensecraft.command/1", "timestamp": 1, "request_id": "hub-1",
           "device_id": "rk3588-01", "command": "add_stream",
           "params": {"stream_id": "cam-2", "source": "rtsp://x"}}
    first = handler.handle(cmd, "s1", 1)
    second = handler.handle(cmd, "s1", 2)
    assert len(calls) == 1, "QoS 1 redelivery attached the camera twice"
    assert first["ok"] is True and second["ok"] is True


def test_a_refusal_carries_a_reason():
    handler = ControlHandler(
        "rk3588-01",
        set_threshold=lambda s, v: (_ for _ in ()).throw(CommandError("no such stream: " + s)),
        add_stream=lambda e: {}, remove_stream=lambda s: {},
    )
    ack = handler.handle(
        {"schema": "sensecraft.command/1", "timestamp": 1, "request_id": "r",
         "device_id": "rk3588-01", "command": "set_conf_threshold",
         "params": {"stream_id": "cam-9", "conf_threshold": 0.4}}, "s1", 1)
    assert ack["ok"] is False and ack["error"] == "no such stream: cam-9"


def test_open_means_producing_frames_not_pipeline_built():
    """Measured on an RK3588: the GStreamer pipeline for an unreachable RTSP URL
    constructs and reports decode=hw before the connection is attempted, so
    signalling "open" there made add_stream ack ok:true -- state "running" -- for
    a camera that does not exist. The contract says ok:true means live."""
    backend = FakeBackend()
    backend.script = [SourceLost("Failed to connect")]
    w = worker(backend)
    w.start()
    assert w.wait_until_open(1.5) is False
    w.stop()


# -- supervisor R2 regression tests (M1/M2/M3/Minor1) ------------------------

import http.client
import importlib
import json
import re
import threading
import urllib.parse

from esk_core import StreamSupervisor


class _SupervisorClient:
    def __init__(self):
        self.published: list[tuple[str, dict]] = []
        self._lock = threading.Lock()

    def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = False):
        with self._lock:
            self.published.append((topic, json.loads(payload)))


class _SupervisorCfg:
    device_id = "dev-01"
    rtsp_transport = "tcp"
    conf_threshold = 0.35
    decode_primary = "sw"
    preview_enabled = True
    preview_advertise_host = "127.0.0.1"
    preview_port = 8099
    app_version = "0.2.1"

    def __init__(self, streams):
        self._streams = list(streams)

    def stream_configs(self):
        return [dict(s) for s in self._streams]

    def persist_streams(self, streams):
        self._streams = list(streams)
        return True


class _MiniSupervisor(StreamSupervisor):
    def __init__(self, backend, streams):
        self.cfg = _SupervisorCfg(streams)
        self.backend = backend
        self.client = _SupervisorClient()
        self.session_id = "s-1"
        self.started_at = time.monotonic()
        self.model_id = "yolov8n@000000000000"
        self.max_streams = 0
        self.topic_base = "sensecraft/security/dev-01"
        self.topic_status = f"{self.topic_base}/status"
        self.topic_cmd_ack = f"{self.topic_base}/cmd/ack"
        self.init_streams()

    def make_tracker(self):
        return FakeTracker()

    def health(self, stream_id=None):
        return {
            "fps": round(self.measured_fps(stream_id), 2),
            "decode": "sw",
            "backend": "fake",
            "fallback_active": False,
        }


def test_r2_major1_three_platform_preview_url_pixel_roundtrip():
    """Major 1: supervisor URL encoding matches Hailo, RKNN, and Jetson preview decoding."""
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    platforms_root = Path(__file__).resolve().parents[2]
    for sub in ("hailo", "rknn", "jetson"):
        p = str(platforms_root / sub)
        if p not in sys.path:
            sys.path.insert(0, p)

    cases = [
        ("cam+1", 40),
        ("cam%2B1", 210),
        ("cam?x=1", 120),
        ("摄像头-1", 175),
    ]

    for pkg in ("esk_hailo", "esk_rknn", "esk_jetson"):
        preview_mod = importlib.import_module(f"{pkg}.preview")
        sup = _MiniSupervisor(
            FakeBackend(),
            [{"stream_id": sid, "source": f"rtsp://x/{i}"} for i, (sid, _) in enumerate(cases)],
        )
        for sid, gray in cases:
            sup.worker(sid).put_frame(np.full((64, 64, 3), gray, dtype=np.uint8))

        srv = preview_mod.start_preview_server(sup.frame_for, sup.stream_ids, "127.0.0.1", 0)
        port = srv.server_address[1]
        sup.cfg.preview_port = port
        try:
            entries = {e["stream_id"]: e for e in sup.stream_status_entries()}
            for sid, expected_gray in cases:
                # 1) Advertised preview_url returns exact stream pixel intensity.
                p_url = urllib.parse.urlsplit(entries[sid]["preview_url"])
                req = p_url.path + (f"?{p_url.query}" if p_url.query else "")
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    conn.request("GET", req)
                    resp = conn.getresponse()
                    body = resp.read()
                finally:
                    conn.close()
                assert resp.status == 200, (pkg, sid, req)
                img = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
                assert img is not None
                assert abs(float(img.mean()) - expected_gray) < 5.0, (pkg, sid, img.mean(), expected_gray)

                # 2) Advertised live_url returns valid CSS (no 100%%) and its embedded jpegPath fetches exact stream.
                l_url = urllib.parse.urlsplit(entries[sid]["live_url"])
                l_req = l_url.path + (f"?{l_url.query}" if l_url.query else "")
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    conn.request("GET", l_req)
                    l_resp = conn.getresponse()
                    html_text = l_resp.read().decode("utf-8")
                finally:
                    conn.close()
                assert l_resp.status == 200, (pkg, sid, l_req)
                assert "100%%" not in html_text and "height:100%" in html_text
                m = re.search(r"var jpegPath = (\"[^\"]+\");", html_text)
                assert m is not None, (pkg, sid, html_text)
                embedded_path = json.loads(m.group(1))
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    conn.request("GET", embedded_path)
                    e_resp = conn.getresponse()
                    e_body = e_resp.read()
                finally:
                    conn.close()
                assert e_resp.status == 200, (pkg, sid, embedded_path)
                e_img = cv2.imdecode(np.frombuffer(e_body, dtype=np.uint8), cv2.IMREAD_COLOR)
                assert e_img is not None
                assert abs(float(e_img.mean()) - expected_gray) < 5.0, (pkg, sid, e_img.mean(), expected_gray)
        finally:
            srv.shutdown()
            srv.server_close()


def test_r2_major2_late_first_frame_past_deadline_is_rejected_and_never_published(monkeypatch):
    """Major 2: single absolute deadline rejects a late first frame (12ms budget vs 28ms read)."""
    monkeypatch.setattr("esk_core.supervisor.OPEN_TIMEOUT_S", 0.015)

    class SlowFirstBackend(FakeBackend):
        def read(self, source):
            time.sleep(0.04)
            return {"f": 1}

    sup = _MiniSupervisor(SlowFirstBackend(), [])
    with pytest.raises(CommandError):
        sup._cmd_add_stream({"stream_id": "late", "source": "rtsp://x/late"})
    time.sleep(0.08)
    assert "late" not in sup.stream_ids()
    assert not any(t.endswith("/detections/late") for t, _ in sup.client.published)

    # Also verify that once admitted before deadline, open_deadline is cleared so reconnects work.
    monkeypatch.setattr("esk_core.supervisor.OPEN_TIMEOUT_S", 1.0)
    fast_backend = FakeBackend()
    fast_backend.script = [{"f": 1}, SourceLost("drop"), {"f": 2}]
    sup2 = _MiniSupervisor(fast_backend, [])
    try:
        res = sup2._cmd_add_stream({"stream_id": "ok", "source": "rtsp://x/ok"})
        assert res["stream_id"] == "ok"
        w = sup2.worker("ok")
        assert w is not None and w.open_deadline is None
        deadline = time.monotonic() + 3.0
        while w.published < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert w.published >= 2
    finally:
        sup2.stop_streams()


def test_r2_major3_publish_barrier_blocks_stale_worker_after_remove_and_readd(monkeypatch):
    """Major 3 / R3 Minor 1: real running worker blocked inside health() survives 10ms join
    timeout on remove_stream, never blocks other streams' status_payload(), and emits zero
    stale detections after remove + same-ID re-add."""
    backend = FakeBackend()
    backend.script = [{"f": 1}]
    sup = _MiniSupervisor(
        backend,
        [
            {"stream_id": "cam-01", "source": "rtsp://x/1"},
            {"stream_id": "cam-02", "source": "rtsp://x/2"},
        ],
    )
    old_worker = sup.worker("cam-01")
    assert old_worker is not None

    entered_health = threading.Event()
    release_health = threading.Event()
    orig_health = sup.health

    def gated_health(stream_id=None):
        if stream_id == "cam-01" and not release_health.is_set():
            entered_health.set()
            release_health.wait(timeout=3.0)
        return orig_health(stream_id)

    monkeypatch.setattr(sup, "health", gated_health)

    try:
        # Start the real worker thread so it opens, reads 1 frame, infers, and blocks in health().
        old_worker.start()
        assert entered_health.wait(timeout=2.0)
        assert old_worker.thread is not None and old_worker.thread.is_alive()

        # While old_worker is blocked in health(), status_payload() for other streams completes
        # immediately (bounded by an explicit 0.2s event, never waiting for health's 3s fallback).
        status_done = threading.Event()
        status_box: list[dict] = []

        def read_status():
            status_box.append(sup.status_payload(online=True))
            status_done.set()

        st_thread = threading.Thread(target=read_status, daemon=True)
        st_thread.start()
        assert status_done.wait(timeout=0.2), "status_payload() was blocked by stuck worker"
        assert any(s["stream_id"] == "cam-02" for s in status_box[0]["streams"])

        # Remove cam-01 with a 10ms join timeout: real thread is STILL alive when remove returns!
        orig_stop = old_worker.stop
        monkeypatch.setattr(old_worker, "stop", lambda join_timeout=0.01: orig_stop(join_timeout=0.01))
        sup._cmd_remove_stream("cam-01")
        assert old_worker.thread.is_alive()

        # Register a new worker with the same stream_id, then release old_worker's health().
        new_worker = sup._create_worker({"stream_id": "cam-01", "source": "rtsp://x/new"})
        release_health.set()
        old_worker.thread.join(timeout=2.0)

        assert not old_worker.thread.is_alive()
        assert old_worker.published == 0
        assert sup.worker("cam-01") is new_worker
        assert not any(
            t_name.endswith("/detections/cam-01")
            for t_name, _msg in sup.client.published
        )
    finally:
        release_health.set()
        sup.stop_streams()


def test_r2_minor1_shutdown_replays_cached_acks_and_refuses_new_requests():
    """Minor 1: begin_shutdown replays completed succeeded/failed request_ids via ControlHandler."""
    sup = _MiniSupervisor(
        FakeBackend(),
        [{"stream_id": "cam-01", "source": "rtsp://x/1"}],
    )
    req_ok = {
        "schema": "sensecraft.command/1",
        "timestamp": 1,
        "request_id": "req-ok",
        "device_id": "dev-01",
        "command": "set_conf_threshold",
        "params": {"stream_id": "cam-01", "conf_threshold": 0.7},
    }
    req_fail = {
        "schema": "sensecraft.command/1",
        "timestamp": 2,
        "request_id": "req-fail",
        "device_id": "dev-01",
        "command": "set_conf_threshold",
        "params": {"stream_id": "missing", "conf_threshold": 0.7},
    }
    first_ok = sup.handle_control(req_ok)
    first_fail = sup.handle_control(req_fail)
    assert first_ok is not None and first_ok["ok"] is True and first_ok["applied"]["conf_threshold"] == 0.7
    assert first_fail is not None and first_fail["ok"] is False and "no such stream" in first_fail["error"]

    status_count_before = sum(1 for t, _ in sup.client.published if t.endswith("/status"))
    sup.begin_shutdown()

    # Replaying both completed request_ids preserves their historical verdicts.
    replay_ok = sup.handle_control(req_ok)
    replay_fail = sup.handle_control(req_fail)
    assert replay_ok is not None and replay_ok["ok"] is True and replay_ok["applied"]["conf_threshold"] == 0.7
    assert replay_fail is not None and replay_fail["ok"] is False and "no such stream" in replay_fail["error"]

    # Brand-new request is refused by _control_gate without mutating state.
    req_new = {
        "schema": "sensecraft.command/1",
        "timestamp": 3,
        "request_id": "req-new",
        "device_id": "dev-01",
        "command": "set_conf_threshold",
        "params": {"stream_id": "cam-01", "conf_threshold": 0.2},
    }
    ack_new = sup.handle_control(req_new)
    assert ack_new is not None and ack_new["ok"] is False and "shutting down" in ack_new["error"]
    assert sup.worker("cam-01").conf_threshold == pytest.approx(0.7)

    # Unrelated traffic is ignored.
    assert sup.handle_control({"schema": "other/1", "device_id": "dev-01", "request_id": "x"}) is None
    assert sup.handle_control({"schema": "sensecraft.command/1", "device_id": "other-dev", "request_id": "x"}) is None

    # No extra online status message was published during shutdown.
    status_count_after = sum(1 for t, _ in sup.client.published if t.endswith("/status"))
    assert status_count_after == status_count_before
