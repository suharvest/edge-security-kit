"""Latest-frame store, JPEG size capping and the preview HTTP endpoint.

Same two routes and the same contract as the generic platform:

``/preview.jpg`` (and ``/preview/<stream_id>.jpg``)
    one current frame as JPEG -- what ``status.streams[].preview_url``
    advertises and what the hub's rule canvas fetches as its backdrop;
``/live`` (and ``/``)
    a minimal page reloading that JPEG on a timer -- what
    ``status.streams[].live_url`` advertises, so the workbench "live view"
    button has a target.

The frame served here is the *active region* of the letterbox canvas: the
decoded image with the grey padding cut back off. NVDEC does hand back a
full-resolution frame, unlike the Rockchip path, but serving it would mean
copying 1280x720x4 into the frame store on every frame to satisfy an endpoint
polled once a second. The served image is genuinely decoded pixels at the
aspect ratio of the source, just smaller (1280x720 arrives as 640x360), which
keeps this platform's preview and snapshot behaviour identical to
``platforms/rknn``'s. The rule canvas works in normalized coordinates, so it is
unaffected, and the snapshot is a real frame rather than a re-render.
"""

from __future__ import annotations

import html
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from esk_core import decode_stream_segment, encode_stream_segment

SNAPSHOT_MAX_BYTES = 200 * 1024
LIVE_REFRESH_MS = 1000

LIVE_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{stream_id_html} · live</title>
<style>
 html,body{{margin:0;height:100%;background:#111;color:#ddd;
   font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}}
 header{{padding:.5rem .75rem;display:flex;gap:.75rem;align-items:center}}
 code{{color:#7fd}}
 #wrap{{display:flex;align-items:center;justify-content:center;
   height:calc(100% - 2.5rem)}}
 img{{max-width:100%;max-height:100%;object-fit:contain;background:#000}}
 #err{{color:#f88}}
</style></head>
<body>
<header><b>{stream_id_html}</b><span>refreshing every {refresh_ms} ms</span>
<code>{jpeg_path_html}</code><span id="err"></span></header>
<div id="wrap"><img id="f" alt="live frame"></div>
<script>
 var img = document.getElementById('f'), err = document.getElementById('err');
 var jpegPath = {jpeg_path_js};
 var busy = false;
 function tick() {{
   if (busy) return;
   busy = true;
   var next = new Image();
   next.onload = function () {{ busy = false; err.textContent = ''; img.src = next.src; }};
   next.onerror = function () {{ busy = false; err.textContent = 'frame unavailable'; }};
   next.src = jpegPath + '?t=' + Date.now();
 }}
 tick();
 setInterval(tick, {refresh_ms});
</script>
</body></html>
"""


class FrameStore:
    """Holds the most recent decoded frame (RGB) for preview and snapshots."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rgb: np.ndarray | None = None

    def put(self, rgb: np.ndarray) -> None:
        with self._lock:
            self._rgb = rgb.copy()

    def get(self) -> np.ndarray | None:
        with self._lock:
            return None if self._rgb is None else self._rgb.copy()


def encode_jpeg(rgb: np.ndarray, max_bytes: int = SNAPSHOT_MAX_BYTES) -> bytes | None:
    """Encode RGB to JPEG under ``max_bytes``, dropping quality then resolution.

    Returns raw JPEG bytes -- the snapshot topic carries binary, not base64 --
    or None if even the smallest attempt overshoots.
    """
    import cv2

    bgr = rgb[:, :, ::-1]
    current = bgr
    for downscale in (1.0, 0.75, 0.5, 0.35, 0.25):
        if downscale != 1.0:
            current = cv2.resize(
                bgr,
                (
                    max(16, int(bgr.shape[1] * downscale)),
                    max(16, int(bgr.shape[0] * downscale)),
                ),
                interpolation=cv2.INTER_AREA,
            )
        for quality in (85, 70, 55, 40, 25):
            ok, buf = cv2.imencode(".jpg", current, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok and buf.nbytes <= max_bytes:
                return buf.tobytes()
    return None


class _Handler(BaseHTTPRequestHandler):
    server_version = "esk-jetson-preview"
    protocol_version = "HTTP/1.1"

    # ``lookup`` resolves a stream_id to that stream's latest frame; a detector
    # carrying several cameras serves one endpoint per stream from one server,
    # and a stream added at runtime is reachable the moment the supervisor
    # registers it -- no port to allocate, nothing to restart.
    lookup: object
    stream_ids: object
    debug_source: object

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Cache-Control", "no-store")

    def do_OPTIONS(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _json(self, body: bytes, code: int = 200) -> None:
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _live_page(self, stream_id: str) -> None:
        jpeg_path = f"/preview/{encode_stream_segment(stream_id)}.jpg"
        jpeg_path_js = json.dumps(jpeg_path).replace("</", "<\\/")
        body = LIVE_PAGE.format(
            stream_id_html=html.escape(stream_id, quote=True),
            jpeg_path_html=html.escape(jpeg_path, quote=True),
            jpeg_path_js=jpeg_path_js,
            refresh_ms=LIVE_REFRESH_MS,
        ).encode("utf-8")
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = self.path.split("?", 1)[0]
        if path == "/healthz":
            self._json(b'{"ok":true}')
            return
        streams = self.stream_ids()
        default = streams[0] if streams else ""
        if path in ("/", "/live"):
            self._live_page(default)
            return
        if path.startswith("/live/"):
            stream_id = decode_stream_segment(path[len("/live/"):])
            if not stream_id or stream_id not in streams:
                self.send_error(404, "no such stream")
                return
            self._live_page(stream_id)
            return
        if path == "/debug/decode":
            # Objective, queryable evidence of which decoder is live: the
            # element factory GStreamer actually instantiated and the caps it
            # negotiated. A health field can be wrong; this is read off the
            # running pipeline.
            # Resolved on each request: the backend object is replaced on every
            # reconnect, so a reference captured at startup would report a
            # pipeline that no longer exists.
            source = self.debug_source() if callable(self.debug_source) else self.debug_source
            self._json(
                json.dumps(
                    {
                        "decode": getattr(source, "decode_path", None),
                        "backend_class": type(source).__name__,
                        "decoder_factory": getattr(source, "decoder_factory", None),
                        "negotiated_caps": getattr(source, "negotiated_caps", None),
                        "source_size": getattr(source, "source_size", None),
                    }
                ).encode("utf-8")
            )
            return
        if path == "/preview.jpg":
            stream_id = default
        elif path.startswith("/preview/") and path.endswith(".jpg"):
            stream_id = decode_stream_segment(path[len("/preview/"):-len(".jpg")])
        else:
            self.send_error(404, "no such preview")
            return
        frame = self.lookup(stream_id)
        if frame is None and stream_id not in streams:
            self.send_error(404, "no such stream")
            return
        if frame is None:
            self.send_error(503, "no frame decoded yet")
            return
        body = encode_jpeg(frame)
        if body is None:
            self.send_error(500, "jpeg encode failed")
            return
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:  # silence per-request logging
        return


def start_preview_server(
    lookup, stream_ids, bind: str, port: int, debug_source=None
) -> ThreadingHTTPServer:
    handler = type(
        "PreviewHandler",
        (_Handler,),
        {
            "lookup": staticmethod(lookup),
            "stream_ids": staticmethod(stream_ids),
            # staticmethod, not the bare callable: a plain function in a class
            # dict becomes a bound method on attribute access, so the accessor
            # would be handed the request handler as its first argument and
            # raise inside do_GET -- which the client sees only as an empty
            # reply, with no traceback anywhere.
            "debug_source": staticmethod(debug_source)
            if callable(debug_source)
            else debug_source,
        },
    )
    server = ThreadingHTTPServer((bind, port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name="preview").start()
    return server
