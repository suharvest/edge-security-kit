"""The dwell field is ``dwell_seconds`` end to end (hub schema + engine + API).

The first frontend build called it ``dwell_s``; the hub schema and the rule
engine have always used ``dwell_seconds``. A body carrying the legacy name used
to be accepted with the zone's dwell silently falling back to the default 10 s,
so an operator who configured a 30 s loiter got 10 s alerts. The legacy name is
now migrated on validation and never stored.
"""

from __future__ import annotations

import pytest
from aiohttp.test_utils import TestClient, TestServer

from conftest import DEVICE, STREAM, detection, ready_account

from edge_hub.app import Hub
from edge_hub.rules_schema import validate_rules_body


@pytest.fixture
async def client(tmp_path, clock):
    hub = Hub(tmp_path / "data", clock=clock, env={}, web_dir=None)
    ready_account(hub)
    server = TestServer(hub.api.build())
    test_client = TestClient(server)
    await test_client.start_server()
    test_client.hub = hub
    await test_client.post("/api/auth/login", json={"username": "admin", "password": "admin"})
    try:
        yield test_client
    finally:
        await test_client.close()
        await hub.shutdown()


def zone_body(**zone_fields) -> dict:
    zone = {
        "id": "bay", "name": "bay",
        "points": [[0.6, 0.3], [0.9, 0.3], [0.9, 0.8], [0.6, 0.8]],
    }
    zone.update(zone_fields)
    return {"zones": [zone], "lines": [], "features": {}, "cooldown": 0}


def test_dwell_seconds_is_kept_and_dwell_s_never_stored():
    body = validate_rules_body(zone_body(dwell_seconds=30))
    assert body["zones"][0]["dwell_seconds"] == 30.0
    assert "dwell_s" not in body["zones"][0]


def test_legacy_dwell_s_is_migrated():
    body = validate_rules_body(zone_body(dwell_s=30))
    assert body["zones"][0]["dwell_seconds"] == 30.0
    assert "dwell_s" not in body["zones"][0]


def test_dwell_seconds_wins_when_both_are_present():
    body = validate_rules_body(zone_body(dwell_seconds=30, dwell_s=99))
    assert body["zones"][0]["dwell_seconds"] == 30.0
    assert "dwell_s" not in body["zones"][0]


def test_default_dwell_is_ten_seconds():
    body = validate_rules_body(zone_body())
    assert body["zones"][0]["dwell_seconds"] == 10.0


# -- through the API and the engine --------------------------------------

async def _put(client, zone: dict) -> dict:
    response = await client.put(
        f"/api/rules/{DEVICE}/{STREAM}", json={"zones": [zone], "lines": [], "features": {}, "cooldown": 0}
    )
    assert response.status == 200, await response.text()
    return await response.json()


async def test_put_dwell_seconds_persists_and_the_engine_uses_it(client):
    zone = {"id": "bay", "name": "bay",
            "points": [[0.6, 0.3], [0.9, 0.3], [0.9, 0.8], [0.6, 0.8]],
            "dwell_seconds": 30}
    await _put(client, zone)
    stored = await (await client.get(f"/api/rules/{DEVICE}/{STREAM}")).json()
    assert stored["body"]["zones"][0]["dwell_seconds"] == 30.0
    assert "dwell_s" not in stored["body"]["zones"][0]

    hub = client.hub
    engine = hub.engine
    fired = engine.on_detections(detection(0.75, 0.55, frame_id=1))
    assert [c.event_type for c in fired] == ["zone_enter"]
    # 25 s inside: under the configured 30 s threshold, no loitering yet.
    hub.clock.advance(25_000)
    assert engine.on_detections(detection(0.75, 0.55, frame_id=2)) == []
    # Past 30 s the loitering alert fires and reports the measured dwell.
    hub.clock.advance(5_500)
    fired = engine.on_detections(detection(0.75, 0.55, frame_id=3))
    assert [c.event_type for c in fired] == ["loitering"]
    assert fired[0].dwell_s >= 30.0


async def test_put_legacy_dwell_s_also_yields_dwell_seconds(client):
    zone = {"id": "bay", "name": "bay",
            "points": [[0.6, 0.3], [0.9, 0.3], [0.9, 0.8], [0.6, 0.8]],
            "dwell_s": 30}
    await _put(client, zone)
    stored = await (await client.get(f"/api/rules/{DEVICE}/{STREAM}")).json()
    assert stored["body"]["zones"][0]["dwell_seconds"] == 30.0
    assert "dwell_s" not in stored["body"]["zones"][0]
