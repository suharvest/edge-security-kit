// Video wall (FRONTEND_SPEC §9): an adaptive grid of live tiles with the
// detector's boxes and the stream's rule shapes drawn over each one.
//
// No video passes through the hub. Each tile embeds the device's own live_url
// (go2rtc WebRTC where a site runs one, the detector's refreshing still where
// it does not) and the browser fetches it directly; the hub supplies only the
// overlay JSON and, for a tile whose device is unreachable from the browser,
// the cached single-frame proxy. HUB_SPEC §11 has the reasoning.
import { html, useState, useEffect, useRef, useCallback } from '../../vendor/preact-htm.js';
import { t } from '../i18n.js';
import { useStore, commit, toast } from '../store.js';
import { api } from '../api.js';
import { Icon } from '../icons.js';
import { Modal, Field, Empty } from '../components/ui.js';
import {
  LAYOUT_TILES, autoLayout, gridStyle, tilesFor, wallSummary, indexLive,
  overlayBoxes, overlayShapes, clampConf, CONF_MIN, CONF_MAX, CONF_STEP,
  maskSource, validateSource, validateStreamId, suggestStreamId,
  detFeedState, detEntryStale, pictureProbeUrl, startGuardedPoll,
  rulesSignature,
} from '../wall.js';

//: Overlay poll rate. Detectors publish at 5 fps and the boxes are a position
//: indicator, not the picture; 500 ms is one request per second per wall
//: regardless of how many tiles are on it.
const OVERLAY_INTERVAL_MS = 500;
//: One overlay call may take at most this long before it is aborted; without
//: a bound, a hanging request would freeze the overlay clock's data forever
//: and the guarded poll would never fire again.
const OVERLAY_TIMEOUT_MS = 4000;
//: Rule shapes change only when someone saves them, but a wall that stays
//: open for days must still pick up saves made from another browser. A low
//: rate is enough: the overlay is not drawn from this response frame-by-frame.
const RULES_REFRESH_MS = 15000;
const LAYOUT_KEY = 'wall.tiles';

function readLayout() {
  const stored = Number(localStorage.getItem(LAYOUT_KEY));
  return LAYOUT_TILES.includes(stored) ? stored : 0; // 0 = auto
}

// ---------------------------------------------------------------- tile ------

//: How long a tile's picture may take to decode a frame before it is called
//: unreachable, and how often reachability is re-probed. The iframe onError
//: event never fires for a network failure (DNS, refused connection — the
//: element just stays black), so reachability is probed independently. The
//: probe must load a JPEG: live_url is an HTML page and an Image pointed at
//: it always errors, which used to mark healthy tiles unreachable (S2). The
//: probe therefore targets preview_url, falling back to the hub's same-origin
//: JPEG proxy; the iframe keeps showing live_url.
const PICTURE_TIMEOUT_MS = 6000;
const PICTURE_PROBE_MS = 15000;

function Tile({ tile, live, rules, now, detStale, onConf, onRemove, big }) {
  const boxes = overlayBoxes(live, now);
  const { zones, lines } = overlayShapes(rules);
  const [failed, setFailed] = useState(false);
  const [reason, setReason] = useState(null);

  // Periodic reachability probe for the live picture. A tile that is "online"
  // with a green dot but a black iframe is the worst reading on a wall: it
  // looks like an empty corridor instead of a broken one. The probe re-runs,
  // so a camera that comes back is restored without a reload.
  useEffect(() => {
    if (!tile.online || !tile.live_url) return undefined;
    const probeUrl = pictureProbeUrl(
      tile, api.streamPreviewUrl(tile.device_id, tile.stream_id));
    if (!probeUrl) return undefined;
    let dead = false;
    let img = null;
    const fail = (why) => {
      if (dead) return;
      setFailed(true);
      setReason(why);
    };
    const probe = () => {
      img = new Image();
      let settled = false;
      const timeout = setTimeout(() => {
        if (!settled) { settled = true; fail('wall.reason.timeout'); }
      }, PICTURE_TIMEOUT_MS);
      img.onload = () => {
        clearTimeout(timeout);
        if (settled || dead) return;
        settled = true;
        setFailed(false);
        setReason(null);
      };
      img.onerror = () => {
        clearTimeout(timeout);
        if (settled || dead) return;
        settled = true;
        fail('wall.reason.network');
      };
      img.src = probeUrl;
    };
    probe();
    const timer = setInterval(probe, PICTURE_PROBE_MS);
    return () => {
      dead = true;
      clearInterval(timer);
      if (img) { img.onload = null; img.onerror = null; }
    };
  }, [tile.online, tile.live_url, tile.preview_url, tile.device_id, tile.stream_id]);

  // An offline tile falls back to the hub's cached still: the last thing the
  // camera actually saw beats a black rectangle, as long as it is labelled.
  const src = tile.online && tile.live_url && !failed
    ? tile.live_url
    : api.streamPreviewUrl(tile.device_id, tile.stream_id);

  return html`
    <div class=${'tile' + (tile.online ? '' : ' tile-down') + (failed ? ' tile-unreachable' : '')} key=${tile.key}>
      <div class="tile-frame">
       <div class="tile-media" style=${'aspect-ratio:' + (tile.aspect || '16/9')}>
        ${tile.online && tile.live_url && !failed
          ? html`<iframe class="tile-live" src=${src} title=${tile.name}
                         loading="lazy" onError=${() => setFailed(true)}></iframe>`
          : html`<img class="tile-still" src=${src} alt=${tile.name}
                      onError=${(e) => { e.target.style.visibility = 'hidden'; }} />`}
        <svg class="tile-overlay" viewBox="0 0 100 100" preserveAspectRatio="none"
             aria-hidden="true">
          ${zones.map((z) => html`
            <polygon key=${z.id} class="ov-zone"
                     points=${z.points.map((p) => p.join(',')).join(' ')} />`)}
          ${lines.map((l) => html`
            <line key=${l.id} class="ov-line" x1=${l.x1} y1=${l.y1} x2=${l.x2} y2=${l.y2} />`)}
          ${boxes.map((b) => html`
            <rect key=${b.track_id} class="ov-box"
                  x=${b.left} y=${b.top} width=${b.width} height=${b.height} />`)}
        </svg>
        <div class="tile-tags">
          ${boxes.map((b) => html`
            <span class="ov-tag" key=${b.track_id}
                  style=${`left:${b.left}%;top:${b.top}%`}>
              #${b.track_id} · ${b.score.toFixed(2)}
            </span>`)}
        </div>
        ${detStale && tile.online && !failed ? html`
          <span class="det-stale-tag" role="status">
            ${Icon.warn({ size: 12 })} ${t('wall.detStaleTile')}
          </span>` : null}
       </div>
        ${!tile.online || failed ? html`
          <div class="tile-veil">
            <span>${Icon.warn({ size: 16 })} ${failed ? t('wall.unreachable') : t('wall.state.' + tile.state)}</span>
            ${failed
              ? html`<small>${t('wall.unreachableWhy', { reason: reason ? t(reason) : t('wall.reason.timeout') })}</small>`
              : html`<small>${t('wall.lastSnapshot')}</small>`}
          </div>` : null}
      </div>
      <footer class="tile-bar">
        <span class="tile-name" title=${tile.device_id + ' / ' + tile.stream_id}>
          <i class=${'dot ' + (tile.online ? 'dot-ok' : 'dot-bad')}></i>${tile.name}
        </span>
        <span class="tile-meta">
          ${tile.fps.toFixed(1)} fps${tile.decode === 'sw' ? ' · ' + t('wall.swDecode') : ''}
        </span>
        ${big && tile.conf_threshold !== null ? html`
          <${ConfSlider} tile=${tile} onConf=${onConf} />` : null}
        ${onRemove ? html`
          <button class="icon-btn" title=${t('wall.removeCamera')}
                  aria-label=${t('wall.removeCamera')}
                  onClick=${() => onRemove(tile)}>${Icon.trash({ size: 14 })}</button>` : null}
      </footer>
    </div>`;
}

// ------------------------------------------------------- confidence slider ---

export function ConfSlider({ tile, onConf }) {
  // Local while dragging, device value otherwise: showing the dragged value
  // after a failed save would leave the operator believing the site changed.
  const [dragging, setDragging] = useState(null);
  const [busy, setBusy] = useState(false);
  const value = dragging !== null ? dragging : tile.conf_threshold;

  const commitValue = async (raw) => {
    const next = clampConf(raw);
    setDragging(null);
    if (next === null || next === tile.conf_threshold) return;
    setBusy(true);
    try {
      await onConf(tile, next);
    } finally {
      setBusy(false);
    }
  };

  return html`
    <label class=${'conf' + (busy ? ' conf-busy' : '')}
           title=${t('wall.confHint')}>
      <span class="conf-label">${t('wall.conf')}</span>
      <input type="range" min=${CONF_MIN} max=${CONF_MAX} step=${CONF_STEP}
             value=${value} disabled=${busy}
             aria-label=${t('wall.confAria', { name: tile.name })}
             onInput=${(e) => setDragging(Number(e.target.value))}
             onChange=${(e) => commitValue(e.target.value)} />
      <output class="conf-value">${Number(value).toFixed(2)}</output>
    </label>`;
}

// ------------------------------------------------------ add-camera dialog ----

export function AddCameraDialog({ devices, onClose, onAdded }) {
  const targets = (devices || []).filter((d) => d.online);
  const [deviceId, setDeviceId] = useState(targets.length ? targets[0].device_id : '');
  const device = (devices || []).find((d) => d.device_id === deviceId);
  const existing = ((device && device.streams) || []).map((s) => s.stream_id);
  const [streamId, setStreamId] = useState(suggestStreamId(existing));
  const [source, setSource] = useState('');
  const [name, setName] = useState('');
  const [transport, setTransport] = useState('tcp');
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState(null);

  const idError = validateStreamId(streamId, existing);
  const sourceError = validateSource(source);
  const ready = !idError && !sourceError && deviceId && !busy;

  const submit = async () => {
    setBusy(true);
    setFailure(null);
    try {
      const body = { stream_id: streamId.trim(), source: source.trim(),
                     rtsp_transport: transport };
      if (name.trim()) body.name = name.trim();
      const res = await api.addStream(deviceId, body);
      toast(t('wall.addOk', { name: name.trim() || streamId }), 'ok');
      onAdded(res);
      onClose();
    } catch (e) {
      // The three outcomes read differently on purpose. A 504 says nothing
      // about the device, so the dialog stays open rather than claiming either
      // result (HUB_SPEC §4).
      setFailure(e.status === 504 ? t('wall.addTimeout')
        : e.status === 409 ? t('wall.addRefused', { reason: e.message })
          : e.message);
    } finally {
      setBusy(false);
    }
  };

  return html`
    <${Modal} title=${t('wall.addCamera')} onClose=${onClose} footer=${html`
      <button class="btn" onClick=${onClose}>${t('common.cancel')}</button>
      <button class="btn btn-primary" disabled=${!ready} onClick=${submit}>
        ${busy ? t('wall.adding') : t('wall.addConfirm')}
      </button>`}>
      ${!targets.length ? html`<p class="err-text">${t('wall.addNoDevice')}</p>` : null}
      <${Field} label=${t('wall.addDevice')} hint=${t('wall.addDeviceHint')}>
        <select value=${deviceId} onChange=${(e) => {
          setDeviceId(e.target.value);
          const next = (devices || []).find((d) => d.device_id === e.target.value);
          setStreamId(suggestStreamId(((next && next.streams) || []).map((s) => s.stream_id)));
        }}>
          ${targets.map((d) => html`
            <option value=${d.device_id} key=${d.device_id}>${d.device_id}</option>`)}
        </select>
      <//>
      <${Field} label=${t('wall.addSource')} hint=${t('wall.addSourceHint')}
                error=${source && sourceError ? t(sourceError) : null}>
        <input value=${source} placeholder="rtsp://admin:••••@192.168.1.64:554/Streaming/Channels/101"
               onInput=${(e) => setSource(e.target.value)} />
      <//>
      ${source && !sourceError ? html`
        <p class="hint-line">${t('wall.addMasked')} <code>${maskSource(source)}</code></p>` : null}
      <${Field} label=${t('wall.addName')} hint=${t('wall.addNameHint')}>
        <input value=${name} placeholder=${t('wall.addNamePlaceholder')}
               onInput=${(e) => setName(e.target.value)} />
      <//>
      <${Field} label=${t('wall.addStreamId')} hint=${t('wall.addStreamIdHint')}
                error=${idError ? t(idError) : null}>
        <input value=${streamId} onInput=${(e) => setStreamId(e.target.value)} />
      <//>
      <${Field} label=${t('wall.addTransport')} hint=${t('wall.addTransportHint')}>
        <select value=${transport} onChange=${(e) => setTransport(e.target.value)}>
          <option value="tcp">TCP</option>
          <option value="udp">UDP</option>
        </select>
      <//>
      ${failure ? html`<p class="err-text">${failure}</p>` : null}
    <//>`;
}

// ---------------------------------------------------------------- page ------

export function WallPage() {
  const st = useStore();
  const [chosen, setChosen] = useState(readLayout());
  const [live, setLive] = useState(new Map());
  const [rules, setRules] = useState({});
  const [now, setNow] = useState(Date.now());
  // Seeded with the mount time, not 0: the feed gets one stale window to
  // deliver before the wall calls it lost -- otherwise every page load would
  // flash "detection feed lost" until the first poll lands.
  const [detOkAt, setDetOkAt] = useState(() => Date.now());
  // Hub clock minus browser clock, learned on each successful poll. Box ages
  // are compared against hub timestamps (received_ms), so the overlay clock
  // must follow the hub, not the wall screen's possibly-skewed clock.
  const clockOffset = useRef(0);
  const [adding, setAdding] = useState(false);
  const [full, setFull] = useState(false);
  const rootRef = useRef(null);

  const devices = st.devices || [];
  const summary = wallSummary(devices);
  const tiles = chosen || autoLayout(summary.streams);
  const { visible, total } = tilesFor(devices, tiles);

  // Overlay poll. One request per tick for the whole wall, so the cost is flat
  // in the number of tiles (HUB_SPEC §4, GET /live). The poll is guarded: a
  // tick is skipped while the previous request is still in flight, each call
  // is aborted after OVERLAY_TIMEOUT_MS, and unmounting cancels the in-flight
  // request (S3 — a plain setInterval stacked hanging requests on slow links).
  useEffect(() => {
    const stop = startGuardedPoll(async (signal) => {
      try {
        const payload = await api.liveAll({ signal });
        const serverNow = payload.now_ms || Date.now();
        clockOffset.current = serverNow - Date.now();
        setLive(indexLive(payload));
        setDetOkAt(serverNow);
      } catch (e) {
        // Not silent: detOkAt stops advancing, so once the data ages past the
        // stale window the wall shows the "detection feed lost" pill and every
        // tile with old data gets a stale badge. The next success clears both.
      }
    }, { intervalMs: OVERLAY_INTERVAL_MS, timeoutMs: OVERLAY_TIMEOUT_MS });
    return stop;
  }, []);

  // The overlay clock advances on its own timer, NOT on poll success. Box
  // staleness is judged against this clock; the old code updated it only when
  // a poll succeeded, so a failing feed froze the clock and pinned the last
  // boxes on screen forever.
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now() + clockOffset.current), OVERLAY_INTERVAL_MS);
    return () => clearInterval(timer);
  }, []);

  // Rule shapes are re-polled at a low rate: a wall that stays open used to
  // keep drawing the zones as they were at page load, so rules saved from
  // another browser never reached this screen (S1). State is swapped only
  // when the payload actually changed, so quiet polls cost no re-render.
  const rulesSig = useRef('');
  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const res = await api.rules();
        if (!alive) return;
        const body = res.rules || res || {};
        const sig = rulesSignature(body);
        if (sig !== rulesSig.current) {
          rulesSig.current = sig;
          setRules(body);
        }
      } catch (e) { /* keep drawing the last known rules */ }
    };
    load();
    const timer = setInterval(load, RULES_REFRESH_MS);
    return () => { alive = false; clearInterval(timer); };
  }, [st.devices.length]);

  // Fullscreen for an HDMI screen: F toggles, Esc leaves. The listener is on
  // window rather than the container so the key works before anything is
  // focused -- an operator walking up to a wall-mounted screen has not clicked.
  const toggleFull = useCallback(() => {
    const node = rootRef.current;
    if (!document.fullscreenElement) {
      setFull(true);
      if (node && node.requestFullscreen) node.requestFullscreen().catch(() => {});
    } else {
      setFull(false);
      if (document.exitFullscreen) document.exitFullscreen().catch(() => {});
    }
  }, []);

  useEffect(() => {
    const onKey = (e) => {
      const tag = (e.target && e.target.tagName) || '';
      // Never steal the key from a field the operator is typing in.
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === 'f' || e.key === 'F') { e.preventDefault(); toggleFull(); }
      if (e.key === 'Escape' && full && !document.fullscreenElement) setFull(false);
    };
    const onFsChange = () => setFull(!!document.fullscreenElement);
    window.addEventListener('keydown', onKey);
    document.addEventListener('fullscreenchange', onFsChange);
    return () => {
      window.removeEventListener('keydown', onKey);
      document.removeEventListener('fullscreenchange', onFsChange);
    };
  }, [toggleFull, full]);

  const refreshDevices = async () => {
    try {
      const res = await api.devices();
      commit({ devices: Array.isArray(res) ? res : (res && res.devices) || [] });
    } catch (e) { /* the WS device.status push is the other path */ }
  };

  const onConf = async (tile, value) => {
    try {
      const res = await api.setConfThreshold(tile.device_id, tile.stream_id, value);
      // Render what the detector applied, not what was asked: they differ when
      // a platform clamps or rounds, and the slider must show the site's value.
      const applied = (res && res.applied && res.applied.conf_threshold) ?? value;
      toast(t('wall.confOk', { name: tile.name, value: Number(applied).toFixed(2) }), 'ok');
      await refreshDevices();
    } catch (e) {
      toast(e.status === 504 ? t('wall.confTimeout', { name: tile.name })
        : t('wall.confFailed', { name: tile.name, reason: e.message }), 'error');
      await refreshDevices();
    }
  };

  const onRemove = async (tile) => {
    if (!window.confirm(t('wall.removeConfirm', { name: tile.name }))) return;
    try {
      await api.removeStream(tile.device_id, tile.stream_id);
      toast(t('wall.removeOk', { name: tile.name }), 'ok');
    } catch (e) {
      toast(e.status === 504 ? t('wall.removeTimeout', { name: tile.name }) : e.message, 'error');
    }
    await refreshDevices();
  };

  const pickLayout = (value) => {
    setChosen(value);
    if (value) localStorage.setItem(LAYOUT_KEY, String(value));
    else localStorage.removeItem(LAYOUT_KEY);
  };

  const feed = detFeedState(live, now, detOkAt);

  return html`
    <div class=${'wall' + (full ? ' wall-full' : '')} ref=${rootRef}>
      <div class="wall-head">
        <div class="wall-summary">
          <span class="sum-big">${summary.live}<small>/${summary.streams}</small></span>
          <span class="sum-label">${t('wall.liveOf')}</span>
          ${feed === 'down' ? html`
            <span class="pill pill-bad" role="status">${t('wall.detDown')}</span>`
            : feed === 'stale' ? html`
              <span class="pill pill-warn" role="status">${t('wall.detStale')}</span>` : null}
          ${summary.down ? html`
            <span class="pill pill-bad">${t('wall.downCount', { n: summary.down })}</span>` : null}
          ${summary.sw_decode ? html`
            <span class="pill pill-warn">${t('wall.swCount', { n: summary.sw_decode })}</span>` : null}
          <span class="pill">${t('wall.fpsTotal', { n: summary.fps.toFixed(1) })}</span>
          ${total > tiles ? html`
            <span class="pill pill-warn">${t('wall.hidden', { n: total - tiles })}</span>` : null}
        </div>
        <div class="wall-actions">
          <div class="seg" role="group" aria-label=${t('wall.layout')}>
            <button class=${chosen === 0 ? 'on' : ''} onClick=${() => pickLayout(0)}
                    title=${t('wall.layoutAutoHint')}>${t('wall.layoutAuto')}</button>
            ${LAYOUT_TILES.map((n) => html`
              <button key=${n} class=${chosen === n ? 'on' : ''}
                      onClick=${() => pickLayout(n)}>${n}</button>`)}
          </div>
          <button class="btn" onClick=${() => setAdding(true)}>
            ${Icon.play({ size: 14 })} ${t('wall.addCamera')}
          </button>
          <button class="btn btn-primary" onClick=${toggleFull} title=${t('wall.fullHint')}>
            ${Icon.arrows({ size: 14 })} ${full ? t('wall.exitFull') : t('wall.enterFull')}
            <kbd>F</kbd>
          </button>
        </div>
      </div>
      <p class="wall-intro">${t('wall.intro')}</p>
      <details class="wall-legend" open>
        <summary>${t('wall.legendTitle')}</summary>
        <ul>
          <li><i class="sw sw-zone"></i>${t('wall.legendZone')}</li>
          <li><i class="sw sw-line"></i>${t('wall.legendLine')}</li>
          <li><i class="sw sw-box"></i>${t('wall.legendBox')}</li>
          <li><i class="sw sw-tag">#1 · 0.87</i>${t('wall.legendTag')}</li>
        </ul>
      </details>
      ${!visible.length
        ? html`<${Empty} text=${t('wall.empty')} />`
        : html`
          <div class="wall-grid" style=${gridStyle(tiles)}>
            ${visible.map((tile) => html`
              <${Tile} key=${tile.key} tile=${tile} big=${tiles <= 4}
                       live=${live.get(tile.key)} now=${now}
                       detStale=${feed === 'down' || detEntryStale(live.get(tile.key), now)}
                       rules=${(rules[tile.device_id] || {})[tile.stream_id]
                         && (rules[tile.device_id][tile.stream_id].body
                           || rules[tile.device_id][tile.stream_id])}
                       onConf=${onConf} onRemove=${full ? null : onRemove} />`)}
          </div>`}
      ${adding ? html`
        <${AddCameraDialog} devices=${devices} onClose=${() => setAdding(false)}
                            onAdded=${refreshDevices} />` : null}
    </div>`;
}
