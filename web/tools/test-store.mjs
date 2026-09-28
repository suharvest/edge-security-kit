// Unit tests for the in-browser alert list bound (store.js ALERT_CAP).
// Run: node web/tools/test-store.mjs
//
// The server prunes alerts by retention; nothing pruned the browser, so a
// wall-mounted screen receiving pushes for days grew the list without limit.
// These stubs stand in for the browser globals i18n.js touches at import time,
// so the store can load under plain node.
globalThis.localStorage = { getItem: () => null, setItem: () => {} };
Object.defineProperty(globalThis, 'navigator', { value: { language: 'zh' }, configurable: true });
globalThis.document = { documentElement: {} };

const assert = (await import('node:assert/strict')).default;
const store = await import('../dist/js/store.js');
const { getState, setAlerts, upsertAlert, ALERT_CAP } = store;

let n = 0;
const ok = (name) => { n += 1; console.log('  ok', name); };

const row = (id) => ({ id, state: 'new', device_id: 'dev', stream_id: 'cam-0' });

{
  const rows = [];
  for (let i = 1; i <= ALERT_CAP + 50; i += 1) rows.push(row(i));
  setAlerts(rows);
  const alerts = getState().alerts;
  assert.equal(alerts.length, ALERT_CAP);
  // Newest-first order is preserved and the OLDEST rows are the ones dropped.
  assert.equal(alerts[0].id, ALERT_CAP + 50);
  assert.equal(alerts[alerts.length - 1].id, 51);
  assert.equal(getState().lastAlertId, ALERT_CAP + 50);
  ok('a bulk load over the cap keeps the newest rows and drops the oldest');
}
{
  setAlerts([row(1)]);
  for (let i = 2; i <= ALERT_CAP + 20; i += 1) upsertAlert(row(i));
  const alerts = getState().alerts;
  assert.equal(alerts.length, ALERT_CAP);
  assert.equal(alerts[0].id, ALERT_CAP + 20);
  assert.ok(!alerts.some((a) => a.id === 1), 'the oldest push was evicted');
  ok('steady pushes over the cap evict the oldest, never grow unbounded');
}
{
  // Updating an existing row must never trip the cap logic or duplicate it.
  setAlerts([row(1), row(2)]);
  assert.equal(upsertAlert(Object.assign(row(2), { state: 'acked' })), 'update');
  assert.equal(getState().alerts.length, 2);
  assert.equal(getState().alerts.find((a) => a.id === 2).state, 'acked');
  ok('updates still merge in place under the cap');
}
{
  // Rows inside an open undo window survive past the cap: Undo must not lose
  // the rows it is about to restore.
  setAlerts([row(1)]);
  getState().undo = { kind: 'ack', ids: [1], deadline: Date.now() + 5000, prev: new Map(), timer: null };
  for (let i = 2; i <= ALERT_CAP + 10; i += 1) upsertAlert(row(i));
  const alerts = getState().alerts;
  assert.ok(alerts.some((a) => a.id === 1), 'the row in the undo window was kept');
  assert.ok(alerts.length <= ALERT_CAP + 1);
  getState().undo = null;
  ok('a row in the undo window is kept past the cap');
}

console.log(`\n${n} store assertions passed`);
