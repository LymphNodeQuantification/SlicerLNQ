/**
 * LNQ Annotate (Steve, 2026-12-27): findings that stay apart, the list's size, keys 1-5, a drag
 * that never outlives its button, and saves that outlive the page. Real mouse and key events over
 * CDP (headless Chrome on HARNESS_CDP_PORT, default 9333; a tab of its own).
 *   - as the global threshold falls, the list only grows, and every finding keeps its key
 *   - the list is about 10 rows tall at least and about 20 at most (then it scrolls)
 *   - 4 (no shift) accepts the open finding with confidence 4 and opens the next one
 *   - a left-drag scroll that misses its mouse-up stops at the next move with no button down; the
 *     window losing focus or a press in the findings list ends a drag in a view
 *   - with --save --local-conf FILE, only against a LOCAL throwaway CouchDB (the test first proves
 *     the dev server uses it: _all_docs read directly and through the server must agree):
 *       Save & next leaves at once; the next case's page sends the save and says so; the server has it
 *       with the server's writes failing, Save keeps the save in the browser and shows the alert; a
 *       reload opens the case from the browser's copy; Retry, once writes work, sends it and the
 *       alert goes away
 *
 *   deno run -A --no-check web/test/annotate-saves.ts http://localhost:8792 [--case MED_LYMPH_025] [--save --local-conf FILE]
 */
const base = Deno.args[0] ?? "http://localhost:8792";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_025")!;
const doSave = Deno.args.includes("--save");
const localConf = arg("--local-conf");
const port = Deno.env.get("HARNESS_CDP_PORT") ?? "9333";

const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0, failPuts = false, failedPuts = 0;
// deno-lint-ignore no-explicit-any
const pending = new Map<number, (v: any) => void>();
const errors: string[] = [];
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.method === "Page.javascriptDialogOpening") {
    errors.push(`a dialog: ${m.params.type} "${m.params.message}"`);
    ws.send(JSON.stringify({ id: ++id, method: "Page.handleJavaScriptDialog", params: { accept: true } }));
  }
  if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails?.exception?.description ?? m.params.exceptionDetails?.text);
  if (m.method === "Fetch.requestPaused") {
    const rq = m.params.request;
    if (failPuts && rq.method === "PUT") { failedPuts++; ws.send(JSON.stringify({ id: ++id, method: "Fetch.failRequest", params: { requestId: m.params.requestId, errorReason: "ConnectionRefused" } })); }
    else ws.send(JSON.stringify({ id: ++id, method: "Fetch.continueRequest", params: { requestId: m.params.requestId } }));
  }
  if (m.id && pending.has(m.id)) { pending.get(m.id)!(m.result ?? m); pending.delete(m.id); }
};
await new Promise((r) => ws.onopen = r);
// deno-lint-ignore no-explicit-any
const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => { const m = ++id; ws.send(JSON.stringify({ id: m, method, params })); return new Promise((r) => pending.set(m, r)); };
const ev = async (expr: string) => { const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails)); return r.result?.value; };
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false });
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}`); if (!ok) fails++; };
const L = "globalThis.__lnqa";
const mouse = (type: string, x: number, y: number, o: { button?: string; buttons?: number; clickCount?: number } = {}) =>
  send("Input.dispatchMouseEvent", { type, x, y, button: o.button ?? (type === "mouseMoved" ? "none" : "left"), buttons: o.buttons ?? 0,
    clickCount: o.clickCount ?? (type === "mouseMoved" ? 0 : 1) });
const click = async (x: number, y: number) => { await mouse("mouseMoved", x, y); await mouse("mousePressed", x, y, { buttons: 1 }); await mouse("mouseReleased", x, y); };
const key = async (k: string) => {
  const code = /^[0-9]$/.test(k) ? `Digit${k}` : `Key${k.toUpperCase()}`;
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, windowsVirtualKeyCode: k.toUpperCase().charCodeAt(0), text: k });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, windowsVirtualKeyCode: k.toUpperCase().charCodeAt(0) });
  await sleep(300);
};
const rect = async (sel: string) => await ev(`(() => { const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height }; })()`) as { x: number; y: number; w: number; h: number };
/** A button's centre, scrolled into view first (the side panel scrolls on a short window). */
const button = async (sel: string) => {
  await ev(`document.querySelector(${JSON.stringify(sel)}).scrollIntoView({ block: "center" })`); await sleep(150);
  const r = await rect(sel);
  return [r.x + r.w / 2, r.y + r.h / 2] as const;
};
const waitFor = async (expr: string, ms: number) => { for (let t = 0; t < ms / 100; t++) { if (await ev(expr).catch(() => false)) return true; await sleep(100); } return false; };
const openCase = async (c: string) => {
  await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${c}&noprefetch` });
  await sleep(300);
  check(await waitFor("globalThis.__lnqa?.ready === true", 120_000), `${c} opens`);
  check(await waitFor(`${L}.basinsReady()`, 60_000), `${c}: every model's findings are listed (the basins arrived)`);
};
type Row = { key: string; status: string; id: number; confidence?: number };
const rowsNow = async () => await ev(`${L}.rows()`) as Row[];

try {
  // ── a LOCAL CouchDB only, for anything that writes ───────────────────────────
  if (doSave) {
    if (!localConf) throw new Error("--save needs --local-conf (the throwaway CouchDB's conf)");
    const conf = Object.fromEntries((await Deno.readTextFile(localConf)).split("\n").map((l) => l.trim()).filter((l) => l.includes("=") && !l.startsWith("#"))
      .map((l) => [l.slice(0, l.indexOf("=")), l.slice(l.indexOf("=") + 1).replace(/^["']|["']$/g, "")]));
    const url = conf.COUCH_URL;
    if (!url || !/^http:\/\/(127\.0\.0\.1|localhost)[:/]/.test(url)) throw new Error("--local-conf: COUCH_URL is not a local CouchDB; refusing to save");
    // the server's database must BE the local one: its _all_docs read directly and through the server
    // agree (the row count, and the first and last ids); nothing is written to find out
    const auth = { authorization: "Basic " + btoa(`admin:${conf.COUCHDB_ADMIN_PASSWORD}`) };
    const sig = async (get: (q: string) => Promise<Response>) => {
      const a = await (await get("_all_docs?limit=5")).json(), z = await (await get("_all_docs?limit=5&descending=true")).json();
      return JSON.stringify([a.total_rows, (a.rows ?? []).map((r: { id: string }) => r.id), (z.rows ?? []).map((r: { id: string }) => r.id)]);
    };
    const direct = await sig((q) => fetch(`${url.replace(/\/$/, "")}/lnq-dev/${q}`, { headers: auth }));
    const via = await sig((q) => fetch(`${base}/couch/${q}`)).catch(() => "unreachable");
    if (direct !== via || direct.startsWith("[undefined")) throw new Error(`${base} does not use the local CouchDB in ${localConf}: refusing to save`);
    const mark = JSON.parse(direct)[0] + " docs";
    console.log(`ok   ${base} uses the local CouchDB (${mark}, the same first and last ids read directly and through it)`);
  }

  await send("Page.navigate", { url: `${base}/lnq-annotate-worklist.html` });
  await sleep(1500);
  await ev(`new Promise((r) => { const q = indexedDB.deleteDatabase("lnq-annotate-outbox"); q.onsuccess = q.onerror = q.onblocked = () => r(true); })`);
  await openCase(caseId);

  // ── findings that stay apart: the list only grows as the threshold falls ──────
  await ev(`${L}.setTab(1)`); await sleep(500);
  let prev: string[] = [], grows = true, keeps = true;
  const counts: number[] = [];
  for (const p of [0.9, 0.5, 0.1, 0.01, 1e-3, 1e-4, 1e-5]) {
    await ev(`${L}.setThreshold(${p})`); await sleep(400);
    const keys = (await rowsNow()).filter((r) => r.status === "unset").map((r) => r.key);
    counts.push(keys.length);
    if (keys.length < prev.length) grows = false;
    if (!prev.every((k) => keys.includes(k))) keeps = false;
    prev = keys;
  }
  check(grows, `as the threshold falls the list only grows (${counts.join(" → ")})`);
  check(keeps, "…and every finding keeps its key (none merges into another)");

  // ── the list: ~10 rows tall at least, growing to ~20, then it scrolls ────────────
  await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 1300, deviceScaleFactor: 1, mobile: false }); await sleep(400);
  await ev(`${L}.setThreshold(1e-5)`); await sleep(400);
  const rowH = await ev(`document.querySelector('#c-body tr').getBoundingClientRect().height`) as number;
  const listRows = async () => await ev(`(() => { const e = document.getElementById('clist'); return { h: e.clientHeight, sh: e.scrollHeight, n: document.querySelectorAll('#c-body tr').length }; })()`) as { h: number; sh: number; n: number };
  const many = await listRows();
  check(many.n > 20 && Math.abs(many.h / rowH - 20) < 1.5 && many.sh > many.h + 1, `with ${many.n} rows the list is ~20 rows tall and scrolls (${(many.h / rowH).toFixed(1)} rows of ${rowH.toFixed(0)} px)`);
  await ev(`${L}.setThreshold(0.5)`); await sleep(400);
  const mid = await listRows();
  if (mid.n >= 10 && mid.n <= 20) check(Math.abs(mid.h / rowH - mid.n) < 1.5, `with ${mid.n} rows it grows to fit them (${(mid.h / rowH).toFixed(1)} rows)`);
  // a model with few findings: the list keeps ~10 rows of room
  let fewN = 99, fewH = 0;
  for (const t of [3, 0, 2]) {
    await ev(`${L}.setTab(${t})`); await sleep(400);
    await ev(`${L}.setThreshold(0.9995)`); await sleep(400);
    const r = await listRows();
    if (r.n < fewN) { fewN = r.n; fewH = r.h; }
    await ev(`${L}.setThreshold(0.5)`); await sleep(300);
    if (fewN < 10) break;
  }
  check(fewN < 10 && Math.abs(fewH / rowH - 10) < 1.5, `with ${fewN} rows it still has ~10 rows of room (${(fewH / rowH).toFixed(1)})`);
  await ev(`${L}.setTab(1)`); await sleep(400);
  // a shorter window: the list gives room back (down to ~10 rows) so Save stays in view
  await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false }); await sleep(400);
  await ev(`${L}.setThreshold(1e-5)`); await sleep(400);
  const short = await listRows();
  const saveVis = await ev(`(() => { const r = document.getElementById("save").getBoundingClientRect(); return r.bottom <= innerHeight && r.top >= 0; })()`);
  check(short.h / rowH >= 9 && short.h / rowH < 20 && saveVis, `in a 1000 px window the list is ${(short.h / rowH).toFixed(1)} rows and Save is in view`);
  await ev(`${L}.setThreshold(0.5)`); await sleep(400);

  // ── 4: accept with confidence 4, and the next finding opens ────────────────────
  let rows = await rowsNow();
  const firstUnset = rows.find((r) => r.status === "unset")!;
  const cell = await ev(`(() => { const r = document.querySelector('#c-body tr[data-key="${firstUnset.key}"] td:nth-child(3)').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()`) as number[];
  await click(cell[0], cell[1]); await sleep(500);
  check((await ev(`${L}.edit()?.key`)) === firstUnset.key, "a click on a row opens it");
  const n0 = await ev(`${L}.rv.decided.length`) as number;
  await key("4");
  const last = await ev(`(() => { const c = ${L}.rv.decided.at(-1); return c && { status: c.status, confidence: c.confidence, bit: c.anatomy }; })()`);
  check((await ev(`${L}.rv.decided.length`)) === n0 + 1 && last?.status === "accepted" && last?.confidence === 4 && last?.bit === 1,
    "4 accepts it, in its own class, with confidence 4");
  const nxt = await ev(`${L}.edit()`);
  check(!!nxt && nxt.key !== firstUnset.key && nxt.status === "unset", "…and the next unset finding opens");
  await send("Input.dispatchKeyEvent", { type: "rawKeyDown", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
  await sleep(300);
  await key("u"); await sleep(300);
  check((await ev(`${L}.rv.decided.length`)) === n0, "u (with nothing open) undoes it");

  // ── a drag never outlives its button ─────────────────────────────────────────
  await ev(`${L}.setTab("ct")`); await sleep(400);
  const v = await rect("#o-axial");
  const cx = v.x + v.w / 2, cy = v.y + v.h / 2;
  const offA = async () => (await ev(`${L}.offsets()`) as Record<string, number>).axial;
  // (1) the mouse-up never comes: the next move with no button down ends the drag
  let o0 = await offA();
  await mouse("mouseMoved", cx, cy);
  await mouse("mousePressed", cx, cy, { buttons: 1 });
  for (let k = 1; k <= 5; k++) await mouse("mouseMoved", cx, cy - 6 * k, { button: "left", buttons: 1 });
  let o1 = await offA();
  check(o1 !== o0, "a left-drag scrolls");
  await mouse("mouseMoved", cx, cy - 40, { buttons: 0 });           // no button down any more (the up was lost)
  o1 = await offA();
  for (let k = 1; k <= 5; k++) await mouse("mouseMoved", cx, cy - 40 - 10 * k, { buttons: 0 });
  check((await offA()) === o1, "a move with no button down ends a drag whose mouse-up was lost: hovering no longer scrolls");
  await mouse("mouseReleased", cx, cy - 90); await sleep(100);
  // (2) the window losing focus ends it (a pause and another spot: not a double-click)
  await sleep(600);
  o0 = await offA();
  await mouse("mouseMoved", cx + 30, cy);
  await mouse("mousePressed", cx + 30, cy, { buttons: 1 });
  await mouse("mouseMoved", cx + 30, cy - 20, { button: "left", buttons: 1 });
  check((await offA()) !== o0, "(another drag scrolls)");
  await ev(`globalThis.dispatchEvent(new Event("blur"))`);
  o1 = await offA();
  for (let k = 1; k <= 4; k++) await mouse("mouseMoved", cx + 30, cy - 20 - 10 * k, { button: "left", buttons: 1 });
  check((await offA()) === o1, "the window losing focus ends it");
  await mouse("mouseReleased", cx, cy - 60); await sleep(100);
  // (3) a press elsewhere (the findings list) ends it
  await ev(`${L}.setTab(1)`); await sleep(600);
  o0 = await offA();
  await mouse("mouseMoved", cx, cy);
  await mouse("mousePressed", cx, cy, { buttons: 1 });
  await mouse("mouseMoved", cx, cy - 20, { button: "left", buttons: 1 });
  check((await offA()) !== o0, "(a drag in the axial view scrolls)");
  await ev(`document.querySelector('#c-body tr').dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, button: 0, buttons: 1, pointerId: 7 }))`);
  o1 = await offA();
  for (let k = 1; k <= 4; k++) await mouse("mouseMoved", cx, cy - 20 - 10 * k, { button: "left", buttons: 1 });
  check((await offA()) === o1, "a press in the findings list ends it");
  await mouse("mouseReleased", cx, cy - 60); await sleep(100);

  if (doSave) {
    // ── Save & next: the next case's page sends the save ──────────────────────────
    rows = await rowsNow();
    const u = rows.find((r) => r.status === "unset")!;
    await ev(`${L}.openKey ? ${L}.openKey(${JSON.stringify(u.key)}) : null`);
    if (!(await ev(`${L}.edit()`))) {
      const c2 = await ev(`(() => { const r = document.querySelector('#c-body tr[data-key="${u.key}"] td:nth-child(3)').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()`) as number[];
      await click(c2[0], c2[1]); await sleep(500);
    }
    await key("2");
    const saved1 = await ev(`${L}.rv.decided.length`) as number;
    check(saved1 > 0, `a decision to save (${saved1})`);
    const nextId = await ev(`(() => { const cs = ${L}.cfg.cases; return cs[(cs.indexOf(${JSON.stringify(caseId)}) + 1) % cs.length]; })()`) as string;
    const t0 = performance.now();
    const [snx, sny] = await button("#save-next");
    await click(snx, sny);
    const left = await waitFor(`location.search.includes(${JSON.stringify(nextId)})`, 10_000);
    check(left, `Save & next leaves for ${nextId} at once (${Math.round(performance.now() - t0)} ms)`);
    if (!left) throw new Error("Save & next did not leave: stopping before the failure tests");
    check(await waitFor(`location.search.includes(${JSON.stringify(nextId)}) && globalThis.__lnqa?.ready === true`, 120_000), `${nextId} opens`);
    check(await waitFor(`/saved ✓/.test(document.getElementById("bg-save").textContent)`, 60_000),
      `…and says the previous case's save went through: "${await ev(`document.getElementById("bg-save").textContent`)}"`);
    const jobs = await ev(`${L}.outboxJobs()`) as { caseId: string; state: string; createdAt: string; written: { anatomy: string; projectId: string; written: string | null }[] }[];
    const j1 = jobs.find((j) => j.caseId === caseId);
    check(!!j1 && j1.state === "done" && j1.written.every((a) => a.written), `the job is done, every anatomy written (${j1?.written.map((a) => `${a.anatomy} ${a.written}`).join(", ")})`);
    let onServer = 0;
    for (const a of j1?.written ?? []) {
      const n = +(a.written ?? "v0").slice(1);
      const doc = await fetch(`${base}/couch/${encodeURIComponent(`annotation:lnqweb.${a.projectId.slice(8, 16)}.${caseId}.v${String(n).padStart(3, "0")}`)}`).then((r) => r.ok ? r.json() : null);
      if (doc && doc.timing?.saved_at === j1!.createdAt) onServer++;
    }
    check(onServer === (j1?.written.length ?? -1), `the server has all ${onServer} of them, with the save's time`);
    check(await ev(`document.getElementById("save-alert").hidden`) === true, "no alert");

    // ── the server's writes fail: kept in the browser, the alert, the browser's copy ─
    await ev(`${L}.setTab(1)`); await sleep(500);
    rows = await rowsNow();
    const u2 = rows.find((r) => r.status === "unset");
    if (u2) {
      const c3 = await ev(`(() => { const r = document.querySelector('#c-body tr[data-key="${u2.key}"] td:nth-child(3)').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()`) as number[];
      await click(c3[0], c3[1]); await sleep(500);
      await key("5");
    } else {
      await ev(`${L}.setComplete(1, true)`);
    }
    await send("Fetch.enable", { patterns: [{ urlPattern: "*/couch/*", requestStage: "Request" }] });
    failPuts = true;
    const [svx, svy] = await button("#save");
    await click(svx, svy);
    check(await waitFor(`document.getElementById("save-alert").hidden === false`, 30_000), `with the server's writes failing (${failedPuts} refused), the alert shows`);
    console.log(`     alert: ${await ev(`document.getElementById("save-alert").textContent`)}`);
    check(/kept in this browser/.test(await ev(`document.getElementById("save-state").textContent`)), "…and the save is kept in this browser");
    let j2 = (await ev(`${L}.outboxJobs()`) as { caseId: string; state: string }[]).find((j) => j.caseId === nextId);
    check(j2?.state === "failed", `its job is waiting (${j2?.state})`);
    const nDec = await ev(`${L}.rv.decided.length`) as number;
    await send("Page.reload", {});
    await sleep(500);
    check(await waitFor("globalThis.__lnqa?.ready === true", 120_000), "reloaded, still failing");
    check((await ev(`${L}.rv.decided.length`)) === nDec, `the case opens from the browser's copy (${nDec} decisions)`);
    check(/browser's copy/.test(await ev(`document.getElementById("save-state").textContent`)), `…and says so: "${await ev(`document.getElementById("save-state").textContent`)}"`);
    failPuts = false;
    await send("Fetch.disable");
    await waitFor(`document.getElementById("save-alert").hidden === false`, 15_000);
    const rb = await ev(`!!document.getElementById("save-retry")`);
    if (rb) { const [rx, ry] = await button("#save-retry"); await click(rx, ry); }
    check(await waitFor(`/saved ✓/.test(document.getElementById("bg-save").textContent)`, 60_000), "writes work again: Retry sends it");
    check(await waitFor(`document.getElementById("save-alert").hidden === true`, 5_000), "…and the alert goes away");
    j2 = (await ev(`${L}.outboxJobs()`) as { caseId: string; state: string }[]).find((j) => j.caseId === nextId);
    check(j2?.state === "done", "its job is done (kept as the case's local copy)");
  }
  check(errors.length === 0, `no page errors${errors.length ? `: ${errors.join(" | ")}` : ""}`);
} catch (e) {
  console.log(`FAIL ${(e as Error).message}`);
  fails++;
} finally {
  await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`).catch(() => {});
  ws.close();
}
console.log(fails ? `${fails} FAILED` : "all passed");
Deno.exit(fails ? 1 : 0);
