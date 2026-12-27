/**
 * LNQ Annotate: the numbered steps, the editor's place, the mosaic and scrolling in mm (Steve,
 * 2026-12-27), with real mouse and key events over CDP (headless Chrome on HARNESS_CDP_PORT,
 * default 9333; a tab of its own). Nothing is saved.
 *   - the six steps are numbered 1: to 6:, in order; Next sits under them and names the next step;
 *     from 5 it is 6: Finish (Decisions is not a step), and at 6 it saves and opens the next case
 *   - the threshold is labelled GLOBAL; Rulers and Display start collapsed
 *   - opening a finding puts the editor under the list, and the list does not move
 *   - mosaic (Ax): one tile per row, in the list's order, each with its finding outlined; a click on
 *     a tile opens that finding and marks the tile; ↓ opens the next row and the mark follows
 *   - one wheel notch over a tile moves every tile one slice; a right-drag zooms them all; a
 *     shift-drag pans them all
 *   - left-drag scrolling is in mm: 100 px is 30 mm of tissue, in a tile and in every slice view
 *   - a real drag of the global threshold: the mosaic stays, its tiles keep their places while the
 *     pointer is down, then take the list's order
 *   - Esc closes the editor, then the mosaic; a double-click on a tile opens it in the views
 *   - Accept the rest asks nothing (no dialog); u undoes it
 *
 *   deno run -A --no-check web/test/annotate-mosaic.ts http://localhost:8795 [--case MED_LYMPH_001] [--shots DIR]
 */
const base = Deno.args[0] ?? "http://localhost:8795";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_001")!;
const shots = arg("--shots");
const port = Deno.env.get("HARNESS_CDP_PORT") ?? "9333";

const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0, dialogs = 0;
// deno-lint-ignore no-explicit-any
const pending = new Map<number, (v: any) => void>();
const errors: string[] = [];
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.method === "Page.javascriptDialogOpening") {
    dialogs++;
    ws.send(JSON.stringify({ id: 900000 + dialogs, method: "Page.handleJavaScriptDialog", params: { accept: true } }));
  }
  if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails?.exception?.description ?? m.params.exceptionDetails?.text);
  if (m.id && pending.has(m.id)) { pending.get(m.id)!(m.result ?? m); pending.delete(m.id); }
};
await new Promise((r) => ws.onopen = r);
// deno-lint-ignore no-explicit-any
const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => { const m = ++id; ws.send(JSON.stringify({ id: m, method, params })); return new Promise((r) => pending.set(m, r)); };
const ev = async (expr: string) => { const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails)); return r.result?.value; };
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 980, deviceScaleFactor: 1, mobile: false });
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}`); if (!ok) fails++; };
const L = "globalThis.__lnqa";
const snap = async (name: string) => {
  if (!shots) return;
  const img = await send("Page.captureScreenshot", { format: "png" });
  await Deno.writeFile(`${shots}/${name}.png`, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0)));
};
const BTN: Record<string, number> = { left: 1, right: 2, middle: 4 };
const mouse = (type: string, x: number, y: number, o: { button?: string; buttons?: number; clickCount?: number; modifiers?: number } = {}) =>
  send("Input.dispatchMouseEvent", { type, x, y, button: o.button ?? (type === "mouseMoved" ? "none" : "left"), buttons: o.buttons ?? 0,
    clickCount: o.clickCount ?? (type === "mouseMoved" ? 0 : 1), modifiers: o.modifiers ?? 0 });
const click = async (x: number, y: number, clickCount = 1) => {
  await mouse("mouseMoved", x, y);
  await mouse("mousePressed", x, y, { buttons: 1, clickCount });
  await mouse("mouseReleased", x, y, { clickCount });
};
/** A drag in steps (the button held), from (x0, y0) by (dx, dy). */
const drag = async (x0: number, y0: number, dx: number, dy: number, o: { button?: string; modifiers?: number; steps?: number; pause?: number } = {}) => {
  const button = o.button ?? "left", buttons = BTN[button], steps = o.steps ?? 10;
  await mouse("mouseMoved", x0, y0, { modifiers: o.modifiers });
  await mouse("mousePressed", x0, y0, { button, buttons, modifiers: o.modifiers });
  for (let k = 1; k <= steps; k++) {
    await mouse("mouseMoved", x0 + dx * k / steps, y0 + dy * k / steps, { button, buttons, modifiers: o.modifiers });
    if (o.pause) await sleep(o.pause);
  }
  await mouse("mouseReleased", x0 + dx, y0 + dy, { button, buttons: 0, modifiers: o.modifiers });
  await sleep(150);
};
const NAMED: Record<string, [string, number]> = { Escape: ["Escape", 27], ArrowDown: ["ArrowDown", 40], "]": ["BracketRight", 221] };
const key = async (k: string) => {
  const [code, vk] = NAMED[k] ?? [`Key${k.toUpperCase()}`, k.toUpperCase().charCodeAt(0)];
  const text = k.length === 1 ? k : undefined;
  await send("Input.dispatchKeyEvent", { type: text ? "keyDown" : "rawKeyDown", key: k, code, windowsVirtualKeyCode: vk, text });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, windowsVirtualKeyCode: vk });
  await sleep(250);
};
const rect = async (sel: string) => await ev(`(() => { const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height, b: r.bottom }; })()`) as { x: number; y: number; w: number; h: number; b: number };
type Row = { key: string; status: string };
const rowsNow = async () => await ev(`${L}.rows()`) as Row[];
type Mos = { orient: string; keys: string[]; k: number; fovMm: number; pan: { panU: number; panV: number }; cur: string[] } | null;
const mos = async () => await ev(`${L}.mosaic()`) as Mos;
const tileAt = async (k: string) => await ev(`${L}.tileAt(${JSON.stringify(k)})`) as [number, number, number];

try {
  await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${caseId}&noprefetch` });
  for (let t = 0; t < 600 && !(await ev("globalThis.__lnqa?.ready === true").catch(() => false)); t++) await sleep(100);
  await ev(`${L}.ctDone()`); await sleep(500);
  const sp = await ev(`${L}.st.spacing`) as number[];

  // ── the steps ─────────────────────────────────────────────────────────────
  const names = await ev(`[...document.querySelectorAll('#tabs button .tn')].map((e) => e.textContent.trim())`) as string[];
  check(names.length === 6 && names.every((n, k) => n.startsWith(`${k + 1}:`)), `six numbered steps: ${names.join(" | ")}`);
  const nextText = async () => (await ev(`document.getElementById("b-next").textContent`) as string).trim();
  check(/^Next ▸ 2: /.test(await nextText()), `Next, under the steps, names step 2: "${await nextText()}"`);
  const nav = await rect("#tabs"), nb = await rect("#b-next");
  check(nb.y >= nav.b && nb.y - nav.b < 20, "…and sits just below them");
  // (never click it unless it names a step: at step 6 it would save)
  if (!/^Next ▸ 2: /.test(await nextText())) throw new Error("Next does not name step 2: not clicking it");
  const n1 = await rect("#b-next");
  await click(n1.x + 20, n1.y + n1.h / 2); await sleep(400);
  check(await ev(`${L}.tab()`) === 0, "Next goes to step 2 (the first model)");
  await ev(`${L}.setTab(3)`); await sleep(300);
  check(/^Next ▸ 6: Finish/.test(await nextText()), `from step 5, Next is step 6: "${await nextText()}"`);
  await key("]");
  check(await ev(`${L}.tab()`) === "finish", "] from step 5 goes to Finish (the Decisions tab is not a step)");
  check(/^Save & next case/.test(await nextText()), `at step 6, Next saves and opens the next case: "${await nextText()}"`);

  // ── labels, collapsed sections ──────────────────────────────────────────────
  await ev(`${L}.setTab(1)`); await sleep(600);
  check((await ev(`document.querySelector('#pane-model .glob').textContent`)) === "GLOBAL", "the model's threshold is labelled GLOBAL");
  check((await ev(`document.getElementById('sec-rulers').open`)) === false && (await ev(`document.getElementById('sec-display').open`)) === false,
    "Rulers and Display start collapsed");

  // ── the editor opens under the list; the list stays where it is ──────────────
  const rows = await rowsNow();
  check(rows.length >= 4, `${rows.length} findings listed`);
  const list0 = await rect("#clist");
  const r1 = await ev(`(() => { const r = document.querySelector('#c-body tr[data-key="${rows[1].key}"] td:nth-child(3)').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()`) as number[];
  await click(r1[0], r1[1]); await sleep(500);
  const list1 = await rect("#clist"), box = await rect("#edit-box");
  check((await ev(`${L}.edit()?.key`)) === rows[1].key, "a click on a row opens it");
  check(Math.abs(list1.y - list0.y) < 0.5, `the list did not move (top ${list0.y} -> ${list1.y})`);
  check(box.y > list1.b, "the editor is under the list");
  await snap("mosaic-0-editor");
  await key("Escape");

  // ── the mosaic ──────────────────────────────────────────────────────────────
  const ax = await rect('#pane-model button[data-mosaic="axial"]');
  await click(ax.x + ax.w / 2, ax.y + ax.h / 2); await sleep(900);
  let m = await mos();
  const rowsM = await rowsNow();
  check(m?.orient === "axial" && JSON.stringify(m.keys) === JSON.stringify(rowsM.map((r) => r.key)), `Ax: one tile per row, in the list's order (${m?.keys.length} tiles)`);
  const loops = await ev(`${L}.tileLoops()`) as number[];
  check(loops.length === rowsM.length && loops.every((n) => n > 0), `each tile shows its own finding outlined (${loops.join(",")})`);
  check(await ev(`document.querySelector('#pane-model button[data-mosaic="axial"]').classList.contains("on")`), "the Ax button is on");
  await snap("mosaic-1-axial");
  // a click on a tile opens that finding
  let [tx, ty] = await tileAt(rowsM[2].key);
  await click(tx, ty); await sleep(500);
  check((await ev(`${L}.edit()?.key`)) === rowsM[2].key, "a click on a tile opens its finding");
  m = await mos();
  check(JSON.stringify(m?.cur) === JSON.stringify([rowsM[2].key]), "…and marks that tile");
  check(await ev(`document.body.classList.contains("editing")`), "…and the editor is open");
  await key("ArrowDown"); await sleep(300);
  m = await mos();
  check((await ev(`${L}.edit()?.key`)) === rowsM[3].key && JSON.stringify(m?.cur) === JSON.stringify([rowsM[3].key]), "↓ opens the next row; the mark follows");
  await snap("mosaic-2-open");

  // ── the shared view: wheel, zoom, pan ─────────────────────────────────────
  [tx, ty] = await tileAt(rowsM[0].key);
  const k0 = m!.k;
  await mouse("mouseMoved", tx, ty);
  await send("Input.dispatchMouseEvent", { type: "mouseWheel", x: tx, y: ty, deltaX: 0, deltaY: -100 });
  await sleep(300);
  m = await mos();
  check(Math.abs(m!.k - k0) === 1, `one wheel notch over a tile: every tile one slice (${k0} -> ${m!.k})`);
  const f0 = m!.fovMm;
  await drag(tx, ty, 0, 60, { button: "right" });
  m = await mos();
  check(m!.fovMm < f0 * 0.9, `a right-drag down zooms every tile in (${f0.toFixed(1)} -> ${m!.fovMm.toFixed(1)} mm)`);
  const pan0 = m!.pan;
  await drag(tx, ty, 40, 0, { modifiers: 8 });
  m = await mos();
  check(Math.abs(m!.pan.panU - pan0.panU) > 1, `a shift-drag pans every tile (${pan0.panU.toFixed(1)} -> ${m!.pan.panU.toFixed(1)} mm)`);
  await snap("mosaic-3-zoomed");

  // ── left-drag scrolling, in mm ────────────────────────────────────────────
  await key("Escape");                                     // the editor
  await ev(`${L}.setMosaic(null)`); await ev(`${L}.setMosaic("axial")`); await sleep(500);
  [tx, ty] = await tileAt(rowsM[0].key);
  await drag(tx, ty + 60, 0, -100, { steps: 20 });
  m = await mos();
  const mmT = Math.abs(m!.k) * sp[2];
  check(Math.abs(mmT - 30) <= sp[2] + 0.01, `a 100 px left-drag in a tile: ${Math.abs(m!.k)} slices × ${sp[2].toFixed(2)} mm = ${mmT.toFixed(1)} mm (30 wanted)`);
  await ev(`${L}.setMosaic(null)`); await sleep(400);
  for (const [o, a] of [["axial", 2], ["coronal", 1], ["sagittal", 0]] as const) {
    const c = await rect(`#o-${o}`);
    const s0 = await ev(`${L}.sliceIndexOf("${o}")`) as number;
    await drag(c.x + c.w * 0.3, c.y + c.h * 0.6, 0, -100, { steps: 20 });
    const s1 = await ev(`${L}.sliceIndexOf("${o}")`) as number;
    const mm = Math.abs(s1 - s0) * sp[a];
    check(Math.abs(mm - 30) <= sp[a] + 0.01, `a 100 px left-drag in the ${o} view: ${Math.abs(s1 - s0)} slices × ${sp[a].toFixed(2)} mm = ${mm.toFixed(1)} mm`);
  }
  check((await ev(`${L}.edit()`)) === null, "…and the drags opened nothing");

  // ── a real drag of the global threshold, the mosaic on ─────────────────────
  await ev(`${L}.setMosaic("axial")`); await sleep(400);
  const before = (await mos())!.keys;
  const thr = await rect("#thr");
  const val = await ev(`+document.getElementById("thr").value / +document.getElementById("thr").max`) as number;
  const x0 = thr.x + 8 + val * (thr.w - 16), y0 = thr.y + thr.h / 2;
  await mouse("mouseMoved", x0, y0);
  await mouse("mousePressed", x0, y0, { buttons: 1 });
  for (let k = 1; k <= 8; k++) { await mouse("mouseMoved", x0 - k * 12, y0, { button: "left", buttons: 1 }); await sleep(120); }
  await sleep(300);
  const during = (await mos())!, held = await ev(`${L}.thrHeld()`);
  const kept = before.filter((k) => during.keys.includes(k));
  const pDuring = await ev(`${L}.threshold()`) as number;
  check(pDuring < 0.4, `the drag moved the global threshold (p ≥ ${pDuring.toFixed(4)})`);
  check(!!during && held === true, `while it is dragged the mosaic stays (${before.length} -> ${during.keys.length} tiles)`);
  check(JSON.stringify(during.keys.slice(0, kept.length)) === JSON.stringify(kept), `…its tiles keep their places (${kept.length} kept, ${during.keys.length - kept.length} new at the end)`);
  await snap("mosaic-4-dragging");
  await mouse("mouseReleased", x0 - 96, y0, { buttons: 0 }); await sleep(600);
  const after = (await mos())!, rowsA = await rowsNow();
  check(JSON.stringify(after.keys) === JSON.stringify(rowsA.map((r) => r.key)) && !(await ev(`${L}.thrHeld()`)), "released: the tiles take the list's order");

  // ── Esc, double-click ─────────────────────────────────────────────────────
  [tx, ty] = await tileAt(rowsA[1].key);
  await click(tx, ty); await sleep(400);
  await key("Escape");
  check((await ev(`${L}.edit()`)) === null && (await mos()) !== null, "Esc closes the editor first (the mosaic stays)");
  await key("Escape");
  check((await mos()) === null, "…then the mosaic");
  await ev(`${L}.setMosaic("coronal")`); await sleep(500);
  [tx, ty] = await tileAt(rowsA[1].key);
  await click(tx, ty, 1); await sleep(80); await click(tx, ty, 2); await sleep(600);
  check((await mos()) === null && (await ev(`${L}.edit()?.key`)) === rowsA[1].key, "a double-click on a tile opens that finding in the views");
  await key("Escape");

  // ── Accept the rest: no question ──────────────────────────────────────────
  const d0 = dialogs, nUnset = (await rowsNow()).filter((r) => r.status === "unset").length;
  const ar = await rect("#b-accept-rest");
  await click(ar.x + ar.w / 2, ar.y + ar.h / 2); await sleep(600);
  const rowsB = await rowsNow();
  check(dialogs === d0, "Accept the rest asks nothing");
  check(nUnset > 0 && rowsB.every((r) => r.status === "accepted"), `…and accepts them all (${nUnset})`);
  await key("u"); await sleep(400);
  check((await rowsNow()).filter((r) => r.status === "unset").length === nUnset, "u undoes it");
} finally {
  if (errors.length) { console.log("page errors:", errors); fails++; }
  console.log(fails ? `${fails} FAILED` : "all passed");
  await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`).catch(() => {});
  ws.close();
  Deno.exit(fails ? 1 : 0);
}
