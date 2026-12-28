/**
 * LNQ Annotate v2, the per-model review, driven with real keys and mouse over CDP (headless Chrome
 * on HARNESS_CDP_PORT, default 9333):
 *   - a case opens on the CT tab with no overlays; ] goes to the first model tab
 *   - each model tab lists its clusters at its own threshold; the unset ones are outlined; moving
 *     the threshold changes the list
 *   - n opens the next unset cluster (marching ants); Enter accepts it and goes on; r rejects it
 *     and the rejection sticks (2026-12-23 bug: r used to ACCEPT a candidate); 4 accepts it as
 *     inguinal and the voxels are inguinal at once (2026-12-23 bug: no visible change)
 *   - u undoes a decision; the local threshold regrows and u (in the cluster) takes it back
 *   - a sphere brush paints; Esc stops the brush, Esc again drops the undecided changes
 *   - a click on probability no cluster covers adds a cluster; Accept the rest; Mark complete only
 *     with nothing unset; the Finish tab
 *   - with --save: saved to the server's database and every decision is back after a reload
 *
 *   deno run -A --no-check web/test/annotate-review.ts http://localhost:8792 [--case MED_LYMPH_047] [--save] [--shots DIR]
 *
 * --save writes to the server's database: give the dev server a LOCAL CouchDB (COUCH_URL in its conf).
 */
const base = Deno.args[0] ?? "http://localhost:8792";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_047")!;
const doSave = Deno.args.includes("--save");
const shots = arg("--shots");
const port = Deno.env.get("HARNESS_CDP_PORT") ?? "9333";

// ── CDP ──────────────────────────────────────────────────────────────────────
const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
let page = list.find((t: { type: string }) => t.type === "page");
if (!page) page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
// deno-lint-ignore no-explicit-any
const pending = new Map<number, (v: any) => void>();
const errors: string[] = [];
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.method === "Page.javascriptDialogOpening") ws.send(JSON.stringify({ id: 900000 + Math.floor(Math.random() * 1000), method: "Page.handleJavaScriptDialog", params: { accept: true } }));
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
const mouse = (type: string, x: number, y: number, o: { buttons?: number; clickCount?: number; modifiers?: number; at?: number } = {}) =>
  send("Input.dispatchMouseEvent", { type, x, y, button: type === "mouseMoved" && !o.buttons ? "none" : "left", buttons: o.buttons ?? 0,
    clickCount: o.clickCount ?? (type === "mouseMoved" ? 0 : 1), modifiers: o.modifiers ?? 0, timestamp: o.at ?? Date.now() / 1000 });
const drag = async (x0: number, y0: number, x1: number, y1: number, steps = 10) => {
  await mouse("mouseMoved", x0, y0); await mouse("mousePressed", x0, y0, { buttons: 1 });
  for (let k = 1; k <= steps; k++) await mouse("mouseMoved", x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps, { buttons: 1 });
  await mouse("mouseReleased", x1, y1);
};
const NAMED: Record<string, [string, number]> = { Escape: ["Escape", 27], Enter: ["Enter", 13], "]": ["BracketRight", 221], "[": ["BracketLeft", 219] };
const key = async (k: string) => {
  const nk = NAMED[k];
  const code = nk ? nk[0] : /^[0-9]$/.test(k) ? `Digit${k}` : `Key${k.toUpperCase()}`;
  const vk = nk ? nk[1] : k.toUpperCase().charCodeAt(0);
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, windowsVirtualKeyCode: vk, text: nk && k.length > 1 ? undefined : k });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, windowsVirtualKeyCode: vk });
  await sleep(150);
};
const snap = async (name: string) => { if (!shots) return; await sleep(400); const img = await send("Page.captureScreenshot", { format: "png" }); await Deno.writeFile(`${shots}/${name}.png`, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0))); };
const open = async () => {
  await ev("globalThis.__lnqa = undefined").catch(() => {});
  await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${caseId}&noprefetch` });
  for (let t = 0; t < 400 && !(await ev("globalThis.__lnqa?.ready === true").catch(() => false)); t++) await sleep(500);
  if (!(await ev("globalThis.__lnqa?.ready === true").catch(() => false))) throw new Error(`the page did not load: ${await ev("document.getElementById('status')?.textContent").catch(() => "?")}`);
  await sleep(800);
  await send("Runtime.evaluate", { expression: "document.body.focus()" });
};
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}`); if (!ok) fails++; };
const L = "globalThis.__lnqa";

// ── go ─────────────────────────────────────────────────────────────────────────
await open();
console.log(`${caseId}: ${await ev("document.getElementById('status').textContent")}`);
check(await ev(`${L}.tab()`) === "ct", "opens on the CT tab");
check(await ev(`${L}.st.seg.some((v) => v & 0x0f)`) === false, "nothing is accepted at the start (no seg0)");
await snap("01-ct");
// which model has the most clusters at p 0.5: work there
const counts = await ev(`[0,1,2,3].map((b) => ${L}.rv.progress(b).total)`) as number[];
const bit = counts.indexOf(Math.max(...counts));
console.log(`clusters per model at p 0.5: ${counts.join(" / ")} -> work in anatomy ${bit}`);
await key("]");
check(await ev(`${L}.tab()`) === 0, "] goes to the first model tab");
await ev(`${L}.setTab(${bit})`);
await sleep(300);
let rows = await ev(`${L}.rows()`) as { key: string; status: string; peakIjk: number[]; voxels: number; anatomy: number }[];
check(rows.length >= 3, `the tab lists its clusters (${rows.length})`);
check(rows.every((r) => r.status === "unset"), "all unset at first");
await ev(`${L}.sliceTo(${JSON.stringify(rows[0].peakIjk)})`);
await sleep(300);
check((await ev(`${L}.candLoops("axial")`)) > 0, "unset clusters are outlined on the slice");
await snap("02-tab");
// the threshold changes the list
const vol = (rs: { voxels: number }[]) => rs.reduce((s, r) => s + r.voxels, 0);
const n05 = rows.length, v05 = vol(rows);
await ev(`${L}.setThreshold(0.02)`); await sleep(800);
const r002 = await ev(`${L}.rows()`);
await ev(`${L}.setThreshold(0.5)`); await sleep(800);
rows = await ev(`${L}.rows()`);
// (the slider has 1000 steps, so "p 0.5" after a round trip is the nearest step, a hair off)
check(vol(r002) > v05 && rows.length === n05 && Math.abs(vol(rows) - v05) <= 0.01 * v05,
  `threshold p 0.02 lists ${r002.length} clusters, ${vol(r002)} voxels; back at p 0.5 ${rows.length}, ${vol(rows)} (~ ${v05})`);

// n opens, Enter accepts and goes on
await key("n");
let e = await ev(`${L}.edit()`);
check(!!e && e.status === "unset", "n opens the first unset cluster");
check((await ev(`${L}.antsLoops("axial")`)) > 0, "its extent has marching ants");
await snap("03-open");
const first = e.key;
await key("Enter");
let decided = await ev(`${L}.rv.decided.map((c) => ({ id: c.id, status: c.status, anatomy: c.anatomy, n: c.voxels.length, peak: c.peakIdx }))`);
check(decided.length === 1 && decided[0].status === "accepted" && decided[0].anatomy === bit, "Enter accepts it in its model's class");
check(await ev(`(() => { const c = ${L}.rv.decided[0]; let k = 0; for (const i of c.voxels) if (${L}.st.seg[i] & ${1 << bit}) k++; return k === c.voxels.length; })()`), "its voxels are in the label");
e = await ev(`${L}.edit()`);
check(!!e && e.key !== first && e.status === "unset", "and the next unset cluster opens");
// r rejects (and it sticks)
await key("r");
decided = await ev(`${L}.rv.decided.map((c) => ({ id: c.id, status: c.status, anatomy: c.anatomy }))`);
check(decided.length === 2 && decided[1].status === "rejected", "r rejects the open cluster (it used to accept a candidate)");
check(await ev(`(() => { const c = ${L}.rv.decided[1]; return [...c.voxels].every((i) => (${L}.st.seg[i] & 0x4f) === 0x40); })()`), "a rejected cluster's voxels are REJ only");
rows = await ev(`${L}.rows()`);
check(rows.filter((r) => r.status === "rejected").length === 1, "the list shows it as rejected");
// 3 (no shift): accept with confidence 3, then the next finding opens (Steve, 2026-12-27)
e = await ev(`${L}.edit()`);
await key("3");
decided = await ev(`${L}.rv.decided.map((c) => ({ id: c.id, status: c.status, anatomy: c.anatomy, confidence: c.confidence, key: c.key }))`);
const k3 = decided[decided.length - 1];
check(decided.length === 3 && k3.status === "accepted" && k3.anatomy === bit && k3.confidence === 3, "3 accepts the open finding in its own class with confidence 3");
const e3 = await ev(`${L}.edit()`);
check(!!e3 && e3.key !== e.key && e3.status === "unset", "…and the next unset finding opens");
// the editor's class button: accept as inguinal (or axillary when this IS inguinal): the voxels change class at once
const other = bit === 3 ? 0 : 3;
e = await ev(`${L}.edit()`);
await ev(`document.querySelectorAll("#e-class button")[${other}].click()`);
await sleep(200);
decided = await ev(`${L}.rv.decided.map((c) => ({ id: c.id, status: c.status, anatomy: c.anatomy, model: c.model }))`);
const re = decided[decided.length - 1];
check(re.status === "accepted" && re.anatomy === other, `its class button accepts it as anatomy ${other}`);
check(await ev(`(() => { const c = ${L}.rv.decided.at(-1); return [...c.voxels].every((i) => (${L}.st.seg[i] & 0x0f) === ${1 << other}); })()`), "its voxels are in the other class at once (reassign bug)");
rows = await ev(`${L}.rows()`);
check(rows.some((r) => r.status === "accepted" && r.anatomy === other), "this tab lists it as moved to the other class");
await ev(`${L}.setTab(${other})`); await sleep(300);
check((await ev(`${L}.rows()`)).some((r: { key: string }) => r.key === `c${re.id}`), "and the other class's tab lists it too");
await ev(`${L}.setTab(${bit})`); await sleep(300);
// u (no cluster open) undoes the last decision
await key("Escape");
check(!(await ev(`${L}.edit()`)), "Esc closes the open cluster without deciding");
await key("u");
check((await ev(`${L}.rv.decided.length`)) === 3, "u undoes the last decision");
check(await ev(`(() => { const c = ${L}.rows().find((r) => r.status === "unset"); return !!c; })()`), "it is unset again");
// the local threshold, and u inside the cluster
await key("n");
e = await ev(`${L}.edit()`);
const v0 = e.voxels;
await ev(`${L}.setExtent(0.01)`); await sleep(200);
const v1 = (await ev(`${L}.edit()`)).voxels;
check(v1 >= v0, `a lower local threshold grows it (${v0} -> ${v1} voxels)`);
await key("u");
check((await ev(`${L}.edit()`)).voxels === v0, "u in the cluster takes the threshold move back");
// paint with a sphere, Esc stops the brush, Esc again drops the changes
await ev(`${L}.setSphere(true)`);
await key("b");
check(await ev(`${L}.brush()`) === "paint", "b paints");
const pk = await ev(`${L}.st.ijkOf(${L}.rv.unset(${L}.st.slotOf(${bit})).list.find((c) => c.key === "${e.key}")?.peakIdx ?? 0)`);
await ev(`${L}.sliceTo(${JSON.stringify(pk)})`); await sleep(200);
const [sx, sy] = await ev(`${L}.screenOf("axial", ${JSON.stringify(pk)})`);
await drag(sx + 25, sy, sx + 45, sy);
e = await ev(`${L}.edit()`);
check(e.edited && e.locked && e.voxels > v0, `a sphere stroke adds to it (${v0} -> ${e.voxels}) and locks the threshold`);
await key("Escape");
check(await ev(`${L}.brush()`) === "none" && !!(await ev(`${L}.edit()`)), "Esc stops the brush, the cluster stays open");
await key("Escape");
check(!(await ev(`${L}.edit()`)), "Esc again closes it");
check((await ev(`${L}.rv.decided.length`)) === 3 && (await ev(`${L}.rows()`)).some((r: { key: string; status: string }) => r.key === e.key && r.status === "unset"),
  "the undecided changes are dropped");
// a click on probability below the threshold: on a listed finding's rim (its basin) it opens that
// finding with its local threshold lowered to take the click in; elsewhere it adds a finding there
const spot = await ev(`(() => { const st = ${L}.st, m = st.slotOf(${bit}), sp = st.sparse[m], thr = ${L}.rv.thr[m];
  for (let k = 0; k < sp.n; k += 7) { const i = sp.idx[k]; if (sp.code[k] > thr - 9000 && sp.code[k] < thr - 3000 && !(st.seg[i] & 0xdf)) return st.ijkOf(i); } return null; })()`);
if (spot) {
  const keys0 = (await ev(`${L}.rows()`) as { key: string }[]).map((r) => r.key);
  await ev(`${L}.clickIjk(${JSON.stringify(spot)})`); await sleep(300);
  e = await ev(`${L}.edit()`);
  const thrNow = await ev(`${L}.rv.thr[${L}.st.slotOf(${bit})]`);
  // (the click snaps to the strongest voxel within 3 mm: beside a finding, that is the finding itself)
  const listed = !!e && keys0.includes(e.key);
  check(!!e && e.voxels > 0 && (e.key.startsWith("added:") || listed),
    listed ? `a click on a listed finding's basin opens that finding (${e.code < thrNow ? "its local threshold lowered to take the click in" : "the click snapped into it"}; ${e.voxels} voxels)`
      : `a click below the threshold adds a finding there (${e?.voxels} voxels)`);
  await key("Escape");
} else console.log("SKIP no probability below the threshold outside clusters");
// Accept the rest, then Mark complete
const pg0 = await ev(`${L}.rv.progress(${bit})`);
check(!(await ev(`document.getElementById("b-complete").disabled === false`)), "Mark complete is disabled while clusters are unset");
await ev(`document.getElementById("b-accept-rest").click()`); await sleep(500);
const pg1 = await ev(`${L}.rv.progress(${bit})`);
check(pg1.unset === 0 && pg1.decided === pg0.total, `Accept the rest decides the remaining ${pg0.unset}`);
check(await ev(`document.getElementById("b-complete").disabled === false`), "Mark complete is enabled now");
await ev(`document.getElementById("b-complete").click()`);
check((await ev(`${L}.complete()`))[bit] === true, "marked complete");
await ev(`${L}.setTab("finish")`); await sleep(300);
check((await ev(`document.getElementById("sum-body").textContent`)).includes("✓"), "the Finish tab shows it complete");
await snap("04-finish");
check(await ev(`${L}.view3d.model`) === -1, "the Finish tab's 3D view shows the bones only");
await ev(`${L}.setTab(${bit})`); await sleep(300);
check(await ev(`${L}.view3d.model`) === await ev(`${L}.st.slotOf(${bit})`), "a model tab's 3D view shows that model");
check((await ev(`${L}.pick3d(0.5, 0.5)`)) !== undefined, "the 3D view picks");

if (doSave) {
  const want = await ev(`${L}.rv.decided.map((c) => [c.id, c.status, c.anatomy, c.voxels.length]).sort((a, b) => a[0] - b[0])`);
  const thr = await ev(`${L}.rv.thr.slice()`);
  await ev(`${L}.save(false)`); await sleep(500);
  const state = await ev(`document.getElementById("save-state").textContent`);
  check(state.startsWith("saved"), `saved: ${state}`);
  await open();
  const got = await ev(`${L}.rv.decided.map((c) => [c.id, c.status, c.anatomy, c.voxels.length]).sort((a, b) => a[0] - b[0])`);
  check(JSON.stringify(got) === JSON.stringify(want), `every decision is back after a reload (${got.length})`);
  check(JSON.stringify(await ev(`${L}.rv.thr.slice()`)) === JSON.stringify(thr), "the thresholds are back");
  check((await ev(`${L}.complete()`))[bit] === true, "complete is back");
  const lab = await ev(`(() => { const st = ${L}.st; let a = 0, r = 0; for (const c of ${L}.rv.decided) for (const i of c.voxels) { if (c.status === "accepted" && (st.seg[i] & (1 << c.anatomy))) a++; if (c.status === "rejected" && (st.seg[i] & 0x40)) r++; } return [a, r]; })()`);
  const tot = await ev(`(() => { let a = 0, r = 0; for (const c of ${L}.rv.decided) c.status === "accepted" ? a += c.voxels.length : r += c.voxels.length; return [a, r]; })()`);
  check(lab[0] === tot[0] && lab[1] === tot[1], "the label and the rejected mask are back voxel for voxel");
}

check(errors.length === 0, `no page exceptions${errors.length ? ": " + errors.join(" | ") : ""}`);
console.log(fails ? `${fails} FAILED` : "all passed");
ws.close();
Deno.exit(fails ? 1 : 0);
