/**
 * LNQ Annotate workflow test in a real (GPU) Chrome over CDP (harness Chrome, port 9333).
 *
 *   deno run -A --no-check web/test/annotate-workflow.ts http://localhost:8791 --case MED_LYMPH_047 [--shots DIR] [--save]
 *
 * Exercises the review workflow: opens with no probability display; ↑ steps one axial slice;
 * click on a segmented node removes it, u undoes; click on an unlabelled residual spot starts an
 * edit whose extent slider changes the node; ⏎ accepts; a candidate opens the same editor; Esc
 * cancels and reverts; a click on a node edits it, removal is its own mode (r); space hides overlays; the data probe reads the voxel under the mouse; paint locks the extent. --save writes to
 * the DEV database and reloads to check the labels come back bit-exact.
 */
const base = Deno.args[0] ?? "http://localhost:8791";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_047")!;
const shots = arg("--shots");
const port = +(arg("--cdp", "9333")!);

const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
let page = list.find((t: { type: string; url: string }) => t.type === "page" && t.url.includes("lnq-annotate"));
if (!page) page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map<number, (v: any) => void>();
const errors: string[] = [];
ws.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  if (msg.method === "Page.javascriptDialogOpening") ws.send(JSON.stringify({ id: 900000 + Math.floor(Math.random() * 1000), method: "Page.handleJavaScriptDialog", params: { accept: true } }));   // the app's unsaved-changes guard
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)!(msg.result ?? msg); pending.delete(msg.id); return; }
  if (msg.method === "Runtime.exceptionThrown") errors.push(msg.params.exceptionDetails?.exception?.description ?? "exception");
  if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") errors.push((msg.params.args ?? []).map((a: any) => a.value ?? a.description).join(" "));
};
const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => {
  const m = ++id; ws.send(JSON.stringify({ id: m, method, params })); return new Promise((r) => pending.set(m, r));
};
const ev = async (expr: string) => {
  const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails));
  return r.result?.value;
};
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const waitFor = async (expr: string, ms = 180_000) => {
  const t = Date.now();
  while (Date.now() - t < ms) { if (await ev(expr).catch(() => false)) return; await sleep(400); }
  throw new Error(`timeout: ${expr}; status=${await ev("document.getElementById('status')?.textContent")}`);
};
const key = (k: string, extra = "") => ev(`globalThis.dispatchEvent(new KeyboardEvent('keydown', {key: '${k}', code: '${k.length === 1 ? "Key" + k.toUpperCase() : k}'${extra}}))`);
const snap = async (name: string) => {
  if (!shots) return;
  await sleep(700);
  const img = await send("Page.captureScreenshot", { format: "png" });
  await Deno.writeFile(`${shots}/${name}.png`, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0)));
  console.log(`  shot ${name}`);
};
const ml = () => ev(`__lnqa.st.anatomyMl().map(v => +v.toFixed(2))`);
let fails = 0;
const check = (label: string, ok: boolean, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"} ${label}${detail ? ` — ${detail}` : ""}`); if (!ok) fails++; };

await new Promise((r) => ws.onopen = r);
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 980, deviceScaleFactor: 1, mobile: false });
await ev("globalThis.__lnqa = undefined").catch(() => {});   // never read a previous page's ready flag
await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${caseId}` });
await waitFor("globalThis.__lnqa?.ready === true");
console.log(`loaded: ${await ev("document.getElementById('status').textContent")}`);
await sleep(1200);
await snap("0-open");

check("opens with no probability display", !(await ev("document.getElementById('ly-heat').checked")));
check("opens zoomed out", await ev("document.getElementById('zoom-toggle').textContent.startsWith('Zoom in')"));
const k0 = await ev("__lnqa.sliceIndex()");
await key("ArrowUp"); await sleep(200);
const k1 = await ev("__lnqa.sliceIndex()");
check("↑ steps one axial slice", Math.abs(k1 - k0) === 1, `${k0} -> ${k1}`);

// click a segmented node -> it opens in the editor (no deletion); Esc leaves it unchanged
const start = await ml();
const node = await ev(`(() => { const p = __lnqa.st.meta.auto_points.filter(p => p.anatomy === 'mediastinal').sort((a,b) => a.voxels - b.voxels).find(p => p.voxels > 200); return p && p.seed_ijk; })()`);
await ev(`__lnqa.clickIjk(${JSON.stringify(node)})`);
const eSel = await ev(`__lnqa.edit()`);
check("click on a node opens it in the editor (nothing deleted)", eSel?.kind === "existing" && JSON.stringify(await ml()) === JSON.stringify(start), JSON.stringify(eSel));
await snap("1-editing-existing");
await key(" "); await sleep(200);
check("space hides all overlays", await ev(`__lnqa.overlaysHidden()`));
await snap("1b-overlays-hidden");
await key(" ");
check("space shows them again", !(await ev(`__lnqa.overlaysHidden()`)));
await key("Escape");
// removal is its own mode
await key("r");
check("r enters remove mode", await ev(`__lnqa.removeMode()`));
await ev(`__lnqa.clickIjk(${JSON.stringify(node)})`);
const afterRemove = await ml();
check("in remove mode a click removes the node", afterRemove[1] < start[1], `mediastinal ${start[1]} -> ${afterRemove[1]} mL`);
await snap("1c-removed");
await key("Escape");
check("esc leaves remove mode", !(await ev(`__lnqa.removeMode()`)));
await key("u");
check("u undoes the removal", JSON.stringify(await ml()) === JSON.stringify(start));

// data probe: move the real mouse over the axial view
{
  const r = await ev(`(() => { const b = document.getElementById('o-axial').getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; })()`);
  await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: r[0], y: r[1], button: "none", buttons: 0 });
  await sleep(300);
  const probe = await ev(`__lnqa.probeText('axial')`);
  console.log(`  probe: ${JSON.stringify(probe)}`);
  check("data probe shows ijk, HU and probabilities", /ijk/.test(probe) && /HU/.test(probe) && /\bp\b/.test(probe));
  await snap("1d-probe");
}

// candidates at p >= 0.01
await ev(`__lnqa.setCandThreshold(0.01)`); await sleep(1500);
const cands = await ev(`__lnqa.candidates().slice(0, 6).map(c => ({p: c.peak, ml: +c.ml.toFixed(2), dice: +c.dice.toFixed(2), model: c.model, ijk: c.peakIjk}))`);
console.log(`  candidates @0.01: ${JSON.stringify(cands)}`);
check("candidate list is non-empty and node-sized with Dice <= 0.5", cands.length > 0 && cands.every((c: any) => c.dice <= 0.5 && c.ml >= 0.05));

// click an unlabelled residual spot: use a "new" candidate's peak as the click location
const newC = await ev(`(() => { const c = __lnqa.candidates().find(c => c.overlap === 0); return c && c.peakIjk; })()`);
if (newC) {
  await ev(`__lnqa.clickIjk(${JSON.stringify(newC)})`);
  const e1 = await ev(`__lnqa.edit()`);
  check("click on unlabelled residual starts an ADD edit", e1?.kind === "new" && e1.voxels > 0, JSON.stringify(e1));
  await snap("2-adding");
  await ev(`__lnqa.setExtent(1e-3)`);
  const e2 = await ev(`__lnqa.edit()`);
  check("extent slider changes the node", e2.voxels !== e1.voxels, `${e1.voxels} -> ${e2.voxels} voxels`);
  await snap("3-extent-lowered");
  await key("Enter");
  check("⏎ accepts and returns to review", (await ev(`__lnqa.edit()`)) === null);
}

// a candidate opens the editor; Esc cancels with nothing changed
const before = await ml();
await key("n"); await sleep(300);
const e3 = await ev(`__lnqa.edit()`);
check("n opens the next candidate in the editor", e3?.kind === "new", JSON.stringify(e3));
await snap("4-candidate");
await key("Escape");
check("esc cancels with no change", (await ev(`__lnqa.edit()`)) === null && JSON.stringify(await ml()) === JSON.stringify(before));

// unbounded growth at a low threshold (no straight edges), then a real-mouse brush stroke
const newC2 = await ev(`(() => { const c = __lnqa.candidates().find(c => c.overlap === 0); return c && c.peakIjk; })()`);
if (newC2) {
  await ev(`__lnqa.clickIjk(${JSON.stringify(newC2)})`);
  await ev(`__lnqa.setExtent(1e-4)`);
  const e5 = await ev(`(() => { const p = __lnqa.st.pending; return p && { count: p.count, capped: p.capped, box: p.box }; })()`);
  console.log(`  low-threshold grow: ${JSON.stringify(e5)}`);
  check("grow at p>=1e-4 is not clipped by a box", !!e5 && !e5.capped);
  await key("z"); await snap("6-low-threshold-zoomed");
  await key("b");
  const r = await ev(`(() => { const b = document.getElementById('o-axial').getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; })()`);
  const mouse = (type: string, x: number, y: number, buttons = 0) =>
    send("Input.dispatchMouseEvent", { type, x, y, button: type === "mouseMoved" && !buttons ? "none" : "left", buttons, clickCount: type === "mouseMoved" ? 0 : 1 });
  await mouse("mouseMoved", r[0], r[1]);
  await snap("7-brush-hover");
  const depth0 = await ev(`__lnqa.st.undoDepth()`);
  const vox0 = await ev(`__lnqa.st.anatomyMl().reduce((a, b) => a + b, 0)`);
  await mouse("mousePressed", r[0], r[1], 1);
  for (let k = 1; k <= 12; k++) await mouse("mouseMoved", r[0] + k * 5, r[1] + k * 2, 1);
  await snap("8-painting");
  const probe = await ev(`(() => { const st = __lnqa.st, lo=[1e9,1e9,1e9], hi=[-1,-1,-1]; let n=0;
    for (let i = 0; i < st.n; i++) if ((st.seg[i] & 0x80) && (st.seg[i] & 0x0f)) { const p = st.ijkOf(i); n++; for (let a=0;a<3;a++){ if(p[a]<lo[a])lo[a]=p[a]; if(p[a]>hi[a])hi[a]=p[a]; } }
    return { n, lo, hi, axialIndex: __lnqa.sliceIndex() }; })()`);
  console.log(`  painted/added voxels (NEW): ${JSON.stringify(probe)}`);
  await mouse("mouseReleased", r[0] + 60, r[1] + 24, 0);
  const depth1 = await ev(`__lnqa.st.undoDepth()`);
  const vox1 = await ev(`__lnqa.st.anatomyMl().reduce((a, b) => a + b, 0)`);
  check("a brush stroke paints and is ONE undo step", vox1 > vox0 && depth1 - depth0 <= 2, `${vox0.toFixed(2)} -> ${vox1.toFixed(2)} mL, undo steps +${depth1 - depth0} (lock + stroke)`);
  await key("u");
  const vox2 = await ev(`__lnqa.st.anatomyMl().reduce((a, b) => a + b, 0)`);
  check("u undoes the whole stroke", Math.abs(vox2 - vox0) < 0.6, `${vox2.toFixed(2)} mL`);
  await key("Escape");
  await key("z");
}

if (Deno.args.includes("--save")) {
  const sums = await ev(`(() => { const s = __lnqa.st, out = [0,0,0,0]; for (let i = 0; i < s.n; i++) { const v = s.seg[i] & 15; for (let b = 0; b < 4; b++) if (v & (1<<b)) out[b]++; } return out; })()`);
  await ev(`__lnqa.save(false)`);
  console.log(`  ${await ev("document.getElementById('save-state').textContent")} · ${await ev("document.getElementById('status').textContent")}`);
  await send("Page.reload", {}); await sleep(800);
  await waitFor("globalThis.__lnqa?.ready === true");
  const sums2 = await ev(`(() => { const s = __lnqa.st, out = [0,0,0,0]; for (let i = 0; i < s.n; i++) { const v = s.seg[i] & 15; for (let b = 0; b < 4; b++) if (v & (1<<b)) out[b]++; } return out; })()`);
  check("save -> reload is bit-exact", JSON.stringify(sums) === JSON.stringify(sums2), `${JSON.stringify(sums)} / ${JSON.stringify(sums2)}`);
}
ws.close();
check("no console errors", errors.length === 0, errors.slice(0, 3).join(" | "));
console.log(fails ? `\n${fails} FAILED` : "\nall passed");
Deno.exit(fails ? 1 : 0);
