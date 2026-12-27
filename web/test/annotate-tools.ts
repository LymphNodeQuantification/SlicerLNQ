/**
 * LNQ Annotate (v2) tools, with the real mouse and keys over CDP (headless Chrome on
 * HARNESS_CDP_PORT, default 9333), in a model tab:
 *   - paint: a click with no model probability opens nothing; b paints a new cluster there; Esc
 *     backs out one level at a time (stroke, brush, cluster); Esc leaves a text box first
 *   - marching ants on an opened cluster, at a local threshold, and on an added one
 *   - fill / outline (o)
 *   - double-click maximizes a slice view and restores it, without opening a cluster; in paint
 *     mode the double-click's dab is taken back
 *   - shift+move jumps the other views; shift+move over the 3D view jumps all three; 3D enlarges
 *   - rulers: draw (c + drag), resize, go to, rename, delete (the Delete key), and with --save:
 *     saved with the case and back after a reload
 *
 *   deno run -A --no-check web/test/annotate-tools.ts http://localhost:8792 [--case MED_LYMPH_001] [--save] [--shots DIR]
 *
 * --save writes to the server's database: give the dev server a LOCAL CouchDB (COUCH_URL in its conf).
 */
const base = Deno.args[0] ?? "http://localhost:8792";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_001")!;
const doSave = Deno.args.includes("--save");
const shots = arg("--shots");
const port = Deno.env.get("HARNESS_CDP_PORT") ?? "9333";

// ── CDP ──────────────────────────────────────────────────────────────────────
const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
let page = list.find((t: { type: string }) => t.type === "page");
if (!page) page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map<number, (v: any) => void>();
const errors: string[] = [];
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.method === "Page.javascriptDialogOpening") ws.send(JSON.stringify({ id: 900000 + Math.floor(Math.random() * 1000), method: "Page.handleJavaScriptDialog", params: { accept: true } }));
  if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails?.exception?.description ?? m.params.exceptionDetails?.text);
  if (m.id && pending.has(m.id)) { pending.get(m.id)!(m.result ?? m); pending.delete(m.id); }
};
await new Promise((r) => ws.onopen = r);
const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => { const m = ++id; ws.send(JSON.stringify({ id: m, method, params })); return new Promise((r) => pending.set(m, r)); };
const ev = async (expr: string) => { const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails)); return r.result?.value; };
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 980, deviceScaleFactor: 1, mobile: false });
const SHIFT = 8;
// events carry the time they were sent, as real input carries the OS's time: a busy page then
// handles them late, but their timeStamps (what double-click detection compares) stay true
const mouse = (type: string, x: number, y: number, o: { buttons?: number; clickCount?: number; modifiers?: number; at?: number } = {}) =>
  send("Input.dispatchMouseEvent", { type, x, y, button: type === "mouseMoved" && !o.buttons ? "none" : "left", buttons: o.buttons ?? 0,
    clickCount: o.clickCount ?? (type === "mouseMoved" ? 0 : 1), modifiers: o.modifiers ?? 0, timestamp: o.at ?? Date.now() / 1000 });
const click = async (x: number, y: number, count = 1) => { await mouse("mouseMoved", x, y); await mouse("mousePressed", x, y, { buttons: 1, clickCount: count }); await mouse("mouseReleased", x, y, { clickCount: count }); };
/** A double-click as a hand makes it: press, release, press, release 60 / 130 / 190 ms apart by the
 *  events' own clock, however long the page takes to handle the first click. */
const dbl = async (x: number, y: number) => {
  await mouse("mouseMoved", x, y);
  const t0 = Date.now() / 1000;
  await mouse("mousePressed", x, y, { buttons: 1, clickCount: 1, at: t0 });
  await mouse("mouseReleased", x, y, { clickCount: 1, at: t0 + 0.06 });
  await mouse("mousePressed", x, y, { buttons: 1, clickCount: 2, at: t0 + 0.13 });
  await mouse("mouseReleased", x, y, { clickCount: 2, at: t0 + 0.19 });
};
const drag = async (x0: number, y0: number, x1: number, y1: number, steps = 12) => {
  await mouse("mouseMoved", x0, y0); await mouse("mousePressed", x0, y0, { buttons: 1 });
  for (let k = 1; k <= steps; k++) await mouse("mouseMoved", x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps, { buttons: 1 });
  await mouse("mouseReleased", x1, y1);
};
const NAMED: Record<string, [string, number]> = { Escape: ["Escape", 27], Enter: ["Enter", 13], Delete: ["Delete", 46], ArrowUp: ["ArrowUp", 38], ArrowDown: ["ArrowDown", 40], PageUp: ["PageUp", 33] };
const key = async (k: string) => {
  const nk = NAMED[k], code = nk ? nk[0] : `Key${k.toUpperCase()}`, vk = nk ? nk[1] : k.toUpperCase().charCodeAt(0);
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, windowsVirtualKeyCode: vk, text: nk ? undefined : k });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, windowsVirtualKeyCode: vk });
  await sleep(120);
};
const snap = async (name: string) => { if (!shots) return; await sleep(300); const img = await send("Page.captureScreenshot", { format: "png" }); await Deno.writeFile(`${shots}/${name}.png`, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0))); };
const open = async () => {
  await ev("globalThis.__lnqa = undefined").catch(() => {});
  await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${caseId}&noprefetch` });
  for (let t = 0; t < 400 && !(await ev("globalThis.__lnqa?.ready === true").catch(() => false)); t++) await sleep(500);
  if (!(await ev("globalThis.__lnqa?.ready === true").catch(() => false))) throw new Error("the page did not load");
  await sleep(1200);
};

let pass = 0, fail = 0;
const check = (name: string, ok: boolean, detail = "") => { if (ok) pass++; else fail++; console.log(`${ok ? "ok  " : "FAIL"} ${name}${detail ? `  (${detail})` : ""}`); };
const L = (expr: string) => ev(`(() => { const L = __lnqa, st = L.st; return ${expr}; })()`);
/** Voxels in the extent of the cluster being edited (PREVIEW). */
const extent = () => L(`(() => { let n = 0; for (let i = 0; i < st.n; i++) if (st.seg[i] & 0x20) n++; return n; })()`);

await open();
console.log(`loaded ${caseId}`);
await ev("document.activeElement?.blur?.()");
// the model with the most clusters, on the slice through its biggest one
const counts = await L("[0, 1, 2, 3].map((b) => L.rv.progress(b).total)") as number[];
const bit = counts.indexOf(Math.max(...counts));
await L(`L.setTab(${bit})`); await sleep(300);
const rows0 = await L("L.rows()");
await L(`L.sliceTo(${JSON.stringify(rows0[0].peakIjk)})`); await sleep(300);
console.log(`tab ${bit}: ${rows0.length} clusters`);

// ── 1. paint ───────────────────────────────────────────────────────────────────
const empty = await L(`(() => { const k = L.sliceIndex(), [dx, dy] = st.dims, m = st.slotOf(${bit});
  for (let y = Math.floor(dy * 0.45); y < dy; y += 7) for (let x = Math.floor(dx * 0.3); x < dx * 0.7; x += 7) {
    const i = st.index(x, y, k); if (st.seg[i]) continue;
    if (!st.snapIn(m, [x, y, k], 3)) return { ijk: [x, y, k], scr: L.screenOf('axial', [x, y, k]) }; }
  return null; })()`);
check("found a spot with no model probability", !!empty);
const [ex, ey] = empty.scr;
await click(ex, ey); await sleep(600);
check("click with no probability opens nothing", (await L("L.edit()")) === null);
await click(ex + 25, ey + 10); await sleep(600);
// (that spot may have probability: then a cluster grows there, which is not painting)
const e0 = await L("L.edit()");
check("...and later clicks paint nothing", (await L("L.brush()")) === "none" && (!e0 || (!e0.edited && e0.key.startsWith("added:"))), JSON.stringify(e0));
if (e0) await key("Escape");
await click(ex, ey); await sleep(600);
await key("b");
const e1 = await L("L.edit()");
check("b paints a new cluster from the last click", !!e1 && e1.key.startsWith("added:") && (await L("L.brush()")) === "paint", JSON.stringify(e1));
await key("Escape");
check("Esc with nothing painted drops the new cluster", (await L("L.edit()")) === null && (await L("L.brush()")) === "none");
await key("b");
await drag(ex, ey, ex + 30, ey + 12);
await sleep(300);
const nv1 = await extent();
check("a stroke paints", nv1 > 0, `${nv1} voxels`);
await key("Escape");
check("Esc stops painting but keeps the cluster open", (await L("L.brush()")) === "none" && !!(await L("L.edit()")));
await key("b");
check("b again: painting", (await L("L.brush()")) === "paint");
await ev("document.getElementById('floor').focus()");
await key("Escape");
check("Esc in a number box only leaves the box", (await ev("document.activeElement?.id ?? ''")) !== "floor" && (await L("L.brush()")) === "paint");
// an open stroke: Esc while the button is still down ends it, and the release paints no more
await mouse("mouseMoved", ex - 20, ey - 20); await mouse("mousePressed", ex - 20, ey - 20, { buttons: 1 });
for (let k = 1; k <= 5; k++) await mouse("mouseMoved", ex - 20 + k * 4, ey - 20, { buttons: 1 });
check("stroke open while the button is down", (await L("L.painting()")) === "axial");
await key("Escape");
check("Esc ends the open stroke", (await L("L.painting()")) === null);
for (let k = 1; k <= 5; k++) await mouse("mouseMoved", ex - 40, ey - 30 - k * 4, { buttons: 1 });
await mouse("mouseReleased", ex - 40, ey - 50);
await key("Escape");                                // brush off (painted: the cluster stays open)
await key("Escape");                                // back: nothing decided
check("Back drops everything painted, the closed stroke included", (await extent()) === 0 && (await L("L.edit()")) === null && (await L("L.rv.decided.length")) === 0);

// ── 2. fill / outline ──────────────────────────────────────────────────────────
await key("o");
check("o: outline mode", (await L("L.outlineMode()")) === true && (await ev("document.getElementById('st-outline').classList.contains('on')")));
await snap("t-outline");
await key("o");
check("o again: fill", (await L("L.outlineMode()")) === false);

// ── 3. double-click maximize (and a single click still works, a moment later) ──────────
const node = await L(`(() => { const k = L.sliceIndex(), [dx, dy] = st.dims;
  for (let y = 0; y < dy; y += 2) for (let x = 0; x < dx; x += 2) { const i = st.index(x, y, k); if (st.seg[i] & 0x80) return { ijk: [x, y, k], scr: L.screenOf('axial', [x, y, k]) }; }
  return null; })()`);
check("found an unset cluster on the axial slice", !!node);
const [nx, ny] = node.scr;
await dbl(nx, ny); await sleep(600);
check("double-click maximizes the axial view", (await L("L.maxView()")) === "axial" &&
  (await ev("getComputedStyle(document.getElementById('cell-coronal')).display")) === "none");
check("...and does not open the cluster", (await L("L.edit()")) === null);
await snap("t-maxed");
const scr2 = await L(`L.screenOf('axial', ${JSON.stringify(node.ijk)})`);
await dbl(scr2[0], scr2[1]); await sleep(600);
check("double-click again restores the layout", (await L("L.maxView()")) === null && (await ev("getComputedStyle(document.getElementById('cell-coronal')).display")) !== "none");
check("...still without opening it", (await L("L.edit()")) === null);
await click(nx, ny);
check("a single click waits for the double-click window", (await L("L.edit()")) === null);
await sleep(600);
check("...then opens the cluster", (await L("L.edit()"))?.status === "unset");

// ── 4. marching ants: the opened cluster, and at a local threshold ─────────────────
check("ants on the opened cluster", (await L("L.antsLoops('axial')")) > 0);
check("the banner says what the dashes are", ((await ev("document.getElementById('mode-banner').textContent")) as string).includes("its extent"));
await L("L.setExtent(0.2)"); await sleep(300);
check("ants at a local threshold", (await L("L.antsLoops('axial')")) > 0);
await snap("t-ants-adjust");

// ── 5. 3D: shift+move jumps all three views; double-click enlarges ───────────────
const c3 = await ev(`(() => { const r = document.getElementById('c3d').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2, r.width]; })()`);
check("3D view is shown", c3[2] > 50);
let hitUV: number[] | null = null, hitRas: number[] | null = null;
for (let r = 0; r <= 0.3 && !hitUV; r += 0.05) for (let t = 0; t < 8 && !hitUV; t++) {
  const u = 0.5 + r * Math.cos(t * Math.PI / 4), v = 0.5 + r * Math.sin(t * Math.PI / 4);
  const p = await L(`L.pick3d(${u}, ${v})`);
  if (p) { hitUV = [u, v]; hitRas = p; }
}
check("the 3D view has a surface to pick", !!hitUV);
const c3r = await ev(`(() => { const r = document.getElementById('c3d').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()`);
const hx = c3r[0] + hitUV![0] * c3r[2], hy = c3r[1] + hitUV![1] * c3r[3];
await L("L.sliceTo([10, 10, 10])"); await sleep(200);       // somewhere else first
await mouse("mouseMoved", hx - 2, hy, { modifiers: SHIFT });
await mouse("mouseMoved", hx, hy, { modifiers: SHIFT });
await sleep(700);
const jm = await L("L.jumpMark()");
check("shift+move over 3D picks a surface and jumps", !!jm && jm.live, JSON.stringify(jm));
const idx3 = [await L("L.sliceIndexOf('sagittal')"), await L("L.sliceIndexOf('coronal')"), await L("L.sliceIndexOf('axial')")];
check("...all three slices go through the picked point", !!jm && jm.ijk.every((x: number, a: number) => Math.abs(x - idx3[a]) <= 1), `${JSON.stringify(idx3)} vs ${JSON.stringify(jm?.ijk)} (${JSON.stringify(hitRas?.map((x: number) => Math.round(x)))})`);
const dbl3 = async (x: number, y: number) => {
  const t0 = Date.now() / 1000;
  await mouse("mousePressed", x, y, { buttons: 1, clickCount: 1, at: t0 });
  await mouse("mouseReleased", x, y, { clickCount: 1, at: t0 + 0.06 });
  await mouse("mousePressed", x, y, { buttons: 1, clickCount: 2, at: t0 + 0.13 });
  await mouse("mouseReleased", x, y, { clickCount: 2, at: t0 + 0.19 });
};
const openBefore = (await L("L.edit()"))?.key;
await dbl3(c3[0], c3[1]); await sleep(600);
const big = await ev(`document.getElementById('c3d').getBoundingClientRect().width`);
check("double-click enlarges the 3D view", (await L("L.max3d()")) === true && big > 600, `${Math.round(big)} px wide`);
check("...and does not open another cluster", (await L("L.edit()"))?.key === openBefore);
await snap("t-3d-max");
const c3b = await ev(`(() => { const r = document.getElementById('c3d').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()`);
await dbl3(c3b[0], c3b[1]); await sleep(500);
check("double-click again restores it", (await L("L.max3d()")) === false);
await key("Escape");                                     // back out of the open cluster
check("Esc closes the cluster without a decision", (await L("L.edit()")) === null && (await L("L.antsLoops('axial')")) === 0 && (await L("L.rv.decided.length")) === 0);

// ── 6. ants on an added cluster (a click on probability below the threshold) ────────
const spot = await L(`(() => { const m = st.slotOf(${bit}), sp = st.sparse[m], thr = L.rv.thr[m];
  for (let k = 0; k < sp.n; k += 5) { const i = sp.idx[k]; if (sp.code[k] > thr - 9000 && sp.code[k] < thr - 3000 && !(st.seg[i] & 0xdf)) return st.ijkOf(i); } return null; })()`);
if (spot) {
  await L(`L.clickIjk(${JSON.stringify(spot)})`); await sleep(400);
  await L(`L.sliceTo(${JSON.stringify(spot)})`); await sleep(300);
  check("ants on an added cluster's extent", (await L("L.edit()"))?.key.startsWith("added:") && (await L("['axial','coronal','sagittal'].some((o) => L.antsLoops(o) > 0)")));
  await key("Escape");
} else console.log("(no probability below the threshold outside clusters: skipped the added-cluster ants check)");

// ── 7. shift+move in a slice view jumps the OTHER views ─────────────────────────
const tgt = await L(`(() => { const [dx, dy] = st.dims, k = L.sliceIndex(); const p = [Math.round(dx * 0.4), Math.round(dy * 0.55), k]; return { p, scr: L.screenOf('axial', p) }; })()`);
await mouse("mouseMoved", tgt.scr[0] - 2, tgt.scr[1], { modifiers: SHIFT });
await mouse("mouseMoved", tgt.scr[0], tgt.scr[1], { modifiers: SHIFT });
await sleep(300);
const cor = await L("L.sliceIndexOf('coronal')"), sag = await L("L.sliceIndexOf('sagittal')");
check("shift+move: coronal and sagittal go through the point", Math.abs(cor - tgt.p[1]) <= 1 && Math.abs(sag - tgt.p[0]) <= 1, `cor ${cor} vs ${tgt.p[1]}, sag ${sag} vs ${tgt.p[0]}`);
check("...and the axial stays", (await L("L.sliceIndex()")) === tgt.p[2]);
await mouse("mouseMoved", tgt.scr[0] + 40, tgt.scr[1] + 40);

// ── 8. rulers ───────────────────────────────────────────────────────────────────
// a ruler saved by an earlier run comes back with the case: start from none
await L("L.rulers().forEach((r) => L.deleteRuler(r.n))");
await L(`L.sliceTo(${JSON.stringify(node.ijk)})`); await sleep(200);
await key("c");
check("c: ruler mode", (await L("L.rulerMode()")) === true && ((await ev("document.getElementById('mode-banner').textContent")) as string).includes("RULER"));
const k0 = await L("L.sliceIndex()");
const a = await L(`L.screenOf('axial', [${Math.round(node.ijk[0]) - 15}, ${node.ijk[1]}, ${k0}])`);
const b = await L(`L.screenOf('axial', [${Math.round(node.ijk[0]) + 15}, ${node.ijk[1]}, ${k0}])`);
await drag(a[0], a[1], b[0], b[1]);
await sleep(300);
let rs = await L("L.rulers()");
const want = 30 * (await L("st.spacing[0]"));
check("a drag draws a ruler", rs.length === 1 && Math.abs(rs[0].mm - want) < 1.5, `${rs[0]?.mm} mm, expected ~${want.toFixed(1)}`);
check("...in the list", ((await ev("document.getElementById('ruler-body').textContent")) as string).includes(`${rs[0]?.mm.toFixed(1)} mm`));
check("...and it opens no cluster", (await L("L.edit()")) === null);
await click(a[0] + 200, a[1] + 120); await sleep(500);
check("a click in ruler mode draws nothing", (await L("L.rulers().length")) === 1);
await key("c");
check("c again: ruler mode off", (await L("L.rulerMode()")) === false);
await snap("t-ruler");
// resize by its end, outside ruler mode
const end2 = await L(`L.screenOfRas('axial', L.rulers()[0].p2)`);
await drag(end2[0], end2[1], end2[0] + 40, end2[1]);
await sleep(300);
rs = await L("L.rulers()");
check("dragging an end resizes it", rs[0].mm > want + 5, `${rs[0].mm} mm`);
check("...and opens no cluster", (await L("L.edit()")) === null);
// go to it from the list after scrolling away
await key("PageUp");   // (on a model tab, the arrow keys go through the findings)
check("scrolled away from the ruler's slice", (await L("L.sliceIndex()")) !== k0);
await ev(`document.querySelector('#ruler-body tr td:nth-child(3)').click()`);
await sleep(300);
check("a click on the list row goes back to its slice", (await L("L.sliceIndex()")) === k0);
// rename (the Rulers section starts collapsed: open it, as a reader would)
check("the Rulers section starts collapsed", (await ev(`document.getElementById('sec-rulers').open`)) === false);
await ev(`document.querySelector('#sec-rulers > summary').click()`);
await ev(`document.querySelector('#ruler-body button[data-ren]').click()`);
await sleep(100);
await send("Input.insertText", { text: "node 3 short axis" });
await key("Enter");
rs = await L("L.rulers()");
check("rename", rs[0].name === "node 3 short axis" && ((await ev("document.getElementById('ruler-body').textContent")) as string).includes("node 3 short axis"));
// delete with the Delete key while hovering it
const mid = await L(`(() => { const r = L.rulers()[0]; return L.screenOfRas('axial', [0,1,2].map(i => (r.p1[i] + r.p2[i]) / 2)); })()`);
await mouse("mouseMoved", mid[0], mid[1]);
await sleep(150);
await key("Delete");
check("Delete removes the ruler under the pointer", (await L("L.rulers().length")) === 0);
// a second one, kept, for the save
await key("c");
await drag(a[0], a[1] + 30, b[0], b[1] + 30);
await key("c");
await ev(`document.querySelector('#ruler-body button[data-ren]').click()`);
await sleep(100);
await send("Input.insertText", { text: "kept" });
await key("Enter");
rs = await L("L.rulers()");
check("a second ruler, named", rs.length === 1 && rs[0].name === "kept" && (await L("L.rulersDirty()")) === true);

// ── 9. double-click in paint mode takes back the dab ────────────────────────────
await click(ex, ey); await sleep(600);
await key("b");
const nvA = await extent();
const e2 = await L(`L.screenOf('axial', ${JSON.stringify(empty.ijk)})`);
await dbl(e2[0], e2[1]); await sleep(500);
check("double-click in paint mode maximizes", (await L("L.maxView()")) === "axial");
check("...and leaves no dab", (await extent()) === nvA, `${(await extent()) - nvA} voxels`);
const e3 = await L(`L.screenOf('axial', ${JSON.stringify(empty.ijk)})`);
await dbl(e3[0], e3[1]); await sleep(500);
check("...and again restores", (await L("L.maxView()")) === null && (await extent()) === nvA);
await key("Escape"); await key("Escape");
check("Esc twice: out of paint and the cluster", (await L("L.edit()")) === null);

// ── 10. save + reload: the ruler comes back ─────────────────────────────────────
if (doSave) {
  await L("L.save(false)");
  for (let t = 0; t < 60 && (await L("L.unsaved()")); t++) await sleep(250);
  check("saved", (await L("L.unsaved()")) === false, await ev("document.getElementById('save-state').textContent"));
  await open();
  rs = await L("L.rulers()");
  check("after a reload the ruler is back", rs.length === 1 && rs[0].name === "kept", JSON.stringify(rs.map((r: { n: number; name: string; mm: number }) => [r.n, r.name, r.mm])));
}

check("no page errors", errors.length === 0, errors.join(" | "));
console.log(`\n${pass} passed, ${fail} failed`);
ws.close();
Deno.exit(fail ? 1 : 0);
