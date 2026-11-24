/**
 * LNQ Annotate end-to-end smoke test in a real (GPU) Chrome over CDP.
 *
 *   deno run -A --no-check web/test/annotate-smoke.ts http://localhost:8791 [--case MED_LYMPH_087]
 *            [--cdp 9333] [--shot out.png] [--save]
 *
 * Opens the case, waits for the page's test seam (__lnqa), then: jumps to the top residual
 * candidate, grows a node there, accepts it, removes one model node (a false positive), and with
 * --save writes to the configured DEV database and reloads to check the saved bits come back.
 * Use only a dev database: the server refuses production by default.
 */
const base = Deno.args[0] ?? "http://localhost:8791";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_087")!;
const port = +(arg("--cdp", "9333")!);
const shot = arg("--shot");
const doSave = Deno.args.includes("--save");

const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
let page = list.find((t: { type: string; url: string }) => t.type === "page" && t.url.includes("lnq-annotate"));
if (!page) page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map<number, (v: any) => void>();
const errors: string[] = [], logs: string[] = [];
ws.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  if (msg.method === "Page.javascriptDialogOpening") ws.send(JSON.stringify({ id: 900000 + Math.floor(Math.random() * 1000), method: "Page.handleJavaScriptDialog", params: { accept: true } }));   // the app's unsaved-changes guard
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)!(msg.result ?? msg); pending.delete(msg.id); return; }
  if (msg.method === "Runtime.consoleAPICalled") {
    const text = (msg.params.args ?? []).map((a: any) => a.value ?? a.description ?? "").join(" ");
    logs.push(`${msg.params.type}: ${text}`);
    if (msg.params.type === "error") errors.push(text);
  }
  if (msg.method === "Runtime.exceptionThrown") errors.push(msg.params.exceptionDetails?.exception?.description ?? "exception");
};
const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => {
  const m = ++id; ws.send(JSON.stringify({ id: m, method, params }));
  return new Promise((r) => pending.set(m, r));
};
const ev = async (expr: string) => {
  const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails));
  return r.result?.value;
};
const waitFor = async (expr: string, ms = 180_000) => {
  const t = Date.now();
  while (Date.now() - t < ms) { if (await ev(expr).catch(() => false)) return true; await new Promise((r) => setTimeout(r, 500)); }
  throw new Error(`timeout waiting for ${expr}; status=${await ev("document.getElementById('status')?.textContent")}`);
};

await new Promise((r) => ws.onopen = r);
await send("Runtime.enable");
await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 980, deviceScaleFactor: 1, mobile: false });
if (Deno.args.includes("--worklist")) {
  await send("Page.navigate", { url: `${base}/lnq-annotate-worklist.html` });
  await new Promise((r) => setTimeout(r, 4000));
  console.log(`worklist: ${await ev("document.getElementById('status').textContent")}`);
  if (shot) {
    const img = await send("Page.captureScreenshot", { format: "png" });
    await Deno.writeFile(shot, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0)));
    console.log(`shot ${shot}`);
  }
  ws.close();
  Deno.exit(errors.length ? 1 : 0);
}
const t0 = Date.now();
await ev("globalThis.__lnqa = undefined").catch(() => {});   // never read a previous page's ready flag
await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${caseId}` });
await waitFor("globalThis.__lnqa?.ready === true");
const loadS = ((Date.now() - t0) / 1000).toFixed(1);
console.log(`loaded ${caseId} in ${loadS} s: ${await ev("document.getElementById('status').textContent")}`);
console.log(`JS heap ${await ev("Math.round((performance.memory?.usedJSHeapSize ?? 0) / 1e6)")} MB`);
if (arg("--layer-shots")) {
  await new Promise((r) => setTimeout(r, 800));
  const img = await send("Page.captureScreenshot", { format: "png" });
  await Deno.writeFile(`${arg("--layer-shots")}/0-open.png`, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0)));
  console.log(`shot ${arg("--layer-shots")}/0-open.png`);
}

if (Deno.args.includes("--probe-split")) {
  const r = await ev(`(() => {
    const st = __lnqa.st, out = [];
    for (const a of ['mediastinal','axillary','abdominopelvic']) {
      const pts = st.meta.auto_points.filter(p => p.anatomy === a).sort((x,y) => y.voxels - x.voxels).slice(0, 3);
      for (const p of pts) {
        const i = st.index(...p.seed_ijk), bit = st.bitAt(i);
        if (bit < 0) continue;
        const comp = st.component(bit, i);
        const t = performance.now();
        const sp = st.splitBasin(bit, i, comp);
        out.push({ anatomy: a, voxels: comp.length, basins: sp ? sp.basins : 1, remove: sp ? sp.remove.length : comp.length, ms: Math.round(performance.now() - t) });
      }
    }
    return out;
  })()`);
  console.log("split probe:\n  " + r.map((x: any) => JSON.stringify(x)).join("\n  "));
}
if (Deno.args.includes("--edit-tour")) {
  const r = await ev(`(() => {
    const st = __lnqa.st, log = [];
    const ml = () => st.anatomyMl().map(v => +v.toFixed(2));
    log.push(['start', ml()]);
    // split: click the largest mediastinal component at its seed (removes that basin only)
    const big = st.meta.auto_points.filter(p => p.anatomy === 'mediastinal').sort((a,b) => b.voxels - a.voxels)[0];
    __lnqa.removeAt(big.seed_ijk);
    const last = st.nodes[st.nodes.length - 1];
    log.push(['split-remove', ml(), {split: last.split, removed: last.voxels, kept: last.kept}]);
    __lnqa.undo();
    log.push(['undo', ml()]);
    // paint 3 discs into axillary at the mediastinal seed (paint never overwrites another anatomy)
    const n = st.paintDisc(big.seed_ijk, 4, 2, 0, false);
    log.push(['paint axillary over mediastinal (should be 0 voxels)', n]);
    const free = [big.bbox.hi[0] + 15, big.seed_ijk[1], big.seed_ijk[2]];
    const n2 = st.paintDisc(free, 4, 2, 0, false);
    log.push(['paint axillary in free space', n2, ml()]);
    __lnqa.undo();
    log.push(['undo paint', ml()]);
    // select the big node and re-threshold it at p>=0.5: must not be truncated by the regrow box
    const i = st.index(...big.seed_ijk);
    st.select(i, big.seed_ijk);
    const before = st.selection.voxels.length;
    const g = st.rethreshold(63068);
    log.push(['rethreshold big node at p>=0.5', {before, after: st.selection.voxels.length, edge: g.touchesEdge, capped: g.capped}]);
    __lnqa.undo();
    log.push(['undo rethreshold', ml()]);
    return log;
  })()`);
  console.log("edit tour:\n  " + r.map((x: any) => JSON.stringify(x)).join("\n  "));
}
const before = await ev(`(() => { const a = __lnqa.st.anatomyMl(); return a.map(v => +v.toFixed(2)); })()`);
console.log(`anatomy mL at start (ax, med, abd, ing): ${JSON.stringify(before)}`);
await ev(`__lnqa.setHunt(0.001)`);
await new Promise((r) => setTimeout(r, 1200));
const cands = await ev(`__lnqa.candidates().slice(0, 5).map(c => ({peak: c.peak, ijk: c.peakIjk, ml: c.ml, model: c.model}))`);
console.log(`top candidates @ p>=1e-3: ${JSON.stringify(cands)}`);
if (cands?.length) {
  await ev(`__lnqa.gotoCandidate(0)`);
  await ev(`__lnqa.growAt(__lnqa.candidates()[0].peakIjk)`);
  const pend = await ev(`(() => { const p = __lnqa.st.pending; return p && {count: p.count, code: p.code, model: p.model, edge: p.touchesEdge, capped: p.capped}; })()`);
  console.log(`grow preview: ${JSON.stringify(pend)}`);
  const sp = arg("--shot-pending");
  if (sp) {
    await new Promise((r) => setTimeout(r, 700));
    const img = await send("Page.captureScreenshot", { format: "png" });
    await Deno.writeFile(sp, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0)));
    console.log(`shot (pending) ${sp}`);
  }
  await ev(`__lnqa.acceptPending()`);
}
const shotDir = arg("--layer-shots");
if (shotDir) {
  const snap = async (name: string) => {
    await new Promise((r) => setTimeout(r, 600));
    const img = await send("Page.captureScreenshot", { format: "png" });
    await Deno.writeFile(`${shotDir}/${name}.png`, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0)));
    console.log(`shot ${shotDir}/${name}.png`);
  };
  const key = (k: string) => ev(`globalThis.dispatchEvent(new KeyboardEvent('keydown', {key: '${k}', code: '${k.length === 1 ? "Key" + k.toUpperCase() : k}'}))`);
  // select the largest mediastinal model node by clicking on it -> explicit EDITING state
  await ev(`(() => { const p = __lnqa.st.meta.auto_points.filter(p => p.anatomy === 'mediastinal').sort((a,b) => b.voxels - a.voxels)[0]; __lnqa.clickIjk(p.seed_ijk); __lnqa.toggleWhole(); })()`);
  await snap("0b-editing-node");
  await key("Enter");
  await snap("1-zoomed-after-add");
  await key("z"); await snap("2-whole-scan");
  await key("z"); await key("h"); await snap("3-heat-off");
  await key("h"); await key("m"); await snap("4-model-hidden-added-only");
  await key("m");
}
// remove the largest abdominopelvic auto node (gross FP cases) if any
const fp = await ev(`(() => { const m = __lnqa.st.meta.auto_points.filter(p => p.anatomy === 'abdominopelvic').sort((a,b) => b.voxels - a.voxels)[0]; return m && m.seed_ijk; })()`);
if (fp) { await ev(`__lnqa.removeAt(${JSON.stringify(fp)})`); console.log(`removed abdominopelvic node at ${JSON.stringify(fp)}`); }
const after = await ev(`(() => { const a = __lnqa.st.anatomyMl(); return a.map(v => +v.toFixed(2)); })()`);
console.log(`anatomy mL after edits: ${JSON.stringify(after)}`);
console.log(`nodes logged: ${await ev("JSON.stringify(__lnqa.st.nodes.map(n => [n.action, n.anatomy, n.voxels]))")}`);
console.log(`events logged: ${await ev("__lnqa.st.events.length")}`);
await new Promise((r) => setTimeout(r, 800));
if (shot) {
  const img = await send("Page.captureScreenshot", { format: "png" });
  await Deno.writeFile(shot, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0)));
  console.log(`shot ${shot}`);
}
if (doSave) {
  const sums = await ev(`(() => { const s = __lnqa.st, out = [0,0,0,0]; for (let i = 0; i < s.n; i++) { const v = s.seg[i] & 15; for (let b = 0; b < 4; b++) if (v & (1<<b)) out[b]++; } return out; })()`);
  await ev(`__lnqa.save(false)`);
  console.log(`save: ${await ev("document.getElementById('save-state').textContent")}`);
  await send("Page.reload", {});
  await new Promise((r) => setTimeout(r, 1000));
  await waitFor("globalThis.__lnqa?.ready === true");
  const sums2 = await ev(`(() => { const s = __lnqa.st, out = [0,0,0,0]; for (let i = 0; i < s.n; i++) { const v = s.seg[i] & 15; for (let b = 0; b < 4; b++) if (v & (1<<b)) out[b]++; } return out; })()`);
  console.log(`voxels per anatomy before save ${JSON.stringify(sums)} / after reload ${JSON.stringify(sums2)} -> ${JSON.stringify(sums) === JSON.stringify(sums2) ? "MATCH" : "MISMATCH"}`);
}
ws.close();
console.log(errors.length ? `\n${errors.length} ERROR(S):\n  ${errors.slice(0, 8).join("\n  ")}` : "\nno console errors");
Deno.exit(errors.length ? 1 : 0);
