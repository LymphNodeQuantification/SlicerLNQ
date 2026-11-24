/**
 * Focused probe: does a real-mouse brush stroke in the axial view paint the voxels under the
 * mouse, on the displayed axial slice? Also times unbounded growth at a few thresholds.
 *
 *   deno run -A --no-check web/test/annotate-paint-probe.ts http://localhost:8791 --case MED_LYMPH_001 [--shots DIR]
 */
const base = Deno.args[0] ?? "http://localhost:8791";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_001")!;
const shots = arg("--shots");
const list = await (await fetch(`http://127.0.0.1:9333/json/list`)).json();
let page = list.find((t: { type: string; url: string }) => t.type === "page" && t.url.includes("lnq-annotate"));
if (!page) page = await (await fetch(`http://127.0.0.1:9333/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map<number, (v: any) => void>();
ws.onmessage = (e) => { const m = JSON.parse(e.data);
  if (m.method === "Page.javascriptDialogOpening") ws.send(JSON.stringify({ id: 900000 + Math.floor(Math.random() * 1000), method: "Page.handleJavaScriptDialog", params: { accept: true } }));
  if (m.id && pending.has(m.id)) { pending.get(m.id)!(m.result ?? m); pending.delete(m.id); } };
const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => { const m = ++id; ws.send(JSON.stringify({ id: m, method, params })); return new Promise((r) => pending.set(m, r)); };
const ev = async (expr: string) => { const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description); return r.result?.value; };
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const snap = async (name: string) => { if (!shots) return; await sleep(600); const img = await send("Page.captureScreenshot", { format: "png" }); await Deno.writeFile(`${shots}/${name}.png`, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0))); console.log(`  shot ${name}`); };
const key = (k: string) => ev(`globalThis.dispatchEvent(new KeyboardEvent('keydown', {key: '${k}', code: 'Key${k.toUpperCase()}'}))`);
await new Promise((r) => ws.onopen = r);
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 980, deviceScaleFactor: 1, mobile: false });
await ev("globalThis.__lnqa = undefined").catch(() => {});   // never read a previous page's ready flag
await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${caseId}` });
for (let t = 0; t < 400 && !(await ev("globalThis.__lnqa?.ready === true").catch(() => false)); t++) await sleep(500);
console.log(`loaded ${caseId}`);
await sleep(1500);

// grow timing
const timing = await ev(`(() => { const st = __lnqa.st; const c = __lnqa.candidates().find(c => c.overlap === 0) ?? __lnqa.candidates()[0];
  if (!c) return null; const out = [];
  for (const p of [0.3, 0.01, 1e-3, 1e-4]) { const code = Math.min(c.peak, 1 + Math.floor((Math.log10(p) + 8) * 8191.75));
    const t = performance.now(); const g = st.growUnbounded(c.model, c.peakIjk, code); out.push({ p, voxels: g.count, ms: Math.round(performance.now() - t), capped: g.capped }); }
  return { seed: c.peakIjk, out }; })()`);
console.log(`grow timing: ${JSON.stringify(timing)}`);

// start an edit, zoom in, paint a stroke with the real mouse
const seed = timing.seed;
const newSeed = await ev(`(() => { const c = __lnqa.candidates().find(c => c.overlap === 0); return c && c.peakIjk; })()`);
if (newSeed) await ev(`__lnqa.clickIjk(${JSON.stringify(newSeed)})`);
await key("z"); await sleep(400);
await key("b");
console.log(`vis ${await ev("document.visibilityState")} · edit ${JSON.stringify(await ev("__lnqa.edit()"))}`);
const r = await ev(`(() => { const b = document.getElementById('o-axial').getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; })()`);
const mouse = (type: string, x: number, y: number, buttons = 0) =>
  send("Input.dispatchMouseEvent", { type, x, y, button: type === "mouseMoved" && !buttons ? "none" : "left", buttons, clickCount: type === "mouseMoved" ? 0 : 1 });
const x0 = r[0] + 40, y0 = r[1] - 40;
await mouse("mouseMoved", x0, y0);
await snap("p1-hover");
await mouse("mousePressed", x0, y0, 1);
for (let k = 1; k <= 20; k++) await mouse("mouseMoved", x0 + k * 6, y0 + k * 3, 1);
await snap("p2-painting");
await mouse("mouseReleased", x0 + 120, y0 + 60, 0);
await sleep(300);
const probe = await ev(`(() => { const st = __lnqa.st; const lo=[1e9,1e9,1e9], hi=[-1,-1,-1]; let n=0;
  for (let i = 0; i < st.n; i++) { const v = st.seg[i]; if ((v & 0x80) && (v & 0x0f)) { const p = st.ijkOf(i); n++; for (let a=0;a<3;a++){ if(p[a]<lo[a])lo[a]=p[a]; if(p[a]>hi[a])hi[a]=p[a]; } } }
  return { n, lo, hi, axialSlice: __lnqa.sliceIndex() }; })()`);
console.log(`NEW voxels after the stroke: ${JSON.stringify(probe)}  (seed ${JSON.stringify(seed)})`);
await snap("p3-after");
ws.close();
