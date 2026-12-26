/**
 * LNQ Annotate: a CT stored as slabs (web/worker/ct_slabs.py) arrives progressively, over CDP
 * (headless Chrome on HARNESS_CDP_PORT, default 9333). Nothing is saved.
 *   - with the browser's cache empty, the case opens before its CT is complete; the middle slab
 *     (the axial view's slice) arrives first; the whole CT then matches the NRRD voxel for voxel
 *     (a checksum of the half floats, computed here from the NRRD as the app's old path does)
 *   - the complete CT is cached: reopening it is not progressive and gives the same CT
 *   - the next case is prepared in the background from its slab file (read straight through),
 *     and opens from the cache with the right CT
 *   - with --no-ranges (a dev server started with --no-ranges yes): the app falls back to the
 *     whole file and still gets the right CT
 *
 *   deno run -A --config web/deno.json web/serve.ts --port 8795 --db lnq-dev --range-delay-ms 150
 *   deno run -A --no-check web/test/annotate-slabs.ts http://localhost:8795 [--case MED_LYMPH_001] [--shots DIR]
 */
import { HalfSink } from "../annotate/prep.ts";
import { readNrrd } from "../annotate/nrrd-typed.ts";

const base = Deno.args[0] ?? "http://localhost:8795";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_001")!;
const noRanges = Deno.args.includes("--no-ranges");
const shots = arg("--shots");
const port = Deno.env.get("HARNESS_CDP_PORT") ?? "9333";
const home = Deno.env.get("HOME")!;

const sumOf = async (c: string) => {
  const sink = new HalfSink();
  await readNrrd((await Deno.open(`${home}/lnq-data/idc/ct_lymph_nodes/nrrd/${c}_0000.nrrd`)).readable, c, sink);
  let h = 0;
  const a = sink.out!;
  for (let i = 0; i < a.length; i++) h = (Math.imul(h, 31) + a[i]) | 0;
  return h;
};

// ── CDP: a tab of our own ─────────────────────────────────────────────────────
const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
// deno-lint-ignore no-explicit-any
const pending = new Map<number, (v: any) => void>();
const errors: string[] = [];
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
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
const open = async (c: string, prefetch = false) => {
  await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${c}${prefetch ? "" : "&noprefetch"}` });
  for (let t = 0; t < 600 && !(await ev("globalThis.__lnqa?.ready === true").catch(() => false)); t++) await sleep(100);
  if (!(await ev("globalThis.__lnqa?.ready === true").catch(() => false))) throw new Error(`${c}: the page did not load`);
};
const cachedKeys = async () => await ev(`caches.open("lnq-annotate-prep-v1").then((c) => c.keys()).then((ks) => ks.map((r) => new URL(r.url).pathname))`) as string[];

try {
  const meta = await (await fetch(`${base}/payloads/ct_lymph_nodes/v1/${caseId}/meta.json`)).json();
  check(!!meta.ct?.slabs, `${caseId} has slabs (${meta.ct?.slabs?.offsets?.length - 1} of ${meta.ct?.slabs?.slab} slices)`);
  const want = await sumOf(caseId);

  // ── a cold open: progressive ───────────────────────────────────────────────
  await send("Page.navigate", { url: `${base}/help/guide.html` }); await sleep(800);
  await ev(`caches.delete("lnq-annotate-prep-v1")`);
  const t0 = Date.now();
  await open(caseId);
  const tReady = Date.now() - t0;
  const p0 = await ev(`${L}.ctProgress()`) as { count: number; total: number; loaded: number[] } | null;
  check(!!p0, `the CT is arriving slab by slab (page ready in ${tReady} ms)`);
  if (!noRanges) check(!!p0 && p0.count < p0.total, `…and the page was ready before the CT was complete (${p0?.count} / ${p0?.total} slabs)`);
  for (let t = 0; t < 200 && ((await ev(`${L}.ctProgress()?.count ?? 1`)) as number) < 1; t++) await sleep(50);
  const p1 = await ev(`${L}.ctProgress()`) as { count: number; total: number; loaded: number[] };
  if (!noRanges) check(p1.loaded[Math.floor(p1.total / 2)] === 1, `the middle slab (the axial view's) is among the first in (${p1.count} in so far)`);
  await sleep(300);
  await snap("slabs-arriving");
  const done = await ev(`${L}.ctDone()`);
  const tDone = Date.now() - t0;
  check(done === true, `the CT is complete (${tDone} ms)`);
  check(((await ev(`${L}.ctProgress()`)) as { count: number; total: number }).count === p1.total, "every slab is in");
  check(await ev(`${L}.ctSum()`) === want, "the CT matches the NRRD, voxel for voxel (checksum)");
  check(/CT complete/.test(await ev(`document.getElementById("status").textContent`)), `the status says so: "${await ev(`document.getElementById("status").textContent`)}"`);
  const key = `/lnq-prep/v1/${caseId}/ct-${meta.ct.size}.f16`;
  check((await cachedKeys()).includes(key), "the complete CT is in the browser's cache");
  await snap("slabs-complete");

  // ── reopened: from the cache ───────────────────────────────────────────────
  await open(caseId);
  check(await ev(`${L}.ctProgress()`) === null, "reopened, it comes from the cache (not progressive)");
  check(await ev(`${L}.ctSum()`) === want, "…and it is the same CT");

  // ── the next case, prepared in the background from its slab file ───────────
  if (!noRanges) {
    const cases = await ev(`${L}.cfg.cases`) as string[];
    const next = cases[(cases.indexOf(caseId) + 1) % cases.length];
    const nmeta = await (await fetch(`${base}/payloads/ct_lymph_nodes/v1/${next}/meta.json`)).json();
    if (!nmeta.ct?.slabs) console.log(`(skipped the prefetch check: ${next} has no slabs)`);
    else {
      await open(caseId, true);
      for (let t = 0; t < 1200 && !(await ev(`globalThis.__lnqaPrefetch?.done === true`)); t++) await sleep(100);
      const pf = await ev(`globalThis.__lnqaPrefetch`);
      check(pf.done && !pf.error && !pf.skipped, `the next case ${next} was prepared in the background (${pf.ms} ms${pf.error ? `, ${pf.error}` : ""}${pf.skipped ? `, ${pf.skipped}` : ""})`);
      check((await cachedKeys()).includes(`/lnq-prep/v1/${next}/ct-${nmeta.ct.size}.f16`), "…its CT is in the cache");
      await open(next);
      check(await ev(`${L}.ctProgress()`) === null, `${next} opens from the cache`);
      check(await ev(`${L}.ctSum()`) === await sumOf(next), `…and its CT matches its NRRD`);
    }
  }
} finally {
  if (errors.length) { console.log("page errors:", errors); fails++; }
  console.log(fails ? `${fails} FAILED` : "all passed");
  await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`).catch(() => {});
  ws.close();
  Deno.exit(fails ? 1 : 0);
}
