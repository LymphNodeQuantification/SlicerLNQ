/**
 * LNQ Trainer replay: does a bundle load, step and draw?
 *
 * Opens ITS OWN tab in a Chrome started with --remote-debugging-port (default 9444; never point
 * this at a browser someone is using without --port), steps through the log, and checks that the
 * label volume follows it. --shot DIR writes a PNG per checked step.
 *
 *   deno run -A --no-check web/test/trainer-replay.ts http://localhost:8795/lnq-trainer.html?replay=trainer/bundle/ [--port 9444] [--shot DIR] [--steps 12]
 */
const url = Deno.args[0];
const arg = (n: string, d: string) => Deno.args.includes("--" + n) ? Deno.args[Deno.args.indexOf("--" + n) + 1] : d;
const port = arg("port", "9444"), shot = arg("shot", ""), steps = Number(arg("steps", "12"));
if (!url) { console.error("usage: trainer-replay.ts <url> [--port 9444] [--shot DIR] [--steps N]"); Deno.exit(2); }

const tab = await (await fetch(`http://localhost:${port}/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(tab.webSocketDebuggerUrl);
let id = 0;
const pending = new Map<number, (v: any) => void>();
const errors: string[] = [];
const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => {
  const m = ++id; ws.send(JSON.stringify({ id: m, method, params }));
  return new Promise((res) => pending.set(m, res));
};
ws.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)!(msg.result ?? msg.error); pending.delete(msg.id); return; }
  if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") errors.push((msg.params.args ?? []).map((a: any) => a.value ?? a.description ?? "").join(" "));
  if (msg.method === "Runtime.exceptionThrown") errors.push(msg.params.exceptionDetails?.exception?.description ?? msg.params.exceptionDetails?.text ?? "exception");
};
await new Promise((r) => ws.onopen = r);
const ev = async (expression: string) => {
  const r = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
  return r.result?.value;
};
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let failed = 0;
const check = (ok: boolean, what: string) => { console.log(`${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failed++; };

try {
  await send("Runtime.enable"); await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1500, height: 900, deviceScaleFactor: 1, mobile: false });
  await send("Page.bringToFront");
  await send("Page.navigate", { url });
  let ready = false;
  for (let k = 0; k < 120 && !ready; k++) { await sleep(500); ready = await ev(`!!globalThis.lnqTrainer && globalThis.lnqTrainer.state().cur >= 0`).catch(() => false); }
  check(ready, `page ready: ${await ev(`document.getElementById('status').textContent`)}`);
  if (!ready) throw new Error("not ready");
  const n = await ev(`lnqTrainer.entries.length`), visits = await ev(`lnqTrainer.visits.length`);
  check(n > 0 && visits > 0, `${n} actions, ${visits} case visits`);
  const count = `(() => { const s = lnqTrainer.seg(), st = lnqTrainer.state(); let cand = 0, kept = 0, rm = 0, now = 0, truth = 0;
    for (let i = 0; i < s.length; i++) { const v = s[i]; if ((v & 7) >= st.displayBand) cand++; if (v & 16) kept++; if (v & 32) rm++; if (v & 64) now++; if (v & 8) truth++; }
    return { ...st, cand, kept, rm, now, truth, what: document.getElementById('now-what').textContent, banner: document.getElementById('banner').textContent,
             time: document.getElementById('r-time').textContent, acts: document.querySelectorAll('#acts tr').length, vis: document.querySelectorAll('#visits tr').length }; })()`;
  const answers: number[] = await ev(`lnqTrainer.entries.map((e, i) => e.op.cmd === 'answer' && !e.data.error ? i : -1).filter((i) => i >= 0)`);
  const picks = answers.filter((_, k) => k % Math.max(1, Math.floor(answers.length / steps)) === 0).slice(0, steps);
  let sawKept = false, sawRemoved = false, k = 0;
  for (const i of picks) {
    await ev(`lnqTrainer.seek(${i})`);
    await sleep(350);
    const s = await ev(count);
    const verb = await ev(`lnqTrainer.entries[${i}].op.args.verb`);
    const logged = await ev(`lnqTrainer.entries[${i}].data.voxels.count`);
    check(s.cur === i && s.now === logged, `step ${i} ${verb}: "${s.what}" · highlighted ${s.now} = logged ${logged} · candidates ${s.cand} · kept ${s.kept} · removed ${s.rm} · ${s.time}`);
    if (verb === "confirm") { sawKept = true; check(s.kept >= logged, `   kept voxels include this node`); }
    if (verb === "remove") { sawRemoved = true; check(s.rm >= logged, `   removed voxels include this candidate`); }
    if (shot) {
      const png = await send("Page.captureScreenshot", { format: "png" });
      await Deno.mkdir(shot, { recursive: true });
      await Deno.writeFile(`${shot}/step-${String(k++).padStart(2, "0")}-${i}.png`, Uint8Array.from(atob(png.data), (c) => c.charCodeAt(0)));
    }
  }
  check(sawKept || sawRemoved, "saw answers");
  // back to an earlier step: the state is rebuilt from the case's opening picture
  if (picks.length > 2) {
    await ev(`lnqTrainer.seek(${picks[2]})`); const a = await ev(count);
    await ev(`lnqTrainer.seek(${picks[picks.length - 1]})`); await ev(`lnqTrainer.seek(${picks[2]})`);
    const b = await ev(count);
    check(a.cand === b.cand && a.kept === b.kept && a.rm === b.rm, `seeking back reproduces the picture (${a.cand}/${a.kept}/${a.rm})`);
  }
  // the axial canvas drew something
  const painted = await ev(`(async () => { const c = document.getElementById('c-axial'); const b = await createImageBitmap(c);
    const o = new OffscreenCanvas(64, 64).getContext('2d'); o.drawImage(b, 0, 0, 64, 64); const d = o.getImageData(0, 0, 64, 64).data;
    let lo = 255, hi = 0; for (let i = 0; i < d.length; i += 4) { lo = Math.min(lo, d[i]); hi = Math.max(hi, d[i]); } return hi - lo; })()`).catch((e) => String(e));
  console.log(`axial canvas contrast ${painted}`);
  check(errors.length === 0, `no console errors${errors.length ? ": " + errors.slice(0, 4).join(" | ") : ""}`);
} finally {
  await fetch(`http://localhost:${port}/json/close/${tab.id}`).catch(() => {});
  ws.close();
}
Deno.exit(failed ? 1 : 0);
