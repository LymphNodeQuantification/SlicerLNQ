/**
 * LNQ Trainer live mode: open a case, judge candidates (remove, keep at another extent, pass,
 * undo) in the browser against a running trainer server, and check the action log has it all.
 *
 * Opens ITS OWN tab in a Chrome started with --remote-debugging-port (default 9444). The server
 * behind the dev server's /trainer-api must be a THROWAWAY session: this test answers questions.
 *
 *   deno run -A --no-check web/test/trainer-live.ts http://localhost:8795/lnq-trainer.html?server [--port 9444] [--shot DIR]
 */
const url = Deno.args[0];
const arg = (n: string, d: string) => Deno.args.includes("--" + n) ? Deno.args[Deno.args.indexOf("--" + n) + 1] : d;
const port = arg("port", "9444"), shot = arg("shot", "");
if (!url) { console.error("usage: trainer-live.ts <url> [--port 9444] [--shot DIR]"); Deno.exit(2); }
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
const until = async (expr: string, what: string, ms = 30000) => {
  for (let t = 0; t < ms; t += 200) { if (await ev(expr).catch(() => false)) return true; await sleep(200); }
  console.log(`FAIL timed out: ${what} · status: ${await ev(`document.getElementById('status').textContent`)}`); failed++; return false;
};
let failed = 0, k = 0;
const check = (ok: boolean, what: string) => { console.log(`${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failed++; };
const snap = async (name: string) => {
  if (!shot) return;
  await sleep(300);
  const png = await send("Page.captureScreenshot", { format: "png" });
  await Deno.mkdir(shot, { recursive: true });
  await Deno.writeFile(`${shot}/live-${String(k++).padStart(2, "0")}-${name}.png`, Uint8Array.from(atob(png.data), (c) => c.charCodeAt(0)));
};
const idle = () => until(`!lnqTrainer.state().busy`, "idle");
const cmds = () => ev(`lnqTrainer.entries.map((e) => e.op.cmd + (e.op.cmd === 'answer' ? ':' + e.op.args.verb : e.op.cmd === 'note' ? ':' + e.op.args.kind : ''))`);
const now = () => ev(`(() => { const s = lnqTrainer.seg(); let n = 0, kept = 0, rm = 0; for (let i = 0; i < s.length; i++) { if (s[i] & 64) n++; if (s[i] & 16) kept++; if (s[i] & 32) rm++; } return { n, kept, rm }; })()`);

try {
  await send("Runtime.enable"); await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1500, height: 900, deviceScaleFactor: 1, mobile: false });
  await send("Page.bringToFront");
  await send("Page.navigate", { url });
  check(await until(`!!globalThis.lnqTrainer && lnqTrainer.state().live`, "page ready"), "live page ready");
  await ev(`lnqTrainer.live.openNext()`); await sleep(300); await idle();
  check(await until(`lnqTrainer.state().liveCase !== ''`, "case open"), `case open: ${await ev(`lnqTrainer.state().liveCase`)}`);
  const st = await ev(`lnqTrainer.state()`);
  check(st.candOn === false, "candidates start hidden in the first cases");
  await snap("opened-hidden");
  await ev(`document.getElementById('show-cand').click()`); await sleep(300); await idle();
  check((await ev(`lnqTrainer.state().candOn`)) === true, "she switched them on, and the log has it");
  check((await cmds()).includes("note:display"), "display note logged");
  const qs = await ev(`lnqTrainer.live.questions().map((q) => ({ id: q.id, level: q.level, voxels: q.voxels, kind: q.kind }))`);
  check(qs.length > 0, `${qs.length} candidates listed`);
  // look at the first candidate
  await ev(`lnqTrainer.live.selectQuestion(lnqTrainer.live.questions()[0])`); await sleep(200); await idle();
  let p = await ev(`lnqTrainer.state().pick`), hl = await now();
  check(p && hl.n === qs[0].voxels, `candidate selected: ${hl.n} voxels highlighted (listed ${qs[0].voxels})`);
  await snap("selected");
  // widen its extent with the slider, then keep it at that extent
  await ev(`lnqTrainer.live.setExtent(${Math.max(1, qs[0].level - 3000)})`); await sleep(400); await idle();
  p = await ev(`lnqTrainer.state().pick`); const wide = await now();
  check(p.level < qs[0].level && wide.n >= hl.n, `extent widened: level ${qs[0].level} -> ${p.level}, ${hl.n} -> ${wide.n} voxels`);
  await snap("extent");
  await ev(`document.getElementById('auto-next').checked = false`);
  await ev(`lnqTrainer.live.answer('confirm')`); await sleep(300); await idle();
  let c = await cmds(), s2 = await now();
  check(c[c.length - 1] === "answer:confirm" && s2.kept >= wide.n, `kept: log ends with ${c[c.length - 1]}, ${s2.kept} voxels kept`);
  const kept = await ev(`(() => { const e = lnqTrainer.entries[lnqTrainer.entries.length - 1]; return { level: e.op.args.level, origin: e.origin, role: e.role, n: e.data.voxels.count }; })()`);
  check(kept.level === p.level && kept.role === "human" && kept.n === wide.n, `the log has her extent (${kept.level}), ${kept.n} voxels, as ${kept.origin} (${kept.role})`);
  await snap("kept");
  // remove the next one
  await ev(`lnqTrainer.live.selectQuestion(lnqTrainer.live.questions()[0])`); await sleep(200); await idle();
  await ev(`lnqTrainer.live.answer('remove')`); await sleep(300); await idle();
  c = await cmds(); const s3 = await now();
  check(c[c.length - 1] === "answer:remove" && s3.rm > 0, `removed: ${s3.rm} voxels marked not a node`);
  await snap("removed");
  // pass over one, then undo the removal
  await ev(`lnqTrainer.live.selectQuestion(lnqTrainer.live.questions()[0])`); await sleep(200); await idle();
  const passedId = await ev(`lnqTrainer.live.questions()[0].id`), listed = await ev(`lnqTrainer.live.questions().length`);
  await ev(`lnqTrainer.live.passOver()`); await sleep(300); await idle();
  check((await cmds()).includes("note:skip"), "pass logged as a skip");
  const left = await ev(`lnqTrainer.live.questions().map((q) => q.id)`);
  check(!left.includes(passedId) && left.length === listed - 1, `the passed candidate left the list (${listed} -> ${left.length})`);
  await ev(`lnqTrainer.live.undoLast()`); await sleep(300); await idle();
  c = await cmds(); const s4 = await now();
  check(c.includes("undo") && s4.rm === 0 && s4.kept === s2.kept, `undo took the removal back (${s4.rm} removed, ${s4.kept} kept)`);
  // outline a node the model does not show: a box on the axial slice, a corrective click, keep
  check(await ev(`lnqTrainer.live.promptTool()`), "the server offers a prompt tool");
  await ev(`lnqTrainer.live.setOutlining(true)`);
  await ev(`lnqTrainer.live.sendPrompt({ kind: 'box', lo: [20, 20, 15], hi: [28, 28, 15], new: true })`); await sleep(300); await idle();
  let ol = await ev(`lnqTrainer.live.outline()`), ohl = await now();
  check(ol && ol.count > 100 && ohl.n === ol.count, `box -> outline of ${ol?.count} voxels, highlighted ${ohl.n}`);
  await snap("outline");
  await ev(`lnqTrainer.live.sendPrompt({ kind: 'click', at: [31, 24, 15], positive: true })`); await sleep(300); await idle();
  const ol2 = await ev(`lnqTrainer.live.outline()`);
  check(ol2.count > ol.count && ol2.prompts === 2, `a click added to it: ${ol.count} -> ${ol2.count} voxels, ${ol2.prompts} prompts`);
  const keptBefore = (await now()).kept;
  await ev(`lnqTrainer.live.keepOutline()`); await sleep(300); await idle();
  const last = await ev(`(() => { const e = lnqTrainer.entries[lnqTrainer.entries.length - 1]; return { cmd: e.op.cmd, verb: e.op.args.verb, note: e.op.args.note, n: e.data.voxels?.count, what: lnqTrainer.describe(lnqTrainer.entries.length - 1).what }; })()`);
  check(last.verb === "paint" && last.note?.tool === "ellipsoid" && last.note?.prompts === 2 && last.n === ol2.count, `kept: "${last.what}", the label names its tool (${JSON.stringify(last.note)})`);
  check((await now()).kept >= keptBefore + ol2.count - 90, "the outline is drawn as kept");
  // the same with the mouse: drag a box on the axial view, then a plain click adds to it
  const r = await ev(`(() => { const b = document.getElementById('o-axial').getBoundingClientRect(); return { x: b.left, y: b.top, w: b.width, h: b.height }; })()`);
  const mouse = (type: string, x: number, y: number) => send("Input.dispatchMouseEvent", { type, x, y, button: "left", buttons: type === "mouseReleased" ? 0 : 1, clickCount: 1 });
  const cx0 = r.x + r.w * 0.47, cy0 = r.y + r.h * 0.47;
  await mouse("mousePressed", cx0, cy0);
  for (let k = 1; k <= 6; k++) await mouse("mouseMoved", cx0 + k * 6, cy0 + k * 6);
  await mouse("mouseReleased", cx0 + 36, cy0 + 36);
  await sleep(500); await idle();
  const dragged = await ev(`lnqTrainer.live.outline()`);
  check(!!dragged && dragged.prompts === 1 && dragged.count > 0, `mouse drag -> a new outline (${dragged?.count} voxels)`);
  await mouse("mousePressed", cx0 + 18, cy0 + 18); await mouse("mouseReleased", cx0 + 18, cy0 + 18);
  await sleep(500); await idle();
  const clicked = await ev(`lnqTrainer.live.outline()`);
  check(!!clicked && clicked.prompts === 2, `mouse click -> a second prompt on it (${clicked?.count} voxels)`);
  await snap("outline-mouse");
  await ev(`lnqTrainer.live.discardOutline()`);
  await ev(`lnqTrainer.live.setOutlining(false)`);
  await snap("outlined");
  // leave: the next case opens, and the first one is in the visit list
  await ev(`lnqTrainer.live.openNext()`); await sleep(300); await idle();
  await until(`lnqTrainer.visits.length === 2`, "second case");
  c = await cmds();
  check(c.includes("close") && c.filter((x: string) => x === "open").length === 2, "left the case and opened the next");
  await snap("next-case");
  check(errors.length === 0, `no console errors${errors.length ? ": " + errors.slice(0, 4).join(" | ") : ""}`);
} finally {
  await fetch(`http://localhost:${port}/json/close/${tab.id}`).catch(() => {});
  ws.close();
}
Deno.exit(failed ? 1 : 0);
