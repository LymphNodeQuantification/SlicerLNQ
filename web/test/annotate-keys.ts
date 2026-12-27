/**
 * LNQ Annotate: going through a model's findings from the keyboard (Steve, 2026-12-26), over CDP
 * (headless Chrome on HARNESS_CDP_PORT, default 9333), with real key events. Nothing is saved.
 *   - a click on the first row opens it; ↓ / ↑ open the next / previous row and the slices jump to
 *     it; ↑ on the first row stays there; shift+↓ steps a slice and keeps the finding open
 *   - space hides and shows the overlays with a finding open
 *   - → / ← move the threshold a tenth of a decade (0.5 -> 0.63, 0.5 -> 0.4) and the list follows
 *   - the threshold raised past the open finding's peak closes it: no outline left (the 2026-12-26
 *     report: it stayed outlined below the threshold); lowered, the open finding takes its new extent
 *   - picking another row while the open one has a changed extent opens the other, no Esc
 *     (the changed one stays unset); a decided one opened and left goes back to its decision
 *
 *   deno run -A --no-check web/test/annotate-keys.ts http://localhost:8791 [--case MED_LYMPH_047]
 */
const base = Deno.args[0] ?? "http://localhost:8791";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_047")!;
const port = Deno.env.get("HARNESS_CDP_PORT") ?? "9333";

// ── CDP: a tab of our own, closed at the end ─────────────────────────────────
const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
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
await send("Emulation.setFocusEmulationEnabled", { enabled: true });
const NAMED: Record<string, [string, number]> = { ArrowUp: ["ArrowUp", 38], ArrowDown: ["ArrowDown", 40], ArrowLeft: ["ArrowLeft", 37],
  ArrowRight: ["ArrowRight", 39], " ": ["Space", 32], Escape: ["Escape", 27] };
const key = async (k: string, shift = false) => {
  const [code, vk] = NAMED[k];
  const modifiers = shift ? 8 : 0;
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, windowsVirtualKeyCode: vk, modifiers, text: k === " " ? " " : undefined });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, windowsVirtualKeyCode: vk, modifiers });
  await sleep(250);
};
const clickRow = async (rowKey: string) => {
  // the row may be below the list's visible part: into view first (as a reader would scroll to it)
  const [x, y] = await ev(`(() => { const td = document.querySelector('#c-body tr[data-key="${rowKey}"] td:nth-child(3)'); td.scrollIntoView({ block: "nearest" }); const r = td.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()`);
  for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) {
    await send("Input.dispatchMouseEvent", { type, x, y, button: type === "mouseMoved" ? "none" : "left", buttons: type === "mousePressed" ? 1 : 0, clickCount: type === "mouseMoved" ? 0 : 1 });
  }
  await sleep(400);
};
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}`); if (!ok) fails++; };
const L = "globalThis.__lnqa";
type Row = { key: string; id: number; status: string; voxels: number; peakIjk: number[]; peakP: number };
const rowsNow = async () => await ev(`${L}.rows()`) as Row[];
const editNow = async () => await ev(`${L}.edit()`) as { key: string; status: string; voxels: number; steps: number; lifted: boolean } | null;

try {
  await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${caseId}&noprefetch` });
  for (let t = 0; t < 400 && !(await ev("globalThis.__lnqa?.ready === true").catch(() => false)); t++) await sleep(500);
  if (!(await ev("globalThis.__lnqa?.ready === true").catch(() => false))) throw new Error("the page did not load");
  await sleep(800);
  await ev("document.body.focus()");
  const counts = await ev(`[0,1,2,3].map((b) => ${L}.rv.progress(b).total)`) as number[];
  const bit = counts.indexOf(Math.max(...counts));
  await ev(`${L}.setTab(${bit})`); await ev(`${L}.setThreshold(0.5)`); await sleep(600);
  let rows = await rowsNow();
  console.log(`${caseId}: anatomy ${bit}, ${rows.length} findings at p 0.5`);
  check(rows.length >= 4, "enough findings to step through");

  // ── click, then ↓ / ↑ ──────────────────────────────────────────────────────
  await clickRow(rows[0].key);
  check((await editNow())?.key === rows[0].key, "a click on the first row opens it");
  check(await ev(`${L}.sliceIndex()`) === rows[0].peakIjk[2], "…and the axial is at its peak");
  await key("ArrowDown");
  check((await editNow())?.key === rows[1].key, "↓ opens the second row");
  check(await ev(`${L}.sliceIndex()`) === rows[1].peakIjk[2], `…and the axial jumped to it (${rows[1].peakIjk[2]})`);
  await key("ArrowDown");
  check((await editNow())?.key === rows[2].key, "↓ again: the third");
  await key("ArrowUp"); await key("ArrowUp");
  check((await editNow())?.key === rows[0].key, "↑ ↑: back to the first");
  await key("ArrowUp");
  check((await editNow())?.key === rows[0].key, "↑ on the first row stays there");
  const z0 = await ev(`${L}.sliceIndex()`);
  await ev(`(() => { const r = document.getElementById("o-axial").getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()`)
    .then(([x, y]: number[]) => send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y, button: "none", buttons: 0 }));
  await key("ArrowDown", true);
  check(Math.abs((await ev(`${L}.sliceIndex()`)) - z0) === 1 && (await editNow())?.key === rows[0].key, "shift+↓ steps one slice and keeps the finding open");

  // ── space ──────────────────────────────────────────────────────────────────
  await key(" ");
  check(await ev(`${L}.overlaysHidden()`) === true && (await editNow())?.key === rows[0].key, "space hides the overlays (the finding stays open)");
  await key(" ");
  check(await ev(`${L}.overlaysHidden()`) === false, "space shows them again");

  // ── ← / → ──────────────────────────────────────────────────────────────────
  await key("Escape");
  const n05 = (await rowsNow()).length;
  await key("ArrowRight"); await sleep(500);
  const pUp = await ev(`${L}.threshold()`) as number, nUp = (await rowsNow()).length;
  check(Math.abs(pUp - 0.631) < 0.002, `→ raises p 0.5 to ${pUp.toFixed(3)} (a tenth of a decade)`);
  check(nUp <= n05, `…and the list follows (${n05} -> ${nUp})`);
  await key("ArrowLeft"); await key("ArrowLeft"); await sleep(500);
  const pDn = await ev(`${L}.threshold()`) as number, nDn = (await rowsNow()).length;
  check(Math.abs(pDn - 0.398) < 0.002 && nDn >= n05, `← ← lowers it to ${pDn.toFixed(3)}, ${nDn} findings`);
  check(await ev(`document.getElementById("thr-v").textContent`) === "p ≥ 0.40", "the slider's label says p ≥ 0.40");

  // ── the threshold leaves the open finding out: it closes ───────────────────
  await ev(`${L}.setThreshold(0.5)`); await sleep(600);
  rows = await rowsNow();
  const weak = rows.filter((r) => r.status === "unset").sort((a, b) => a.peakP - b.peakP)[0];
  await clickRow(weak.key);
  await ev(`${L}.sliceTo(${JSON.stringify(weak.peakIjk)})`); await sleep(400);
  check((await editNow())?.key === weak.key && (await ev(`${L}.antsLoops("axial")`)) > 0, `the weakest finding (peak p ${weak.peakP.toFixed(3)}) is open and outlined`);
  for (let k = 0; k < 40 && (await editNow()); k++) await key("ArrowRight");
  await sleep(500);
  const pNow = await ev(`${L}.threshold()`) as number;
  check((await editNow()) === null, `raised to p ${pNow.toFixed(3)}, past its peak: it is closed`);
  check((await ev(`${L}.antsLoops("axial")`)) === 0, "…and no outline of it is left");
  check(!(await rowsNow()).some((r) => r.key === weak.key), "…and it is not in the list");

  // ── lowered: the open finding takes its new extent ─────────────────────────
  await ev(`${L}.setThreshold(0.5)`); await sleep(600);
  rows = await rowsNow();
  const big = rows[0];
  await clickRow(big.key);
  const v0 = (await editNow())!.voxels;
  await key("ArrowLeft"); await key("ArrowLeft"); await key("ArrowLeft"); await sleep(600);
  const e1 = await editNow();
  check(!!e1 && e1.voxels > v0 && (await rowsNow()).some((r) => r.key === e1.key), `lowered 3 tenths: still open, ${v0} -> ${e1?.voxels} voxels, and listed`);
  await key("Escape");

  // ── picking another row drops the changed extent, no Esc ───────────────────
  await ev(`${L}.setThreshold(0.5)`); await sleep(600);
  rows = await rowsNow();
  await clickRow(rows[0].key);
  await ev(`${L}.setExtent(0.2)`); await sleep(300);
  check(((await editNow())?.steps ?? 0) > 0, "the open finding's extent is changed (local threshold)");
  await clickRow(rows[1].key);
  check((await editNow())?.key === rows[1].key, "a click on another row opens it, no Esc needed");
  check(/dropped/.test(await ev(`document.getElementById("toast").textContent`)), "…and the toast says the change was dropped");
  check((await rowsNow()).find((r) => r.key === rows[0].key)?.status === "unset", "…the first stays unset (not decided)");

  // ── a decided one, opened and left with ↓, keeps its decision ──────────────
  await key("Escape");
  await clickRow(rows[0].key);
  await ev(`${L}.accept()`); await sleep(400);
  const acc = (await ev(`${L}.rv.decided.map((c) => ({ key: c.key, status: c.status }))`) as { key: string; status: string }[]).at(-1)!;
  check(acc.status === "accepted", `#${acc.key} accepted`);
  rows = await rowsNow();
  const at = rows.findIndex((r) => r.key === acc.key);
  await clickRow(acc.key);
  check((await editNow())?.lifted === true, "opened again from the list (taken out of the decisions meanwhile)");
  await key(at < rows.length - 1 ? "ArrowDown" : "ArrowUp");
  check((await ev(`${L}.rv.decided.some((c) => c.key === "${acc.key}" && c.status === "accepted")`)) === true, "…left with an arrow key: it is accepted, as before");
  await ev(`${L}.undo()`);
} finally {
  if (errors.length) { console.log("page errors:", errors); fails++; }
  console.log(fails ? `${fails} FAILED` : "all passed");
  await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`).catch(() => {});
  ws.close();
  Deno.exit(fails ? 1 : 0);
}
