/**
 * LNQ Annotate (Steve, 2026-12-28): another class's claim on a node, made visible and easy to fix.
 * Replays Steve's MED_LYMPH_006: the axillary model fires on an inguinal node in the groin; its
 * findings (at p >= 1e-6) are accepted as axillary in step 2, which left the inguinal finding
 * "unfinished" (he saw 12 axillary findings and a 3.26 mL inguinal one on 5ff4c75; the basins of
 * f50de4b list more, so the test finds whichever inguinal finding touches them). Read-only: nothing is saved. Real mouse and key events over CDP (headless Chrome on
 * HARNESS_CDP_PORT, default 9333; a tab of its own).
 *   - on the axillary tab, the groin finding is flagged: the inguinal model is at least as sure there
 *   - on the inguinal tab, the 3.26 mL finding lists the axillary-accepted cluster it touches, and
 *     shades it in the slice views
 *   - "Make it inguinal" makes that cluster inguinal (the finding stays open); esc, then u, undoes it
 *
 *   deno run -A --no-check web/test/annotate-classes.ts http://localhost:8797
 */
const base = Deno.args[0] ?? "http://localhost:8797";
const caseId = "MED_LYMPH_006";
const port = Deno.env.get("HARNESS_CDP_PORT") ?? "9333";

const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
// deno-lint-ignore no-explicit-any
const pending = new Map<number, (v: any) => void>();
const errors: string[] = [];
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.method === "Page.javascriptDialogOpening") {
    errors.push(`a dialog: ${m.params.type} "${m.params.message}"`);
    ws.send(JSON.stringify({ id: ++id, method: "Page.handleJavaScriptDialog", params: { accept: true } }));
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
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false });
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}`); if (!ok) fails++; };
const L = "globalThis.__lnqa";
const mouse = (type: string, x: number, y: number, o: { buttons?: number } = {}) =>
  send("Input.dispatchMouseEvent", { type, x, y, button: type === "mouseMoved" ? "none" : "left", buttons: o.buttons ?? 0, clickCount: type === "mouseMoved" ? 0 : 1 });
const click = async (x: number, y: number) => { await mouse("mouseMoved", x, y); await mouse("mousePressed", x, y, { buttons: 1 }); await mouse("mouseReleased", x, y); await sleep(300); };
const key = async (k: string, code: string, vk: number) => {
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, windowsVirtualKeyCode: vk, ...(k.length === 1 ? { text: k } : {}) });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, windowsVirtualKeyCode: vk });
  await sleep(300);
};
const button = async (sel: string) => {
  await ev(`document.querySelector(${JSON.stringify(sel)}).scrollIntoView({ block: "center" })`); await sleep(150);
  const r = await ev(`(() => { const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()`) as number[];
  return r as [number, number];
};
const waitFor = async (expr: string, ms: number) => { for (let t = 0; t < ms / 100; t++) { if (await ev(expr).catch(() => false)) return true; await sleep(100); } return false; };
type Row = { key: string; status: string; id: number; anatomy: number; ml: number; peakIjk: number[] };
const rowsNow = async () => await ev(`${L}.rows()`) as Row[];

try {
  await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${caseId}&noprefetch` });
  await sleep(300);
  check(await waitFor(`${L}?.ready === true`, 120_000), `${caseId} opens`);
  check(await waitFor(`${L}.basinsReady()`, 60_000), "every model's findings are listed");

  // ── step 2, axillary at p >= 1e-6 (as Steve had it): 12 findings; the groin ones are flagged ──
  await ev(`${L}.setTab(0)`); await sleep(400);
  await ev(`${L}.setThreshold(1e-6)`); await sleep(600);
  const ax = (await rowsNow()).filter((r) => r.status === "unset");
  check(ax.length >= 12, `axillary at 1e-6 lists its findings (${ax.length}; Steve saw 12 before the basins)`);
  const groin = ax.filter((r) => r.peakIjk[2] < 200);
  const flags = await Promise.all(groin.map((r) => ev(`${L}.rivals(${JSON.stringify(r.key)})`))) as { anatomy: string; p: number; own: number }[][];
  const big = groin.reduce((a, b) => (b.ml > a.ml ? b : a), groin[0]);
  const bigFlag = flags[groin.indexOf(big)];
  check(!!bigFlag?.length && bigFlag[0].anatomy === "inguinal", `the ${big?.ml.toFixed(2)} mL axillary finding in the groin is flagged: the inguinal model is at least as sure (${JSON.stringify(bigFlag)})`);
  const shown = await ev(`[...document.querySelectorAll('#c-body tr')].find((tr) => tr.dataset.key === ${JSON.stringify(big.key)})?.querySelector('td.flag')?.textContent ?? ""`) as string;
  check(shown.includes("⚠ ing"), `…and its row says so: "${shown.trim()}"`);
  const upper = ax.filter((r) => r.peakIjk[2] > 400);
  const upperFlags = await Promise.all(upper.map((r) => ev(`${L}.rivals(${JSON.stringify(r.key)})`))) as unknown[][];
  check(upperFlags.every((f) => !f.length), `none of the ${upper.length} findings in the armpits is flagged`);
  // open it: the editor says so and points at the inguinal button
  await ev(`${L}.openKey(${JSON.stringify(big.key)})`); await sleep(500);
  const note = await ev(`document.getElementById('e-note').textContent`) as string;
  check(/inguinal model is at least as sure/.test(note), "the editor says the inguinal model is at least as sure here");
  check(await ev(`!!document.querySelector('#e-class button.hint')?.textContent.includes('ing')`) as boolean, "…and marks the inguinal button");
  await key("Escape", "Escape", 27);

  // ── Accept the rest, as axillary (what left the inguinal node unfinished) ──
  const [ax1, ay1] = await button("#b-accept-rest");
  await click(ax1, ay1); await sleep(500);
  const axDecided = (await rowsNow()).filter((r) => r.status === "accepted" && r.anatomy === 0);
  check(axDecided.length === ax.length, `Accept the rest: all ${ax.length} axillary findings accepted as axillary (${axDecided.length})`);

  // ── step 5, inguinal at 1e-6: the 3.26 mL finding Steve had open ──
  await ev(`${L}.setTab(3)`); await sleep(400);
  await ev(`${L}.setThreshold(1e-6)`); await sleep(600);
  // nearest Steve's node first (the views were at ijk 136, 190, 84)
  const d2 = (r: Row) => (r.peakIjk[0] - 136) ** 2 + (r.peakIjk[1] - 190) ** 2 + (r.peakIjk[2] - 84) ** 2;
  const ing = (await rowsNow()).filter((r) => r.status === "unset").sort((a, b) => d2(a) - d2(b));
  type Near = { id: number; status: string; anatomy: number; voxels: number };
  let f: Row | null = null, near: Near[] = [];
  for (const r of ing) {
    await ev(`${L}.openKey(${JSON.stringify(r.key)})`); await sleep(250);
    near = await ev(`${L}.near()`) as Near[];
    if (near.some((n) => n.anatomy === 0 && n.status === "accepted")) { f = r; break; }
  }
  check(!!f, `an inguinal finding touches voxels accepted as axillary: ${f ? `${f.ml.toFixed(2)} mL at ${f.peakIjk}` : "none"} (${ing.length} listed)`);
  if (!f) throw new Error("no inguinal finding touches an axillary one");
  const target = near.find((n) => n.anatomy === 0 && n.status === "accepted")!;
  const rowFlag = await ev(`[...document.querySelectorAll('#c-body tr')].find((tr) => tr.dataset.key === ${JSON.stringify(f.key)})?.querySelector('td.flag')?.textContent ?? ""`) as string;
  check(rowFlag.includes("⚠ touches ax"), `its row says so before it is opened: "${rowFlag.trim()}"`);
  check(true, `it touches #${target.id}, accepted as axillary (${JSON.stringify(near)})`);
  const nearText = await ev(`(() => { const e = document.getElementById('e-near'); return e.style.display === 'none' ? '' : e.textContent; })()`) as string;
  check(/touches #\d+ · [\d.]+ mL accepted as axillary/.test(nearText) && /Make it ing/.test(nearText), `the editor says so, with the button: "${nearText.replace(/\s+/g, " ").trim().slice(0, 120)}"`);
  const loops = await ev(`Math.max(${L}.nearLoops('axial'), ${L}.nearLoops('coronal'), ${L}.nearLoops('sagittal'))`) as number;
  check(loops > 0, `the axillary voxels are shaded in the views (${loops} loops)`);

  const shot = Deno.env.get("SHOT");   // a screenshot of this moment, for the guide
  if (shot) { await ev(`${L}.sliceTo(${JSON.stringify(f.peakIjk)})`); await ev(`${L}.toggleWhole()`); await sleep(800);
    await Deno.writeFile(shot, Uint8Array.from(atob((await send("Page.captureScreenshot", { format: "png" })).data), (ch) => ch.charCodeAt(0))); }
  // ── Make it inguinal ──
  const [bx, by] = await button("#e-near button");
  await click(bx, by); await sleep(600);
  const after = await ev(`${L}.rv.decided.find((c) => c.id === ${target.id})?.anatomy`) as number;
  check(after === 3, `"Make it inguinal": #${target.id} is now inguinal (anatomy ${after})`);
  const e = await ev(`${L}.edit()`) as { key: string } | null;
  check(e?.key === f.key, "…and the inguinal finding is still open");
  const near2 = await ev(`${L}.near()`) as { id: number }[];
  check(!near2.some((n) => n.id === target.id), "…and no longer offers it");
  const listed = (await rowsNow()).some((r) => r.id === target.id && r.status === "accepted" && r.anatomy === 3);
  check(listed, "…which the inguinal list now shows as accepted");
  const toast = await ev(`document.getElementById('toast')?.textContent ?? ''`) as string;
  check(/is now inguinal/.test(toast), `the toast says so: "${toast.trim()}"`);

  // ── esc, then u, undoes it ──
  await key("Escape", "Escape", 27);
  await key("u", "KeyU", 85);
  const undone = await ev(`${L}.rv.decided.find((c) => c.id === ${target.id})?.anatomy`) as number;
  check(undone === 0, `esc, then u: #${target.id} is axillary again (anatomy ${undone})`);

  check(errors.length === 0, `no page errors${errors.length ? `: ${errors.slice(0, 3).join(" | ")}` : ""}`);
} catch (err) {
  console.log(`FAIL ${(err as Error).message}`);
  fails++;
} finally {
  await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`).catch(() => {});
  ws.close();
}
console.log(fails ? `${fails} failed` : "all passed");
Deno.exit(fails ? 1 : 0);
