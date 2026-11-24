/**
 * Large outputs + uncapped extent, in the real page (MED_LYMPH_087: a 4 L abdominopelvic
 * conglomerate the size rule flags, but which is real):
 *   - a large node removed earlier (a reload later) is listed as removed and can be restored
 *   - the flag list + header come from the live labelling at the flag size; the size slider changes it
 *   - opening the big node selects ALL of it (no 2 M voxel cap -> no cube-shaped "ROI" edge)
 *   - the extent slider previews the new extent without touching the node; Cancel leaves it as it was
 *   - Done applies the new extent (one undo step), u restores it exactly
 *   - k keeps it as a true positive -> the flag clears, the probe says so; k again takes it back
 *   - marking the anatomy complete with an unreviewed large output asks first
 *
 *   deno run -A --no-check web/test/annotate-large.ts http://localhost:8791 [--case MED_LYMPH_087] [--shots DIR]
 */
const base = Deno.args[0] ?? "http://localhost:8791";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_087")!;
const shots = arg("--shots");
const list = await (await fetch(`http://127.0.0.1:9333/json/list`)).json();
let page = list.find((t: { type: string; url: string }) => t.type === "page" && t.url.includes("lnq-annotate"));
if (!page) page = await (await fetch(`http://127.0.0.1:9333/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map<number, (v: any) => void>();
const dialogs: string[] = [];
ws.onmessage = (e) => { const m = JSON.parse(e.data);
  if (m.method === "Page.javascriptDialogOpening") { dialogs.push(m.params.message); ws.send(JSON.stringify({ id: 900000 + dialogs.length, method: "Page.handleJavaScriptDialog", params: { accept: !m.params.message.includes("not reviewed") } })); }
  if (m.id && pending.has(m.id)) { pending.get(m.id)!(m.result ?? m); pending.delete(m.id); } };
const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => { const m = ++id; ws.send(JSON.stringify({ id: m, method, params })); return new Promise((r) => pending.set(m, r)); };
const ev = async (expr: string) => { const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails)); return r.result?.value; };
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const snap = async (name: string) => { if (!shots) return; await sleep(700); const img = await send("Page.captureScreenshot", { format: "png" }); await Deno.writeFile(`${shots}/${name}.png`, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0))); console.log(`  shot ${name}`); };
const key = (k: string) => ev(`globalThis.dispatchEvent(new KeyboardEvent('keydown', {key: '${k}', code: 'Key${k.toUpperCase()}'}))`);
let fails = 0;
const check = (ok: boolean, msg: string, extra = "") => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}${extra ? " — " + extra : ""}`); if (!ok) fails++; };

await new Promise((r) => ws.onopen = r);
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 980, deviceScaleFactor: 1, mobile: false });
await ev("globalThis.__lnqa = undefined").catch(() => {});
await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${caseId}` });
for (let t = 0; t < 400 && !(await ev("globalThis.__lnqa?.ready === true").catch(() => false)); t++) await sleep(500);
console.log(`loaded ${caseId}`);
await ev("__lnqa.setFpMl(50)");
await sleep(800);
const summary = () => ev(`__lnqa.large().map(l => ({ bit: l.bit, ml: Math.round(l.ml), kept: l.kept, removed: l.removed }))`);
console.log(`large outputs at 50 mL: ${JSON.stringify(await summary())}`);
let K = await ev(`__lnqa.large().findIndex(l => l.ml > 1000)`);
check(K >= 0, "the 4 L node is listed as a large output");
if (await ev(`__lnqa.large()[${K}].removed`)) {
  const ml = await ev(`__lnqa.st.anatomyMl()[__lnqa.large()[${K}].bit]`);
  await ev(`__lnqa.restoreLarge(${K})`); await sleep(400);
  const ml2 = await ev(`__lnqa.st.anatomyMl()[2]`);
  K = await ev(`__lnqa.large().findIndex(l => l.ml > 1000)`);
  check(K >= 0 && !(await ev(`__lnqa.large()[${K}].removed`)) && ml2 - ml > 1000, "it had been removed (earlier test save): restore puts it back as abdominopelvic", `${ml.toFixed(0)} -> ${ml2.toFixed(0)} mL`);
}
const big = { first: await ev(`(() => { const l = __lnqa.large()[${K}]; return { bit: l.bit, ml: l.ml, voxels: l.voxels, kept: l.kept, rep: l.rep }; })()`) };
// a previous run may have kept it: start from an undecided state
if (big.first.kept) { await ev(`__lnqa.keepLarge(${K})`); await sleep(300); }
check((await ev("__lnqa.flagsText()")).includes("to check"), "header flags it", await ev("__lnqa.flagsText()"));
await ev("__lnqa.setFpMl(5000)"); await sleep(600);
check((await ev("__lnqa.large().length")) === 0, "flag size 5000 mL -> nothing flagged");
await ev("__lnqa.setFpMl(50)"); await sleep(600);
K = await ev(`__lnqa.large().findIndex(l => l.ml > 1000)`);

// open it: the whole node is selected
const ml0 = await ev(`__lnqa.st.anatomyMl()[${big.first.bit}]`);
await ev(`__lnqa.gotoLarge(${K})`); await sleep(500);
const e1 = await ev("__lnqa.edit()");
check(e1 && e1.kind === "existing" && e1.voxels === big.first.voxels, "opening it selects the WHOLE node (no cap)", `${e1?.voxels} of ${big.first.voxels} voxels`);
check((await ev("__lnqa.extNote()")).includes("flag size"), "editor says it is flagged and offers Keep", await ev("__lnqa.extNote()"));
await snap("l1-open");

// extent preview: node unchanged until Done
const t0 = performance.now();
await ev("__lnqa.setExtent(0.05)");
const tGrow = Math.round(performance.now() - t0);
const e2 = await ev("__lnqa.edit()");
const ml1 = await ev(`__lnqa.st.anatomyMl()[${big.first.bit}]`);
check(e2.voxels > big.first.voxels && Math.abs(ml1 - ml0) < 1e-6 && await ev("__lnqa.adjusting()"), "extent p≥0.05 previews a bigger node; the node itself is untouched", `${e2.voxels} voxels preview in ${tGrow} ms`);
const box = await ev(`(() => { const st = __lnqa.st, g = st.pending; return g && { lo: g.box.lo, hi: g.box.hi, dims: st.dims }; })()`);
console.log(`  preview extent ijk ${box.lo} .. ${box.hi}`);
await snap("l2-preview");
await ev("__lnqa.cancel()"); await sleep(200);
const ml2 = await ev(`__lnqa.st.anatomyMl()[${big.first.bit}]`);
check(Math.abs(ml2 - ml0) < 1e-6 && !(await ev("__lnqa.adjusting()")), "Cancel leaves the node exactly as it was");

// apply an extent, undo it
await ev(`__lnqa.gotoLarge(${K})`); await sleep(300);
await ev("__lnqa.setExtent(0.9)");
const pv = (await ev("__lnqa.edit()")).voxels;
await ev("__lnqa.done()"); await sleep(200);
const ml3 = await ev(`__lnqa.st.anatomyMl()[${big.first.bit}]`);
check(Math.abs(ml3 - ml0) > 1 && pv < big.first.voxels, "Done applies the new extent", `${ml0.toFixed(0)} -> ${ml3.toFixed(0)} mL`);
await key("u"); await sleep(400);
const ml4 = await ev(`__lnqa.st.anatomyMl()[${big.first.bit}]`);
check(Math.abs(ml4 - ml0) < 1e-6, "u restores it exactly (one undo step)");
await sleep(600);

// keep it
await ev(`__lnqa.gotoLarge(${K})`); await sleep(300);
await key("k"); await sleep(600);
const l2 = await ev(`__lnqa.large()[${K}]`);
check(l2.kept && !(await ev("__lnqa.edit()")), "k keeps it as a true positive (and finishes the edit)");
check(!(await ev("__lnqa.flagsText()")).includes(`${Math.round(l2.ml)} mL`), "header no longer flags it", await ev("__lnqa.flagsText()"));
// probe over it
const r = await ev(`(() => { const b = document.getElementById('o-axial').getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; })()`);
await ev(`__lnqa.clickIjk(${JSON.stringify(l2.rep)})`); await sleep(300);
await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: r[0], y: r[1], button: "none", buttons: 0 });
await sleep(200);
const probe = await ev("__lnqa.probeText('axial')");
console.log(`  probe: ${JSON.stringify(probe)}`);
check(/kept/.test(probe ?? ""), "the data probe shows the node as kept");
check(await ev("__lnqa.nodeKept()"), "re-opening it shows it as kept");
await snap("l3-kept");
await ev("__lnqa.cancel()");

// complete gate: with an unreviewed large output of that anatomy -> a dialog (the test declines it)
const unrev = await ev(`__lnqa.large().find(l => !l.kept && !l.removed)`);
if (unrev) {
  const before = dialogs.length;
  await ev(`(() => { const el = document.querySelector('input[data-complete="${unrev.bit}"]'); el.checked = true; el.dispatchEvent(new Event('change')); return el.checked; })()`);
  await sleep(300);
  const checked = await ev(`document.querySelector('input[data-complete="${unrev.bit}"]').checked`);
  check(dialogs.length > before && !checked, "marking that anatomy complete with an unreviewed large output asks first (declined -> not complete)", dialogs.at(-1)?.split("\n")[0] ?? "");
}
// put it back undecided (so the demo starts clean) without saving
await ev(`__lnqa.keepLarge(${K})`); await sleep(300);
check(!(await ev(`__lnqa.large()[${K}].kept`)), "un-keep from the list takes the decision back");
console.log(`final (unsaved) large outputs: ${JSON.stringify(await summary())}`);
console.log(fails ? `${fails} FAILED` : "all passed");
ws.close();
Deno.exit(fails ? 1 : 0);
