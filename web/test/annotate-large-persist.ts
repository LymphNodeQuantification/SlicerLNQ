/**
 * Large-output decisions survive save -> reload (writes to the DEV db only). Uses a 5 mL flag size
 * so a small case has flagged nodes:
 *   keep -> save -> reload: still kept
 *   remove -> save -> reload: listed as removed, with its anatomy
 *   restore -> save -> reload: back, kept, and NO removed voxels left (the newest save's removed
 *   mask is authoritative -- an older save's mask must not resurrect the removal)
 *
 *   deno run -A --no-check web/test/annotate-large-persist.ts http://localhost:8791 [--case MED_LYMPH_001]
 */
const base = Deno.args[0] ?? "http://localhost:8791";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_001")!;
const cfg = await (await fetch(`${base}/config.json`)).json();
if (cfg.db === "lnq") { console.error("refusing: this test saves, and the server is on the production db"); Deno.exit(2); }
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
const ev = async (expr: string) => { const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails)); return r.result?.value; };
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let fails = 0;
const check = (ok: boolean, msg: string, extra = "") => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}${extra ? " — " + extra : ""}`); if (!ok) fails++; };
await new Promise((r) => ws.onopen = r);
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 980, deviceScaleFactor: 1, mobile: false });
const load = async () => {
  await ev("globalThis.__lnqa = undefined").catch(() => {});
  await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${caseId}` });
  for (let t = 0; t < 400 && !(await ev("globalThis.__lnqa?.ready === true").catch(() => false)); t++) await sleep(500);
  await ev("__lnqa.setFpMl(5)"); await sleep(500);
};
const comps = () => ev(`__lnqa.large().map(l => ({ bit: l.bit, voxels: l.voxels, rep: l.rep, kept: l.kept, removed: l.removed }))`);
const find = async (bit: number, voxels: number) => (await comps()).findIndex((c: any) => c.bit === bit && c.voxels === voxels);
const save = async () => { await ev("__lnqa.save(false)"); await sleep(500); };

await load();
const L0 = await comps();
console.log(`flagged at 5 mL: ${JSON.stringify(L0.map((c: any) => [c.bit, c.voxels, c.kept, c.removed]))}`);
const k0 = L0.findIndex((c: any) => !c.removed);
if (k0 < 0) { console.log("no flaggable node at 5 mL in this case"); Deno.exit(1); }
const T = L0[k0];
if (T.kept) { await ev(`__lnqa.keepLarge(${k0})`); await save(); await load(); }

// keep
await ev(`__lnqa.keepLarge(${await find(T.bit, T.voxels)})`);
await save(); await load();
let k = await find(T.bit, T.voxels);
check(k >= 0 && (await comps())[k].kept, "keep survives save -> reload");

// remove
await ev(`__lnqa.removeLarge(${k})`); await sleep(300);
await save(); await load();
const rm = (await comps()).findIndex((c: any) => c.removed && c.voxels === T.voxels);
check(rm >= 0 && (await comps())[rm].bit === T.bit, "remove survives save -> reload (listed as removed, right anatomy)");
const rejN = await ev(`(() => { let n = 0; const s = __lnqa.st.seg; for (let i = 0; i < s.length; i++) if (s[i] & 0x40) n++; return n; })()`);
console.log(`  removed voxels after reload: ${rejN}`);

// restore
await ev(`__lnqa.restoreLarge(${rm})`); await sleep(300);
await save(); await load();
k = await find(T.bit, T.voxels);
const rejN2 = await ev(`(() => { let n = 0; const s = __lnqa.st.seg; for (let i = 0; i < s.length; i++) if (s[i] & 0x40) n++; return n; })()`);
check(k >= 0 && (await comps())[k].kept && !(await comps())[k].removed, "restore survives save -> reload (back, and kept)");
check(rejN2 === rejN - T.voxels, "the restored voxels are no longer removed after reload (newest removed mask wins)", `${rejN} -> ${rejN2}`);

// leave it undecided again, and the flag size at the default
await ev(`__lnqa.keepLarge(${k})`); await save();
await ev("__lnqa.setFpMl(50)");
console.log(fails ? `${fails} FAILED` : "all passed");
ws.close();
Deno.exit(fails ? 1 : 0);
