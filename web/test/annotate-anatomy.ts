/**
 * LNQ Annotate (Steve, 2026-12-28): anatomy flags from a whole-body segmentation, a case at a time as
 * the segmentation runs. Read-only: nothing is saved. Real events over CDP (headless Chrome on
 * HARNESS_CDP_PORT, default 9333; a tab of its own).
 *   --none CASE   a case with no anatomy yet: the page opens and works as before, says "not available",
 *                 and no finding has an anatomy flag
 *   --case CASE   a case with anatomy: it loads; across the four models' lists the region and overlap
 *                 flags are counted; a flagged finding's editor explains it. An axillary / inguinal
 *                 mix-up is a flag (⚠, and the suggested group's button is marked); anything else is a
 *                 note (ⓘ, no button marked); an overlap note outlines the structure it lies in;
 *                 deciding it keeps the flags
 *
 *   deno run -A --no-check web/test/annotate-anatomy.ts http://localhost:8797 --case MED_LYMPH_007 --none MED_LYMPH_090
 */
const base = Deno.args[0] ?? "http://localhost:8797";
const arg = (k: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : undefined);
const withCase = arg("--case"), noneCase = arg("--none");
const port = Deno.env.get("HARNESS_CDP_PORT") ?? "9333";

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
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false });
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}`); if (!ok) fails++; };
const L = "globalThis.__lnqa";
const waitFor = async (expr: string, ms: number) => { for (let t = 0; t < ms / 100; t++) { if (await ev(expr).catch(() => false)) return true; await sleep(100); } return false; };
type Row = { key: string; status: string; id: number; anatomy: number; ml: number };
type Flag = { kind: string; level: string; short: string; code: string; frac: number; suggest: number | null };
const open = async (c: string) => {
  await send("Page.navigate", { url: `${base}/lnq-annotate.html?case=${c}&noprefetch` });
  await sleep(300);
  check(await waitFor(`${L}?.ready === true`, 120_000), `${c} opens`);
  check(await waitFor(`${L}.basinsReady()`, 60_000), `${c}: every model's findings are listed`);
  check(await waitFor(`${L}.anatomy().state !== "loading"`, 60_000), `${c}: the anatomy is looked for`);
};
/** Every model's rows with their anatomy flags. */
const allFlags = async () => {
  const out: { tab: number; row: Row; flags: Flag[] }[] = [];
  for (const t of [0, 1, 2, 3]) {
    await ev(`${L}.setTab(${t})`); await sleep(300);
    for (const r of await ev(`${L}.rows()`) as Row[]) out.push({ tab: t, row: r, flags: await ev(`${L}.anatFlags(${JSON.stringify(r.key)})`) as Flag[] });
  }
  return out;
};

try {
  if (noneCase) {
    await open(noneCase);
    const a = await ev(`${L}.anatomy()`) as { state: string };
    check(a.state === "none", `${noneCase}: no anatomy yet (${a.state})`);
    const txt = await ev(`document.getElementById('anat-state').textContent`) as string;
    check(/not available/.test(txt), `…and the Display panel says so: "${txt}"`);
    const fl = await allFlags();
    check(fl.length > 0 && fl.every((x) => !x.flags.length), `…no finding has an anatomy flag (${fl.length} findings)`);
  }
  if (withCase) {
    await open(withCase);
    const a = await ev(`${L}.anatomy()`) as { state: string; tool: string; version: string };
    check(a.state === "ok", `${withCase}: anatomy loaded (${a.tool} ${a.version})`);
    const fl = await allFlags();
    const region = fl.filter((x) => x.flags.some((f) => f.kind === "region")), over = fl.filter((x) => x.flags.some((f) => f.kind === "overlap"));
    const names = ["axillary", "mediastinal", "abdominopelvic", "inguinal"];
    console.log(`     ${fl.length} findings; region flags ${region.length}: ${region.map((x) => { const f = x.flags.find((q) => q.kind === "region")!; return `${names[x.tab]}→${f.code.slice(7)} (${f.level}) ${x.row.ml.toFixed(2)} mL`; }).join(", ") || "none"}`);
    console.log(`     overlap flags ${over.length}: ${over.map((x) => `${names[x.tab]} ${x.flags.find((f) => f.kind === "overlap")!.short} (${x.row.ml.toFixed(2)} mL)`).join(", ") || "none"}`);
    check(fl.length > 0, "the lists have findings to judge");
    const rowsShown = async (t: number, key: string) => { await ev(`${L}.setTab(${t})`); await sleep(300);
      return await ev(`[...document.querySelectorAll('#c-body tr')].find((tr) => tr.dataset.key === ${JSON.stringify(key)})?.querySelector('td.flag')?.textContent ?? ""`) as string; };
    const regionOf = (x: { flags: Flag[] }) => x.flags.find((q) => q.kind === "region")!;
    for (const level of ["flag", "note"]) {
      const x = region.find((r) => regionOf(r).level === level);
      if (!x) continue;
      const f = regionOf(x), strong = names[x.tab] !== names[f.suggest!] && ["axillary", "inguinal"].includes(names[x.tab]) && ["axillary", "inguinal"].includes(names[f.suggest!]);
      check(strong === (level === "flag"), `${names[x.tab]} in the ${names[f.suggest!]} region is a ${level}`);
      const shown = await rowsShown(x.tab, x.row.key);
      check(shown.includes("region") && shown.includes(level === "flag" ? "⚠" : "ⓘ"), `…and shows in its row as one: "${shown.trim()}"`);
      await ev(`${L}.openKey(${JSON.stringify(x.row.key)})`); await sleep(500);
      const note = await ev(`document.getElementById('e-note').textContent`) as string;
      check(/lies in the \w+ region/.test(note), "…its editor explains it");
      const hint = await ev(`[...document.querySelectorAll('#e-class button.hint')].map((b) => b.textContent.trim())`) as string[];
      const marked = hint.some((h) => h.startsWith(names[f.suggest!].slice(0, 3)));
      const rivalToo = (await ev(`${L}.rivals(${JSON.stringify(x.row.key)})`) as unknown[] | null)?.length;
      if (level === "flag") check(marked, `…and marks the ${names[f.suggest!]} button (${hint.join(", ")})`);
      else if (!rivalToo) check(!marked, `…a note marks no button (${hint.join(", ") || "none marked"})`);
      await ev(`${L}.back()`); await sleep(200);
    }
    if (over.length) {
      const x = over[0];
      const shown = await rowsShown(x.tab, x.row.key);
      check(/%/.test(shown) && shown.includes("ⓘ"), `an overlap note shows in its row: "${shown.trim()}"`);
      await ev(`${L}.openKey(${JSON.stringify(x.row.key)})`); await sleep(500);
      const note = await ev(`document.getElementById('e-note').textContent`) as string;
      check(/lies inside the/.test(note), "…its editor explains it");
      const loops = await ev(`Math.max(${L}.anatLoops('axial'), ${L}.anatLoops('coronal'), ${L}.anatLoops('sagittal'))`) as number;
      check(loops > 0, `…and the structure is outlined (${loops} loops)`);
      // deciding it keeps the flags shown with the decision (nothing is saved)
      await ev(`${L}.reject()`); await sleep(400);
      const kept = await ev(`${L}.rv.decided[${L}.rv.decided.length - 1].flags`) as string[];
      check(kept.some((k) => k.startsWith("in:")), `the decision keeps the flags shown (${kept.join(", ")})`);
    }
    if (!region.length && !over.length) console.log("     (no finding is flagged in this case: nothing more to check)");
    // the segmentation itself, on request; the probe names the structure either way
    await ev(`${L}.setTab(0)`); await sleep(200);
    check(await ev(`${L}.showAnat()`) === false, "the anatomy is not shown until asked for");
    const [ix, iy, iz] = await ev(`(() => { const st = ${L}.st, A = 0; return null; })()`) ?? [0, 0, 0];
    // a voxel inside a labelled structure, near the middle of the scan: the probe names it
    const probe = await ev(`(() => { const st = ${L}.st; const [dx, dy, dz] = st.dims; const k = Math.floor(dz / 2);
      ${L}.sliceTo([Math.floor(dx / 2), Math.floor(dy / 2), k]);
      return ${L}.probeAt([Math.floor(dx / 2), Math.floor(dy / 2), k]); })()`) as string;
    check(/anatomy/.test(probe), `the probe names the anatomy with it hidden: "${probe.split("\n").find((l) => l.includes("anatomy"))}"`);
    void ix; void iy; void iz;
    await ev(`${L}.setShowAnat(true)`); await sleep(300);
    const px = await ev(`${L}.anatPixels('axial')`) as number;
    check(px > 1000, `Display → anatomy draws the segmentation in the views (${px} labelled pixels in the axial slice)`);
    const shot = Deno.env.get("SHOT");
    if (shot) {
      if (over.length) { await ev(`${L}.setTab(${over[0].tab})`); await sleep(300); await ev(`${L}.openKey(${JSON.stringify(over[0].row.key)})`); await sleep(600); }
      await Deno.writeFile(shot, Uint8Array.from(atob((await send("Page.captureScreenshot", { format: "png" })).data), (ch) => ch.charCodeAt(0)));
    }
    await ev(`${L}.setShowAnat(false)`); await sleep(200);
    check(await ev(`${L}.anatPixels('axial')`) === 0, "…and unticking hides it");
  }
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
