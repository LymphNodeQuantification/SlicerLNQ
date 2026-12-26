/**
 * LNQ Annotate: every decision's time and optional confidence, the Decisions tab, and checking
 * someone's reads (Steve, 2026-12-26), driven with real keys over CDP (headless Chrome on
 * HARNESS_CDP_PORT, default 9333; the test opens a tab of its own and closes it).
 *
 *   READER (server A, whose dev user is the reader):
 *     - shift+2 then Enter accepts with confidence 2; r rejects with none; shift+5 Enter
 *     - each decision has its active time since the previous one, and how long it was open
 *     - the Decisions tab lists them in the order made; the confidence filter (and "no confidence
 *       too") narrows it; reopening your own decision and shift+4 Enter changes only its confidence
 *     - saved: the decisions file carries confidence, time_s, open_s; each anatomy save carries
 *       the case's summary (review.case)
 *   CHECKER (server B, another dev user, ?review=<reader>):
 *     - opens on the reader's decisions, filtered to confidence <= 3
 *     - Enter on an unchanged decision is an agreement (checks), not a new decision
 *     - 4 on the reader's reject overrides it (accepted as inguinal); the reject stays in history;
 *       u undoes the override
 *     - ✓ in a model tab's row agrees too
 *     - saved as the NEXT version of the reader's chain, by the checker; the reader's version is unchanged
 *     - the worklist in check mode shows the agreements and overrides
 *
 *   deno run -A --no-check web/test/annotate-check.ts http://localhost:8793 http://localhost:8794 [--case MED_LYMPH_021] [--reader pieper]
 *
 * This test SAVES: both servers must use the same LOCAL CouchDB (COUCH_URL in their conf), and the
 * case must have no saves in the reader's projects yet.
 */
const A = Deno.args[0] ?? "http://localhost:8793", B = Deno.args[1] ?? "http://localhost:8794";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_021")!;
const reader = arg("--reader", "pieper")!;
const port = Deno.env.get("HARNESS_CDP_PORT") ?? "9333";

// ── CDP, in a tab of our own ───────────────────────────────────────────────────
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
// deno-lint-ignore no-explicit-any
const ev = async (expr: string): Promise<any> => { const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails)); return r.result?.value; };
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 980, deviceScaleFactor: 1, mobile: false });
const NAMED: Record<string, [string, number]> = { Escape: ["Escape", 27], Enter: ["Enter", 13], "]": ["BracketRight", 221] };
const key = async (k: string) => {
  const nk = NAMED[k];
  const code = nk ? nk[0] : /^[0-9]$/.test(k) ? `Digit${k}` : `Key${k.toUpperCase()}`;
  const vk = nk ? nk[1] : k.toUpperCase().charCodeAt(0);
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, windowsVirtualKeyCode: vk, text: nk && k.length > 1 ? undefined : k });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, windowsVirtualKeyCode: vk });
  await sleep(200);
};
/** shift+digit (US layout: shift+2 is "@"). */
const shiftDigit = async (d: number) => {
  const ch = "!@#$%"[d - 1];
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: ch, code: `Digit${d}`, windowsVirtualKeyCode: 48 + d, modifiers: 8, text: ch });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: ch, code: `Digit${d}`, windowsVirtualKeyCode: 48 + d, modifiers: 8 });
  await sleep(200);
};
const L = "globalThis.__lnqa";
const open = async (base: string, query: string) => {
  await ev("globalThis.__lnqa = undefined").catch(() => {});
  await send("Page.navigate", { url: `${base}/lnq-annotate.html?${query}` });
  for (let t = 0; t < 400 && !(await ev(`${L}?.ready === true`).catch(() => false)); t++) await sleep(500);
  if (!(await ev(`${L}?.ready === true`).catch(() => false))) throw new Error(`the page did not load: ${await ev("document.getElementById('status')?.textContent").catch(() => "?")}`);
  await sleep(800);
  await send("Runtime.evaluate", { expression: "document.body.focus()" });
};
const saveNow = async () => {
  await key("s");
  for (let t = 0; t < 120 && !/saved|nothing changed|FAILED/.test(await ev(`document.getElementById("save-state").textContent`)); t++) await sleep(250);
  return await ev(`document.getElementById("save-state").textContent`) as string;
};
const setSelect = (sel: string, v: string) => ev(`(() => { const s = document.querySelector(${JSON.stringify(sel)}); s.value = ${JSON.stringify(v)}; s.dispatchEvent(new Event("change")); })()`);
const setCheck = (sel: string, on: boolean) => ev(`(() => { const s = document.querySelector(${JSON.stringify(sel)}); s.checked = ${on}; s.dispatchEvent(new Event("change")); })()`);
const text = (sel: string) => ev(`document.querySelector(${JSON.stringify(sel)})?.textContent ?? ""`) as Promise<string>;
const couchJson = (id: string, att?: string) => ev(`fetch("couch/" + encodeURIComponent(${JSON.stringify(id)})${att ? ` + "/" + encodeURIComponent(${JSON.stringify(att)})` : ""}).then((r) => r.ok ? r.json() : null)`);
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}`); if (!ok) fails++; };
type DRow = { key: string; id: number; status: string; anatomy: number; by: string; confidence: number | null; timeS: number; openS: number; checks: string[]; history: string[][]; checked: boolean };

try {
  // ── the reader ────────────────────────────────────────────────────────────────
  await open(A, `case=${caseId}&noprefetch`);
  const me = await ev(`${L}.cfg.user`);
  check(me === reader, `server A signs in as the reader (${me})`);
  if (await ev(`${L}.st.events.find((e) => e.kind === "open").resumed`)) throw new Error(`${caseId} already has saves in ${reader}'s projects: use another --case`);
  const counts = await ev(`[0,1,2,3].map((b) => ${L}.rv.progress(b).total)`) as number[];
  const bit = counts.indexOf(Math.max(...counts));
  console.log(`findings per model at p 0.5: ${counts.join(" / ")} -> anatomy ${bit}`);
  await ev(`${L}.setTab(${bit})`); await sleep(300);
  await key("n");
  check((await ev(`${L}.edit()`))?.status === "unset", "n opens an unset finding");
  await shiftDigit(2);
  check((await ev(`${L}.edit()`)).conf === 2, "shift+2 sets its confidence to 2");
  check(await ev(`document.querySelector('#e-conf button[data-conf="2"]').classList.contains("on")`), "the 2 button shows it");
  await sleep(1500);                                     // the finding is open a while
  await key("Enter");
  let d = await ev(`${L}.rv.decided.map((c) => ({ id: c.id, status: c.status, conf: c.confidence, timeS: c.timeS, openS: c.openS, by: c.by }))`);
  check(d.length === 1 && d[0].status === "accepted" && d[0].conf === 2, "Enter accepts it with confidence 2");
  check(d[0].openS >= 1.2 && d[0].timeS >= d[0].openS, `its time is recorded: ${d[0].timeS} s since the case opened, ${d[0].openS} s open`);
  check((await ev(`${L}.edit()`))?.conf === null, "the next finding opens with no confidence");
  await sleep(600);
  await key("r");
  await shiftDigit(5); await shiftDigit(3); await shiftDigit(3);
  check((await ev(`${L}.edit()`)).conf === null, "shift+3 twice clears it again");
  await shiftDigit(5);
  await key("Enter");
  d = await ev(`${L}.rv.decided.map((c) => ({ id: c.id, key: c.key, status: c.status, conf: c.confidence, timeS: c.timeS, decidedAt: c.decidedAt }))`);
  check(d.length === 3 && d[1].status === "rejected" && d[1].conf === null && d[2].conf === 5, "r rejects with no confidence; shift+5 Enter accepts with 5");
  check(d[1].timeS > 0.4 && d[1].timeS < 5, `the reject's time is since the previous decision (${d[1].timeS} s)`);
  await key("Escape");

  // a decided finding reopened in its model tab keeps its row
  await ev(`${L}.openKey("${d[0].key}")`); await sleep(300);
  check(await ev(`!!document.querySelector('#c-body tr.cur[data-key="${d[0].key}"]')`), "a decided finding reopened in its tab keeps its row, highlighted");
  await key("Escape");

  // the Decisions tab
  await ev(`${L}.setTab("decisions")`); await sleep(300);
  let rows = await ev(`${L}.dRows()`) as DRow[];
  check(rows.map((r) => r.id).join() === d.map((x: { id: number }) => x.id).join(), "the Decisions tab lists every decision in the order made");
  check((await text("#d-title")) === "Your decisions" && /3 of 3 shown · 1 without a confidence/.test(await text("#d-sum")), `its summary: ${await text("#d-sum")}`);
  await setSelect("#d-cut", "2");
  rows = await ev(`${L}.dRows()`);
  check(rows.length === 1 && rows[0].confidence === 2, "confidence ≤ 2 shows only the confidence-2 decision");
  await setCheck("#d-unrated", true);
  rows = await ev(`${L}.dRows()`);
  check(rows.length === 2 && rows.some((r) => r.confidence === null), "“no confidence too” adds the unrated one");
  await setCheck("#d-unrated", false);
  await setSelect("#d-cut", "all");
  // your own decision again: only its confidence changes
  const k5 = d[2].key;
  await ev(`document.querySelector('#d-body tr[data-key="${k5}"]').click()`); await sleep(400);
  let e = await ev(`${L}.edit()`);
  check(e?.key === k5 && e.conf === 5 && e.by === reader, "clicking a row opens it, with its confidence (5)");
  check(await ev(`!!document.querySelector('#d-body tr.cur[data-key="${k5}"]')`), "its row stays in the list, highlighted, while it is open");
  check(/^you:/.test(await text("#e-who")) && (await text("#b-accept")).startsWith("Accept"), `the editor says who decided it: "${await text("#e-who")}"`);
  check(await ev(`document.getElementById("d-edit-slot").contains(document.getElementById("edit-box"))`), "the editor shows in the Decisions tab");
  await shiftDigit(4); await key("Enter");
  const c5 = await ev(`(() => { const c = ${L}.rv.decided.find((x) => x.key === "${k5}"); return { conf: c.confidence, at: c.decidedAt, h: c.history.length, status: c.status }; })()`);
  check(c5.conf === 4 && c5.at === d[2].decidedAt && c5.h === 0 && c5.status === "accepted", "shift+4 Enter changes only its confidence (same decision, same time, no history)");
  // (the next row has opened: an open decision is out of the list while it is edited)
  await key("Escape");
  check(await ev(`${L}.rv.decided.length`) === 3, "still three decisions");
  // n steps the rows
  await key("n");
  check((await ev(`${L}.edit()`))?.key === d[0].key, "n on the Decisions tab opens the first row");
  await key("n");
  check((await ev(`${L}.edit()`))?.key === d[1].key, "n again, the next");
  await key("Escape");
  const st = await saveNow();
  check(/saved/.test(st), `saved: ${st}`);
  const proj = await ev(`Object.fromEntries(Object.entries(${L}.cfg.projects).map(([a, p]) => [a, p.project_id]))`) as Record<string, string>;
  const anat = (await ev(`${L}.st.models.map((m) => m.anatomy)`)) as string[];
  const annId = (a: string, v: number) => `annotation:lnqweb.${proj[a].slice(8, 16)}.${caseId}.v${String(v).padStart(3, "0")}`;
  const v1 = await couchJson(annId(anat[bit], 1));
  check(!!v1 && v1.created_by === reader && v1.review?.case?.decisions === 3 && v1.review.case.by_confidence["2"] === 1 && v1.review.case.by_confidence.none === 1,
    `the ${anat[bit]} save carries the case's summary: ${JSON.stringify(v1?.review?.case)}`);
  const rj = await couchJson(v1.review_ref.blob_id, v1.review_ref.attachment);
  const rc = (rj?.clusters ?? []) as { id: number; confidence: number | null; time_s: number; open_s: number; history: unknown[]; checks: unknown[] }[];
  check(rc.length === 3 && rc.map((c) => c.confidence).join() === "2,,4" && rc.every((c) => c.time_s > 0 && Array.isArray(c.history) && Array.isArray(c.checks)) && rc[0].open_s >= 1.2,
    `the decisions file has confidence, time_s, open_s for each: ${JSON.stringify(rc.map((c) => [c.id, c.confidence, c.time_s, c.open_s]))}`);
  const evRef = v1.events_ref;
  const evText = await ev(`fetch("couch/" + encodeURIComponent(${JSON.stringify(evRef.blob_id)}) + "/" + encodeURIComponent(${JSON.stringify(evRef.attachment)})).then((r) => r.text())`) as string;
  const evs = evText.trim().split("\n").map((l) => JSON.parse(l));
  check(evs.filter((x) => x.kind === "decide").every((x) => "time_s" in x && "confidence" in x) && evs.some((x) => x.kind === "set-confidence") && evs.some((x) => x.kind === "confidence"),
    `the operation log has every decision with its time and confidence (${evs.length} events)`);

  // ── the checker ───────────────────────────────────────────────────────────────
  // the cutoff is remembered per browser: forget it, to see the default
  await send("Page.navigate", { url: `${B}/help/cheatsheet.html` }); await sleep(500);
  await ev(`Object.keys(localStorage).filter((k) => k.startsWith("lnqa.dcut.")).forEach((k) => localStorage.removeItem(k))`);
  await open(B, `case=${caseId}&review=${reader}&noprefetch`);
  const who = await ev(`${L}.cfg.user`);
  check(who !== reader && (await ev(`${L}.cfg.reviewOf`)) === reader, `server B signs in as ${who}, checking ${reader}'s reads`);
  check(/checking/.test(await text("#study")), `the header says so: "${await text("#study")}"`);
  check((await ev(`${L}.tab()`)) === "decisions", "it opens on the Decisions tab");
  check(JSON.stringify(await ev(`${L}.dFilter()`)) === JSON.stringify({ cut: "3", unrated: false }), "filtered to confidence ≤ 3 at first");
  rows = await ev(`${L}.dRows()`);
  check(rows.length === 1 && rows[0].key === d[0].key && rows[0].by === reader, "only the confidence-2 decision passes");
  check((await text("#d-title")) === `${reader}'s decisions` && /1 shown not checked yet/.test(await text("#d-sum")), `summary: ${await text("#d-sum")}`);
  await key("n");
  e = await ev(`${L}.edit()`);
  check(e?.key === d[0].key && e.conf === null, "n opens it; the checker's confidence starts empty");
  check((await text("#b-accept")).startsWith("Agree") && (await text("#b-reject")).startsWith("Override"), `the buttons: "${await text("#b-accept")}" / "${await text("#b-reject")}"`);
  check(new RegExp(`^${reader}:.*confidence 2`).test(await text("#e-who")), `the editor shows the reader's decision: "${await text("#e-who")}"`);
  await shiftDigit(5); await key("Enter");
  let c1 = await ev(`(() => { const c = ${L}.rv.decided.find((x) => x.key === "${d[0].key}"); return { by: c.by, conf: c.confidence, status: c.status, checks: c.checks.map((k) => [k.by, k.confidence]), h: c.history.length }; })()`);
  check(c1.by === reader && c1.conf === 2 && c1.status === "accepted" && c1.h === 0 && JSON.stringify(c1.checks) === JSON.stringify([[who, 5]]),
    "Enter on the unchanged decision is an agreement (the decision stays the reader's)");
  check((await ev(`${L}.edit()`)) === null && /0 shown not checked yet/.test(await text("#d-sum")), "nothing left to check at ≤ 3");
  await setSelect("#d-cut", "all");
  rows = await ev(`${L}.dRows()`);
  check(rows.length === 3, "any confidence: all three");
  await ev(`${L}.openDecision("${d[1].key}")`); await sleep(300);
  check((await text("#b-reject")).startsWith("Agree: false positive") && (await text("#b-accept")).startsWith("Override"), "on the reader's reject: Agree is r, Override is accept");
  await key("4");
  let c2 = await ev(`(() => { const c = ${L}.rv.decided.find((x) => x.key === "${d[1].key}"); return { by: c.by, status: c.status, anatomy: c.anatomy, h: c.history.map((x) => [x.status, x.by]) }; })()`);
  check(c2.status === "accepted" && c2.anatomy === 3 && c2.by === who && JSON.stringify(c2.h) === JSON.stringify([["rejected", reader]]),
    "4 overrides the reject: accepted as inguinal, by the checker, the reject kept in history");
  check((await ev(`${L}.edit()`))?.key === d[2].key, "and the next decision not checked yet opens");
  await key("Escape");
  await key("u");
  c2 = await ev(`(() => { const c = ${L}.rv.decided.find((x) => x.key === "${d[1].key}"); return { by: c.by, status: c.status, h: c.history.length }; })()`);
  check(c2.status === "rejected" && c2.by === reader && c2.h === 0, "u undoes the override");
  await ev(`${L}.openDecision("${d[1].key}")`); await sleep(300);
  await key("4");
  // ✓ in a model tab's row agrees too
  await ev(`${L}.setTab(${bit})`); await sleep(300);
  await ev(`${L}.quickDecide("${d[2].key}", "accepted")`); await sleep(200);
  const c3 = await ev(`${L}.rv.decided.find((x) => x.key === "${d[2].key}").checks.map((k) => k.by)`);
  check(JSON.stringify(c3) === JSON.stringify([who]), "✓ on the reader's accept in the list agrees with it");
  const st2 = await saveNow();
  check(/saved/.test(st2), `the checker saved: ${st2}`);
  const v2 = await couchJson(annId(anat[bit], 2));
  // inguinal: the next version of whatever the chain had (the reader may never have saved it)
  const v2i = (await couchJson(annId("inguinal", 2))) ?? (await couchJson(annId("inguinal", 1)));
  check(!!v2 && v2.created_by === who && v2.predecessor === annId(anat[bit], 1), `the next version of the reader's ${anat[bit]} chain, by ${who}`);
  check(!!v2i && v2i.created_by === who, "and of the inguinal chain (the override moved a finding there)");
  const v1again = await couchJson(annId(anat[bit], 1));
  check(v1again?.created_by === reader && v1again.review_ref.blob_id === v1.review_ref.blob_id, "the reader's own version is unchanged");
  const rj2 = await couchJson(v2.review_ref.blob_id, v2.review_ref.attachment);
  const byId = Object.fromEntries((rj2.clusters as { id: number }[]).map((c) => [c.id, c])) as Record<number, { by: string; checks: { by: string }[]; history: { by: string; status: string }[] }>;
  check(byId[d[0].id].checks[0]?.by === who && byId[d[2].id].checks[0]?.by === who && byId[d[1].id].by === who && byId[d[1].id].history[0]?.by === reader,
    "saved: the agreements in checks, the override with the reader's reject in history");
  check(v2.review.case.agreed === 2 && v2.review.case.overridden === 1 && v2.review.case.review_of === reader, `the case summary: ${JSON.stringify(v2.review.case)}`);

  // the worklist, checking
  await ev("globalThis.__lnqa = undefined").catch(() => {});
  await send("Page.navigate", { url: `${B}/lnq-annotate-worklist.html?review=${reader}` });
  for (let t = 0; t < 60 && !/cases/.test(await ev(`document.getElementById("status")?.textContent ?? ""`).catch(() => "")); t++) await sleep(250);
  const row = await ev(`[...document.querySelectorAll("#rows tr")].map((r) => r.textContent).find((t) => t.includes(${JSON.stringify(caseId)})) ?? ""`) as string;
  check(/2 agreed/.test(row) && /1 overridden/.test(row) && /≤ 2/.test(row), `the worklist row: ${row.replace(/\s+/g, " ").slice(0, 200)}`);
  check(/checking/.test(await text("#study")), "the worklist says it is checking");
  check(await ev(`[...document.querySelectorAll("#rows tr")].length`) > 0 && await ev(`(() => { const r = [...document.querySelectorAll("#rows tr")][0]; return true; })()`), "rows listed");
  await send("Page.navigate", { url: `${B}/lnq-annotate-worklist.html` });
  for (let t = 0; t < 60 && !/cases/.test(await ev(`document.getElementById("status")?.textContent ?? ""`).catch(() => "")); t++) await sleep(250);
  check(await ev(`[...document.querySelectorAll("#study a")].some((a) => a.textContent === "check ${reader}'s reads")`), `the checker's own worklist links to "check ${reader}'s reads"`);
} finally {
  check(errors.length === 0, `no page exceptions${errors.length ? ": " + errors.slice(0, 3).join(" | ") : ""}`);
  await fetch(`http://127.0.0.1:${port}/json/close/${page.id}`).catch(() => {});
  console.log(fails ? `\n${fails} FAILED` : "\nall passed");
  ws.close();
}
Deno.exit(fails ? 1 : 0);
