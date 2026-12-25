/**
 * Sign-in end to end, in a real browser, against the LOCAL production-shaped stack
 * (SlicerLNQ-Chronicler/ops/lnq-auth/e2e/local_stack.py: password or fake Google -> lnq-auth -> Caddy
 * -> a local CouchDB with proxy auth). Never point it at lnq-chronicle: it signs in with test accounts
 * and saves.
 *
 *   deno run -A --no-check web/test/annotate-auth-e2e.ts http://localhost:8443 --couch-conf LOCAL.conf
 *
 * Checks: Tagwa (idris) signs in on the password form; the worklist and a case open as idris on
 * production `lnq`; a save is attributed to idris; the session expiring MID-SAVE shows the sign-in
 * prompt, a popup password sign-in, and the same save then completes with the edits intact; a viewer
 * (via the Google button) sees a view-only app that cannot save; the practice app is the dev db;
 * sign out.
 */
const base = Deno.args[0] ?? "http://localhost:8443";
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
const caseId = arg("--case", "MED_LYMPH_001")!;
const password = arg("--password", "local stack test password")!;      // local_stack.TEST_PASSWORD
const confPath = arg("--couch-conf");
if (!confPath) { console.error("--couch-conf LOCAL.conf is required (the local CouchDB this stack uses)"); Deno.exit(2); }
if (!/^http:\/\/(localhost|127\.0\.0\.1):/.test(base)) { console.error("refusing: only the local stack"); Deno.exit(2); }
const conf = Object.fromEntries((await Deno.readTextFile(confPath)).split("\n").filter((l) => l.includes("=") && !l.startsWith("#"))
  .map((l) => [l.slice(0, l.indexOf("=")), l.slice(l.indexOf("=") + 1)]));
const couchGet = async (db: string, q: string) =>
  (await fetch(`${conf.COUCH_URL}/${db}/${q}`, { headers: { authorization: "Basic " + btoa(`admin:${conf.COUCHDB_ADMIN_PASSWORD}`) } })).json();

const CDP = "http://127.0.0.1:9333";
type Tab = { send: (m: string, p?: Record<string, unknown>) => Promise<any>; ev: (e: string, gesture?: boolean) => Promise<any>; close: () => void };
async function attach(wsUrl: string): Promise<Tab> {
  const ws = new WebSocket(wsUrl);
  let id = 0;
  const pending = new Map<number, (v: any) => void>();
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.method === "Page.javascriptDialogOpening") ws.send(JSON.stringify({ id: 900000 + Math.floor(Math.random() * 1000), method: "Page.handleJavaScriptDialog", params: { accept: true } }));
    if (m.id && pending.has(m.id)) { pending.get(m.id)!(m.result ?? m); pending.delete(m.id); }
  };
  await new Promise((r) => ws.onopen = r);
  const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => { const m = ++id; ws.send(JSON.stringify({ id: m, method, params })); return new Promise((r) => pending.set(m, r)); };
  const ev = async (expr: string, gesture = false) => {
    const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true, userGesture: gesture });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails));
    return r.result?.value;
  };
  await send("Runtime.enable"); await send("Page.enable");
  return { send, ev, close: () => ws.close() };
}
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let fails = 0;
const check = (ok: boolean, msg: string, extra = "") => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}${extra ? " — " + extra : ""}`); if (!ok) fails++; };
const until = async (f: () => Promise<boolean>, ms = 30000) => { const t0 = Date.now(); while (Date.now() - t0 < ms) { if (await f().catch(() => false)) return true; await sleep(250); } return false; };

const target = await (await fetch(`${CDP}/json/new?about:blank`, { method: "PUT" })).json();
const tab = await attach(target.webSocketDebuggerUrl);
await tab.send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 980, deviceScaleFactor: 1, mobile: false });
const COOKIE = { name: "__Host-lnq_session", url: `${base}/` };
await tab.send("Network.deleteCookies", COOKIE);
const href = () => tab.ev("location.href");

/** Fill in and send the password form that `t` is showing. */
const pwSignIn = async (t: Tab, user: string, pw: string) => {
  await until(async () => (await t.ev("!!document.querySelector('input[name=password]')")) === true);
  await t.ev(`(() => { const f = document.querySelector('form'); f.user.value = ${JSON.stringify(user)};
    f.password.value = ${JSON.stringify(pw)}; f.requestSubmit(); })()`, true);
};
const onLoginPage = async () => String(await href()).includes("/auth/login") &&
  (await tab.ev("!!document.querySelector('input[name=password]')")) === true;
/** Sign in on the fake Google chooser that `t` is showing (account index in local_stack's list). */
const choose = async (t: Tab, acct: number) => {
  await until(async () => (await t.ev("!!document.getElementById('acct-" + acct + "')")) === true);
  await t.ev(`document.getElementById('acct-${acct}').click()`, true);
};
const openCase = async (prefix: string) => {
  await tab.ev("globalThis.__lnqa = undefined").catch(() => {});
  await tab.send("Page.navigate", { url: `${base}/${prefix}/lnq-annotate.html?case=${caseId}` });
  return until(async () => (await tab.ev("globalThis.__lnqa?.ready === true")) === true, 200000);
};

// 1. sign in as Tagwa on the password form (a wrong password first)
await tab.send("Page.navigate", { url: `${base}/annotate/` });
check(await until(onLoginPage), "opening /annotate/ without a session shows the sign-in page", String(await href()));
await pwSignIn(tab, "idris", "not her password at all");
await until(async () => (await tab.ev("!!document.querySelector('.err')")) === true);
const err = await tab.ev("document.querySelector('.err')?.textContent ?? ''");
check(err.includes("Wrong username or password") && (await tab.ev("document.querySelector('input[name=user]').value")) === "idris",
  "a wrong password says so and keeps the username", err);
await pwSignIn(tab, "idris", password);
check(await until(async () => String(await href()).endsWith("/annotate/lnq-annotate-worklist.html")), "with her password she lands on the worklist", String(await href()));
await until(async () => (await tab.ev("document.querySelectorAll('#rows tr.case').length")) > 0);
const wl = await tab.ev(`({ who: document.getElementById('who').textContent, dev: getComputedStyle(document.getElementById('dev')).display, rows: document.querySelectorAll('#rows tr.case').length })`);
check(wl.who.includes("Tagwa Idris") && wl.dev === "none" && wl.rows === 90, "worklist: signed in as Tagwa, production (no DEV banner), 90 cases", JSON.stringify(wl));

// 2. a case, as idris, on production lnq
check(await openCase("annotate"), "a case opens behind the sign-in (payloads, CT, saved work all through Caddy)");
const st0 = await tab.ev(`({ user: __lnqa.me.user, canWrite: __lnqa.canWrite, db: __lnqa.cfg.db, cfgUser: __lnqa.cfg.user, dev: getComputedStyle(document.getElementById('dev')).display })`);
check(st0.user === "idris" && st0.cfgUser === "idris" && st0.canWrite && st0.db === "lnq" && st0.dev === "none", "the app knows it is idris, may write, on lnq", JSON.stringify(st0));
/** A real decision: accept the first unset cluster of a model that has one (v2 review). */
const decideOne = async () => {
  await tab.ev(`(() => { const L = __lnqa; const b = [0, 1, 2, 3].find((b) => L.rv.progress(b).unset > 0); L.setTab(b); return b; })()`);
  await sleep(300);
  return await tab.ev(`(() => { const L = __lnqa; const r = L.rows().find((x) => x.status === "unset"); return !!r && L.quickDecide(r.key, "accepted"); })()`);
};
check(await decideOne(), "a cluster is accepted");
const heads = async () => (await couchGet("lnq", `_all_docs?include_docs=true&startkey=${encodeURIComponent('"annotation:lnqweb."')}&endkey=${encodeURIComponent('"annotation:lnqweb.￰"')}`)).rows.map((r: any) => r.doc).filter((d: any) => d.case_id === caseId);
const before = (await heads()).length;
await tab.ev("__lnqa.save(false)");
const after1 = await heads();
const mine = after1.slice(before);
check(after1.length > before && mine.every((d: any) => d.created_by === "idris" && d.dev === false), "save writes Annotations created_by idris in lnq", `${after1.length - before} new`);
const blobId = mine[0]?.seg_ref?.blob_id;
const blob = blobId ? await couchGet("lnq", encodeURIComponent(blobId)) : null;
check(!!blob && blob.created_by === "idris" && Object.keys(blob._attachments ?? {}).length === 1, "its segmentation Blob is idris's, attachment included (one write)", blobId ?? "");

// 3. the session expires; she keeps working; the save prompts a sign-in and then completes
await tab.send("Network.deleteCookies", COOKIE);
// a real edit while signed out: one more decision
await decideOne();
const segSum = () => tab.ev(`(() => { let h = 0; const s = __lnqa.st.seg; for (let i = 0; i < s.length; i += 7) h = (h * 31 + s[i]) >>> 0; return h; })()`);
const sumBefore = await segSum();
const reauths0 = await tab.ev("__lnqa.authStats.reauths");
await tab.ev("globalThis.__saveDone = false; __lnqa.save(false).then(() => { globalThis.__saveDone = true; }); 0");
check(await until(async () => (await tab.ev("!!document.getElementById('reauth')")) === true, 20000), "the expired session shows 'Your sign-in has expired' instead of failing the save");
check((await tab.ev("__saveDone")) === false && (await tab.ev("__lnqa.unsaved()")) === true, "the save is waiting, the work is still unsaved in the tab");
await tab.ev("document.getElementById('reauth-go').click()", true);
let popup: Tab | null = null;
await until(async () => {
  const list = await (await fetch(`${CDP}/json/list`)).json();
  const p = list.find((t: any) => t.type === "page" && t.url.includes("/auth/login?popup=1"));
  if (p) popup = await attach(p.webSocketDebuggerUrl);
  return !!p;
});
check(!!popup, "'Sign in again' opens the sign-in page in a popup");
if (popup) await pwSignIn(popup, "idris", password);
check(await until(async () => (await tab.ev("__saveDone")) === true, 60000), "after signing in, the SAME save completes by itself");
const ss = await tab.ev(`({ modal: !!document.getElementById('reauth'), state: document.getElementById('save-state').textContent, unsaved: __lnqa.unsaved(), reauths: __lnqa.authStats.reauths })`);
check(!ss.modal && ss.state.startsWith("saved") && !ss.unsaved && ss.reauths === reauths0 + 1, "the prompt is gone and the case shows saved", JSON.stringify(ss));
check((await segSum()) === sumBefore, "no edit was lost across the expiry");
const after2 = await heads();
check(after2.length > after1.length && after2.slice(after1.length).every((d: any) => d.created_by === "idris"), "the post-expiry save is in lnq as idris", `${after2.length - after1.length} new`);
const versions = after2.map((d: any) => d._id).filter((x: string) => x.includes(".v")).length;
check(new Set(after2.map((d: any) => d._id)).size === versions, "no anatomy was written twice by the retried save");

// 4. a viewer, signing in with the (optional) Google button: view only
await tab.send("Network.deleteCookies", COOKIE);
await tab.send("Page.navigate", { url: `${base}/annotate/lnq-annotate.html?case=${caseId}` });
await until(onLoginPage);
await tab.ev("globalThis.__lnqa = undefined").catch(() => {});
await tab.ev(`[...document.querySelectorAll('a.btn')].find(a => a.textContent.includes('Google')).click()`, true);
await until(async () => String(await href()).includes("/authorize"));
await choose(tab, 1);
await until(async () => (await tab.ev("globalThis.__lnqa?.ready === true")) === true, 200000);
const v = await tab.ev(`({ user: __lnqa.me.user, canWrite: __lnqa.canWrite, save: document.getElementById('save').disabled, who: document.getElementById('who').textContent, state: document.getElementById('save-state').textContent })`);
check(v.user === "pieper" && !v.canWrite && v.save && v.who.includes("view only"), "the viewer gets a view-only app (Save disabled, says so)", JSON.stringify(v));
const n0 = (await heads()).length;
await tab.ev("__lnqa.st.dirty.add(1); __lnqa.save(false)");
check((await heads()).length === n0, "…and a save attempt writes nothing");
check(await openCase("annotate-dev"), "the practice app opens for the same account");
const d = await tab.ev(`({ db: __lnqa.cfg.db, canWrite: __lnqa.canWrite, dev: document.getElementById('dev').textContent })`);
check(d.db === "lnq-dev" && d.canWrite && d.dev.includes("lnq-dev"), "…on lnq-dev, writable, with the DEV banner", JSON.stringify(d));

// 5. sign out
await tab.ev(`[...document.querySelectorAll('#who a')].find(a => a.textContent === 'sign out').click()`, true);
await until(async () => String(await href()).includes("/auth/"));
await tab.send("Page.navigate", { url: `${base}/annotate/lnq-annotate-worklist.html` });
check(await until(onLoginPage), "after sign out the app asks to sign in again");

tab.close();
await fetch(`${CDP}/json/close/${target.id}`).catch(() => {});
console.log(fails ? `${fails} FAILED` : "all passed");
Deno.exit(fails ? 1 : 0);
