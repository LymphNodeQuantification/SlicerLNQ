/**
 * Regenerate the user-guide screenshots (help/shots/*.webp) and where each control is in them
 * (help/shots/targets.json), by driving LNQ Annotate in a real browser. The guide and cheat sheet
 * draw their arrows and callouts from targets.json, so after a UI change re-run this and the
 * arrows follow.
 *
 * Runs against the LOCAL production-shaped stack only (SlicerLNQ-Chronicler/ops/lnq-auth/e2e/
 * local_stack.py: lnq-auth + Caddy + a throwaway CouchDB), in a Chrome started with
 * --remote-debugging-port=9333. Nothing is saved: the one save it starts (to show the "sign-in
 * expired" prompt) never gets past the prompt. HARNESS_CDP_PORT picks another port (default 9333).
 *
 *   deno run -A web/help/capture-shots.ts http://localhost:8443 \
 *       [--password 'local stack test password'] [--auth-conf <stack>/lnq-auth.json] [--only name,name]
 *
 * --auth-conf lets it make an invite link (for the "set your password" screenshot) with the local
 * lnq-auth's command line. Images: IDC ct_lymph_nodes (TCIA CT Lymph Nodes), CC BY 3.0.
 */
const base = (Deno.args[0] ?? "http://localhost:8443").replace(/\/$/, "");
const arg = (k: string, d?: string) => (Deno.args.includes(k) ? Deno.args[Deno.args.indexOf(k) + 1] : d);
if (!/^http:\/\/(localhost|127\.0\.0\.1):/.test(base)) { console.error("refusing: only the local stack"); Deno.exit(2); }
const password = arg("--password", "local stack test password")!;
const authConf = arg("--auth-conf");
const only = arg("--only")?.split(",");
const CASE = "MED_LYMPH_061";
const OUT = new URL("./shots/", import.meta.url).pathname;
await Deno.mkdir(OUT, { recursive: true });
const CDP = `http://127.0.0.1:${Deno.env.get("HARNESS_CDP_PORT") ?? "9333"}`;

// ── CDP ──────────────────────────────────────────────────────────────────────────
const target = await (await fetch(`${CDP}/json/new?about:blank`, { method: "PUT" })).json();
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.onopen = r);
let seq = 0;
const pending = new Map<number, (v: any) => void>();
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  // confirm() / beforeunload: accept (e.g. "mark complete anyway?", leaving with unsaved changes)
  if (m.method === "Page.javascriptDialogOpening") ws.send(JSON.stringify({ id: 900000 + ++seq, method: "Page.handleJavaScriptDialog", params: { accept: true } }));
  if (m.id && pending.has(m.id)) { pending.get(m.id)!(m.result ?? m); pending.delete(m.id); }
};
const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => {
  const k = ++seq; ws.send(JSON.stringify({ id: k, method, params })); return new Promise((r) => pending.set(k, r));
};
const ev = async (expr: string): Promise<any> => {
  const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true, userGesture: true });
  if (r.exceptionDetails) throw new Error(`${expr.slice(0, 80)}: ${r.exceptionDetails.exception?.description ?? JSON.stringify(r.exceptionDetails)}`);
  return r.result?.value;
};
await send("Page.enable"); await send("Runtime.enable"); await send("Network.enable");
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const until = async (expr: string, ms = 120000) => {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) { if (await ev(expr).catch(() => false)) return true; await sleep(250); }
  throw new Error(`timed out waiting for ${expr}`);
};
let DPR = 2;
const size = async (w: number, h: number) => {
  await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: DPR, mobile: false });
  await sleep(300);
};
const nav = async (path: string) => { await send("Page.navigate", { url: base + path }); await sleep(800); };
const key = async (k: string, mods = 0) => {
  const code = k.length === 1 ? (/[a-z]/i.test(k) ? `Key${k.toUpperCase()}` : /\d/.test(k) ? `Digit${k}` : k === " " ? "Space" : "") : k;
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, modifiers: mods, text: k.length === 1 ? k : undefined });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, modifiers: mods });
  await sleep(250);
};
/** shift+digit: the confidence keys (US layout: shift+2 is "@"). */
const shiftDigit = async (d: number) => {
  const ch = "!@#$%"[d - 1];
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: ch, code: `Digit${d}`, windowsVirtualKeyCode: 48 + d, modifiers: 8, text: ch });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: ch, code: `Digit${d}`, windowsVirtualKeyCode: 48 + d, modifiers: 8 });
  await sleep(250);
};
const mouse = (type: string, x: number, y: number, extra: Record<string, unknown> = {}) =>
  send("Input.dispatchMouseEvent", { type, x, y, ...extra });
const openCase = async (c = CASE) => {
  await nav(`/annotate/lnq-annotate.html?case=${c}`);
  await until("globalThis.__lnqa?.ready === true", 240000);
  await sleep(1200);
};

// ── targets: element rects / points, in CSS px of the captured area ──────────────
type Rect = { x: number; y: number; w: number; h: number };
type Pt = { x: number; y: number };
const shots: Record<string, { file: string; w: number; h: number; dpr: number; t: Record<string, Rect | Pt> }> = {};
try { Object.assign(shots, JSON.parse(await Deno.readTextFile(`${OUT}targets.json`)).shots); } catch { /* first run */ }

/** Each target is a JS expression giving an Element (-> its rect) or [x, y] page coordinates (-> a point). */
async function measure(targets: Record<string, string>, clip: Rect) {
  const out: Record<string, Rect | Pt> = {};
  for (const [name, expr] of Object.entries(targets)) {
    const v = await ev(`(() => { const v = (${expr}); if (!v) return null;
      if (Array.isArray(v)) return { x: v[0], y: v[1] };
      const r = v.getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height }; })()`);
    if (!v) { console.warn(`  (${name}: not found)`); continue; }
    const p = { ...v, x: +(v.x - clip.x).toFixed(1), y: +(v.y - clip.y).toFixed(1) };
    if ("w" in p) { p.w = +p.w.toFixed(1); p.h = +p.h.toFixed(1); }
    out[name] = p;
  }
  return out;
}
async function shot(name: string, targets: Record<string, string>, clip?: Rect) {
  const vp = await ev("[innerWidth, innerHeight]");
  const c = clip ?? { x: 0, y: 0, w: vp[0], h: vp[1] };
  const t = await measure(targets, c);
  const r = await send("Page.captureScreenshot", { format: "webp", quality: 86, captureBeyondViewport: false,
    clip: { x: c.x, y: c.y, width: c.w, height: c.h, scale: 1 } });
  await Deno.writeFile(`${OUT}${name}.webp`, Uint8Array.from(atob(r.data), (ch) => ch.charCodeAt(0)));
  shots[name] = { file: `${name}.webp`, w: Math.round(c.w), h: Math.round(c.h), dpr: DPR, t };
  console.log(`${name}: ${Math.round(c.w)}×${Math.round(c.h)} · ${Object.keys(t).length} targets · ${Math.round(r.data.length * 0.75 / 1024)} KB`);
}
const want = (n: string) => !only || only.includes(n);
const sec = (id: string) => `document.getElementById('${id}').closest('section')`;
const at = (o: string, ijk: number[]) => `__lnqa.screenOf('${o}', ${JSON.stringify(ijk)})`;
const pt = async (o: string, ijk: number[]) => await ev(at(o, ijk)) as [number, number];

// ── sign in (as idris, with the local stack's test password) ─────────────────────
await size(1440, 900);
await nav("/auth/login?next=/annotate/");
await ev(`(() => { const f = document.querySelector('form'); f.user.value = 'idris'; f.password.value = ${JSON.stringify(password)}; f.requestSubmit(); })()`);
await until("location.pathname.endsWith('lnq-annotate-worklist.html')");
await ev("localStorage.removeItem('lnqa.sphere'); localStorage.removeItem('lnqa.outline')");   // the defaults

// ── sign-in page (the production one has no Google button) ───────────────────────
if (want("signin")) {
  await size(720, 540);
  await nav("/auth/login?next=%2Fannotate%2F");
  await ev(`document.querySelector("a[href^='/auth/login/google']")?.closest('p')?.remove(), 1`);
  await shot("signin", {
    user: "document.querySelector('input[name=user]')", password: "document.querySelector('input[name=password]')",
    button: "document.querySelector('button[type=submit]')", forgot: "[...document.querySelectorAll('p.muted')].pop()",
  }, { x: 60, y: 40, w: 600, h: 420 });
}

// ── set-your-password page, from an invite link ──────────────────────────────────
if (want("invite") && authConf) {
  const r = await new Deno.Command("python3", { args: ["-I", new URL("../../../SlicerLNQ-Chronicler/ops/lnq-auth/lnq_auth.py", import.meta.url).pathname, "invite", "idris"],
    env: { LNQ_AUTH_CONF: authConf }, stdout: "piped", stderr: "null" }).output();
  const link = new TextDecoder().decode(r.stdout).split(/\s+/).find((w) => w.includes("/auth/invite?t="));
  if (link) {
    await size(720, 600);
    await send("Page.navigate", { url: link }); await sleep(900);
    await shot("invite", {
      username: "document.querySelector('p.muted b')", password: "document.querySelector('input[name=password]')",
      again: "document.querySelector('input[name=password2]')", button: "document.querySelector('button[type=submit]')",
    }, { x: 60, y: 40, w: 600, h: 420 });
  } else console.warn("invite: no link (is --auth-conf the local stack's lnq-auth.json?)");
}

// ── worklist ─────────────────────────────────────────────────────────────────────
if (want("worklist")) {
  await size(1440, 900);
  await nav("/annotate/lnq-annotate-worklist.html");
  await until("document.querySelectorAll('#rows tr.case').length > 0");
  await sleep(500);
  const progRow = "[...document.querySelectorAll('#rows tr.case')].find(r => r.querySelector('.pill.in_progress'))";
  await shot("worklist", {
    row: "document.querySelector('#rows tr.case:nth-child(3)')",
    pills: "document.querySelector('#rows tr.case:nth-child(3) td:nth-child(4)')",
    progress: `${progRow}?.querySelector('.pill.in_progress')`,
    decided: `${progRow}?.querySelector('td:nth-child(5)')`,
    ml: "document.querySelector('#rows tr.case:nth-child(3) td:nth-child(3)')",
    nodes: "document.querySelector('#rows tr.case:nth-child(3) td:nth-child(5)')",
    guide: "document.getElementById('to-guide')", cheat: "document.getElementById('to-cheat')",
    who: "document.getElementById('who')", status: "document.getElementById('status')",
    lead: "document.querySelector('p.lead')",
  }, { x: 0, y: 0, w: 1440, h: 560 });
}

// ── practice app: the DEV banner ─────────────────────────────────────────────────
if (want("dev")) {
  await size(1440, 900);
  await nav("/annotate-dev/lnq-annotate-worklist.html");
  await until("document.querySelectorAll('#rows tr.case').length > 0");
  await shot("dev", { dev: "document.getElementById('dev')" }, { x: 0, y: 0, w: 1100, h: 120 });
}

// ── the case screen: the CT tab ──────────────────────────────────────────────────
const AB = 2, ING = 3;                              // abdominopelvic (23 clusters at p 0.5 in MED_LYMPH_061), inguinal
const NODE = [349, 234, 108];                        // inside an 11.8 mL abdominopelvic cluster
const ING_NODE = [375, 220, 78];                     // the biggest inguinal cluster
/** The row key of the cluster containing voxel ijk in the current tab. */
const keyAt = (ijk: number[]) => ev(`(() => { const L = __lnqa, i = L.st.index(...${JSON.stringify(ijk)}); const c = L.rv.clusterAt(i, L.st.slotOf(L.tab())); return c ? c.key : null; })()`);
if (want("case")) {
  await size(1440, 900);
  await openCase();
  const [hx, hy] = await pt("axial", NODE);
  await mouse("mouseMoved", hx, hy); await sleep(400);
  await shot("case", {
    title: "document.querySelector('header h1')", caseid: "document.getElementById('case-label')",
    progress: "document.getElementById('progress')", worklist: "document.getElementById('to-worklist')",
    guide: "document.getElementById('to-guide')", cheat: "document.getElementById('to-cheat')",
    who: "document.getElementById('who')", status: "document.getElementById('status')",
    axial: "document.getElementById('cell-axial')", coronal: "document.getElementById('cell-coronal')",
    sagittal: "document.getElementById('cell-sagittal')", view3d: "document.getElementById('cell-3d')",
    slicelabel: "document.getElementById('l-axial')", probe: "document.getElementById('p-axial')",
    tabs: "document.getElementById('tabs')", cttab: "document.querySelector('#tabs button.cur')",
    pane: "document.getElementById('pane-ct')", start: "document.getElementById('b-next')",
    footer: "document.querySelector('footer')",
  });
}

// ── a model tab: threshold, the cluster list, outlines, 3D ───────────────────────
if (want("tab")) {
  await size(1440, 900);
  await openCase();
  await ev(`__lnqa.setTab(${AB}), 1`); await sleep(600);
  await ev(`__lnqa.sliceTo(${JSON.stringify(NODE)}), 1`); await sleep(500);
  await mouse("mouseMoved", 1300, 880); await sleep(300);
  const [nx, ny] = await pt("axial", NODE);
  await shot("tab", {
    tab: "document.querySelector('#tabs button.cur')", thr: "document.getElementById('thr')", thrv: "document.getElementById('thr-v')",
    thrn: "document.getElementById('thr-n')", floor: "document.getElementById('floor')", sort: "document.getElementById('sort')",
    list: "document.getElementById('clist')", row: "document.querySelector('#c-body tr')",
    chip: "document.querySelector('#c-body tr td:nth-child(2)')", big: "document.querySelector('#c-body tr td.flag')",
    acc: "document.querySelector('#c-body tr button[data-acc]')", rej: "document.querySelector('#c-body tr button[data-rej]')",
    rest: "document.getElementById('b-accept-rest')", complete: "document.getElementById('b-complete')", next: "document.getElementById('b-next')",
    outline: `[${nx}, ${ny}]`, view3d: "document.getElementById('cell-3d')", title: "document.getElementById('m-title')",
  });
}

// ── an open cluster: its extent (ants), the decision buttons ─────────────────────
if (want("open")) {
  await size(1440, 900);
  await openCase();
  await ev(`__lnqa.setTab(${AB}), 1`); await sleep(500);
  await ev(`__lnqa.openKey(${JSON.stringify(await keyAt(NODE))}), 1`); await sleep(600);
  await key("z"); await sleep(900);
  await mouse("mouseMoved", 1300, 880); await sleep(300);
  await shot("open", {
    banner: "document.getElementById('mode-banner')", title: "document.getElementById('e-title')",
    extent: "document.getElementById('extent')", extv: "document.getElementById('ext-v')", extsize: "document.getElementById('ext-size')",
    note: "document.getElementById('e-note')", paint: "document.getElementById('b-paint')", erase: "document.getElementById('b-erase')",
    shape: "document.getElementById('b-sphere')", brush: "document.getElementById('brush')",
    accept: "document.getElementById('b-accept')", reject: "document.getElementById('b-reject')",
    classes: "document.getElementById('e-class')", back: "document.getElementById('b-back')", conf: "document.getElementById('e-conf')",
    row: "document.querySelector('#c-body tr.cur')", nodeax: at("axial", NODE), nodecor: at("coronal", NODE), nodesag: at("sagittal", NODE),
    view3d: "document.getElementById('cell-3d')", zoom: "document.getElementById('zoom-toggle')",
  });
}

// ── the list after a few decisions (panel close-up) ──────────────────────────────
if (want("decided")) {
  await size(1440, 900);
  await openCase();
  await ev(`__lnqa.setTab(${AB}), 1`); await sleep(500);
  // accept the biggest, reject the next, move the third to inguinal, accept one more by its row button
  await key("n"); await sleep(400); await key("Enter"); await sleep(500);
  await key("r"); await sleep(500);
  await key("4"); await sleep(500);
  await key("Escape"); await sleep(300);
  await ev(`(() => { const r = __lnqa.rows().find((x) => x.status === "unset"); return __lnqa.quickDecide(r.key, "accepted"); })()`); await sleep(500);
  await ev("document.getElementById('clist').scrollTop = 0, 1");
  const a = await ev("(() => { const t = document.getElementById('tabs').getBoundingClientRect(), l = document.getElementById('b-next').getBoundingClientRect(); return [t.left, t.top, t.width, l.bottom - t.top]; })()");
  await shot("decided", {
    tabs: "document.getElementById('tabs')", tabcount: "document.querySelector('#tabs button.cur .tc')",
    acc: "[...document.querySelectorAll('#c-body tr')].find((r) => r.querySelector('.st-acc'))",
    rej: "[...document.querySelectorAll('#c-body tr')].find((r) => r.querySelector('.st-rej'))",
    to: "[...document.querySelectorAll('#c-body tr')].find((r) => r.querySelector('.st-to'))",
    unset: "[...document.querySelectorAll('#c-body tr')].find((r) => r.querySelector('.st-unset'))",
    num: "document.querySelector('#c-body tr td:first-child')", thrn: "document.getElementById('thr-n')",
    rest: "document.getElementById('b-accept-rest')", complete: "document.getElementById('b-complete')",
  }, { x: a[0] - 6, y: a[1] - 6, w: a[2] + 12, h: a[3] + 14 });
}

// ── the Decisions tab: four decisions (three with a confidence), one reopened ─────
if (want("decisions")) {
  await size(1440, 900);
  await openCase();
  await ev(`__lnqa.setTab(${AB}), 1`); await sleep(500);
  await key("n"); await sleep(500); await shiftDigit(4); await key("Enter"); await sleep(600);
  await shiftDigit(2); await key("r"); await sleep(600);
  await key("Enter"); await sleep(600);
  await shiftDigit(3); await key("4"); await sleep(600);
  await key("Escape"); await sleep(300);
  await ev(`__lnqa.setTab("decisions"), 1`); await sleep(500);
  await ev(`__lnqa.openDecision(__lnqa.dRows()[1].key), 1`); await sleep(700);
  await mouse("mouseMoved", 1300, 880); await sleep(300);
  const a = await ev("(() => { const t = document.getElementById('tabs').getBoundingClientRect(), l = document.getElementById('dlist').getBoundingClientRect(); return [t.left, t.top, t.width, l.bottom - t.top]; })()");
  await shot("decisions", {
    dtab: "[...document.querySelectorAll('#tabs button')].find((b) => b.textContent.startsWith('Decisions'))",
    cut: "document.getElementById('d-cut')", unrated: "document.getElementById('d-unrated').closest('label')",
    sum: "document.getElementById('d-sum')", title: "document.getElementById('e-title')", who: "document.getElementById('e-who')",
    conf: "document.getElementById('e-conf')", accept: "document.getElementById('b-accept')",
    hd: "document.querySelector('#d-body tr.hd')", cur: "document.querySelector('#d-body tr.cur')",
    confcell: "document.querySelector('#d-body td.conf.c1, #d-body td.conf.c2')", time: "document.querySelector('#d-body tr:not(.hd) td:nth-child(6)')",
    by: "document.querySelector('#d-body tr:not(.hd) td:nth-child(7)')",
  }, { x: a[0] - 6, y: a[1] - 6, w: a[2] + 12, h: a[3] + 14 });
}

// ── rulers: measure a cluster, name it, the list ─────────────────────────────────
if (want("ruler")) {
  await size(1440, 900);
  await openCase();
  await ev(`__lnqa.setTab(${AB}), 1`); await sleep(500);
  await ev(`__lnqa.openKey(${JSON.stringify(await keyAt(NODE))}), 1`); await sleep(500);
  await key("z"); await sleep(900);
  await key("Escape"); await sleep(400);                            // the zoom stays
  // across the cluster on the slice shown, through its middle, edge to edge
  const r = await ev(`(() => { const L = __lnqa, st = L.st, k = L.sliceIndex(), [x0, y0, k0] = ${JSON.stringify(NODE)};
    const c = L.rv.clusterAt(st.index(x0, y0, k0), st.slotOf(L.tab()));
    let n = 0, sy = 0; for (const i of c.voxels) { const p = st.ijkOf(i); if (p[2] === k) { n++; sy += p[1]; } }
    const y = Math.round(sy / n); let lo = 1e9, hi = -1;
    for (let x = 0; x < st.dims[0]; x++) if (st.seg[st.index(x, y, k)] & 0x80) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
    return { y, k, lo, hi }; })()`) as { y: number; k: number; lo: number; hi: number };
  const [ax, ay] = await pt("axial", [r.lo - 0.5, r.y, r.k]);
  const [bx, by] = await pt("axial", [r.hi + 0.5, r.y, r.k]);
  await key("c"); await sleep(300);
  await mouse("mouseMoved", ax, ay); await mouse("mousePressed", ax, ay, { button: "left", buttons: 1, clickCount: 1 });
  for (let i = 1; i <= 10; i++) await mouse("mouseMoved", ax + (bx - ax) * i / 10, ay + (by - ay) * i / 10, { button: "left", buttons: 1 });
  await mouse("mouseReleased", bx, by, { button: "left", clickCount: 1 }); await sleep(300);
  await key("c"); await sleep(300);
  await ev("document.getElementById('sec-rulers').open = true, 1"); await sleep(200);   // folded by default
  await ev("document.querySelector('#ruler-body button[data-ren]').click(), 1"); await sleep(200);
  await send("Input.insertText", { text: "short axis" });
  await key("Enter"); await sleep(300);
  await ev("document.getElementById('sec-rulers').scrollIntoView({ block: 'center' }), 1"); await sleep(300);
  await mouse("mouseMoved", bx, by); await sleep(400);              // hover its end: the grab handle
  await shot("ruler", {
    line: `[${(ax + bx) / 2}, ${(ay + by) / 2}]`, end2: `[${bx}, ${by}]`, label: `[${bx + 60}, ${by - 16}]`,
    row: "document.querySelector('#ruler-body tr')", rename: "document.querySelector('#ruler-body button[data-ren]')",
    del: "document.querySelector('#ruler-body button[data-del]')", btn: "document.getElementById('b-ruler')",
    list: "document.getElementById('rulers')", count: "document.getElementById('ruler-count')",
  });
}

// ── a cluster added from a click on probability below the threshold ──────────────
if (want("added")) {
  await size(1440, 900);
  await openCase();
  await ev(`__lnqa.setTab(${AB}), 1`); await sleep(500);
  // a spot below the threshold, outside every cluster, whose added cluster is node-sized
  const spot = await ev(`(() => { const L = __lnqa, st = L.st, m = st.slotOf(L.tab()), sp = st.sparse[m], thr = L.rv.thr[m];
    let tries = 0;
    for (let k = 0; k < sp.n && tries < 300; k += 13) {
      const i = sp.idx[k], q = sp.code[k];
      if (q >= thr - 2000 || q < thr - 8000 || (st.seg[i] & 0xdf)) continue;
      tries++;
      const s = st.snapIn(m, st.ijkOf(i), 3); if (!s) continue;
      const g = st.growUnbounded(m, s.seed, Math.max(1, s.code - 4096)), ml = g.count * st.voxelMl;
      if (ml > 0.3 && ml < 6) return s.seed;
    }
    return null; })()`);
  if (spot) {
    await ev(`__lnqa.sliceTo(${JSON.stringify(spot)}), 1`); await sleep(300);
    const [sx, sy] = await pt("axial", spot);
    await mouse("mouseMoved", sx, sy); await mouse("mousePressed", sx, sy, { button: "left", buttons: 1, clickCount: 1 });
    await mouse("mouseReleased", sx, sy, { button: "left", clickCount: 1 }); await sleep(900);
    await key("z"); await sleep(900);
    await mouse("mouseMoved", 1300, 880); await sleep(300);
    await shot("added", {
      banner: "document.getElementById('mode-banner')", title: "document.getElementById('e-title')",
      extent: "document.getElementById('extent')", extv: "document.getElementById('ext-v')", extsize: "document.getElementById('ext-size')",
      accept: "document.getElementById('b-accept')", back: "document.getElementById('b-back')",
      nodeax: at("axial", spot), nodecor: at("coronal", spot),
    });
  } else console.warn("added: no probability below the threshold found");
}

// ── paint / erase, with the sphere brush ─────────────────────────────────────────
if (want("paint")) {
  await size(1440, 900);
  await openCase();
  await ev(`__lnqa.setTab(${ING}), 1`); await sleep(500);
  await ev(`__lnqa.openKey(${JSON.stringify(await keyAt(ING_NODE))}), 1`); await sleep(600);
  await key("z"); await sleep(900);
  await ev("__lnqa.setSphere(true), 1");
  await key("b"); await sleep(300);
  const [x, y] = await pt("axial", ING_NODE);
  // one short stroke beside the node, then hover so the brush footprint shows
  await mouse("mouseMoved", x + 22, y - 4);
  await mouse("mousePressed", x + 22, y - 4, { button: "left", buttons: 1, clickCount: 1 });
  for (let i = 1; i <= 8; i++) await mouse("mouseMoved", x + 22 + i * 3, y - 4 + i, { button: "left", buttons: 1 });
  await mouse("mouseReleased", x + 46, y + 4, { button: "left", clickCount: 1 }); await sleep(400);
  await mouse("mouseMoved", x + 70, y + 26); await sleep(400);
  await shot("paint", {
    banner: "document.getElementById('mode-banner')", paint: "document.getElementById('b-paint')",
    erase: "document.getElementById('b-erase')", shape: "document.getElementById('b-sphere')", brush: "document.getElementById('brush')",
    brushv: "document.getElementById('brush-v')", note: "document.getElementById('e-note')",
    cursor: `[${x + 70}, ${y + 26}]`, stroke: `[${x + 34}, ${y}]`, accept: "document.getElementById('b-accept')",
  });
  await ev("__lnqa.setSphere(false), 1");
  await key("Escape"); await key("Escape");
}

// ── finishing a case: the Finish tab, display options, save (side-panel close-up) ──
if (want("finish")) {
  await size(1440, 1500);                                           // the whole panel on screen, the Case section included
  await openCase();
  for (const b of [0, 1, 2, 3]) { await ev(`__lnqa.setTab(${b}), 1`); await sleep(300); if (b !== AB) { await ev("document.getElementById('b-accept-rest').click(), 1"); await sleep(400); } }
  await ev(`__lnqa.setTab(${ING}), 1`); await sleep(300);
  await ev("document.getElementById('b-complete').click(), 1"); await sleep(300);
  await ev(`__lnqa.setTab("finish"), 1`); await sleep(500);
  await ev("document.getElementById('sec-display').open = true, 1");          // folded by default
  await ev(`document.getElementById('notes').value = 'L inguinal node: soft-tissue window helps', 1`);
  await sleep(400);
  const a = await ev(`(() => { const s = document.getElementById('tabs').getBoundingClientRect(), e = ${sec("save")}.getBoundingClientRect(); return [s.left, s.top, s.width, e.bottom - s.top]; })()`);
  await shot("finish", {
    tabs: "document.getElementById('tabs')", finishtab: "document.querySelector('#tabs button.cur')",
    summary: "document.getElementById('summary')", unset: "document.querySelector('#sum-body .warn')",
    mark: "document.querySelector('#sum-body button[data-c]')", done: "document.querySelector('#sum-body .st-acc')",
    all: "document.getElementById('b-all-complete')",
    style: "document.getElementById('st-outline').parentElement", fill: "document.getElementById('fill')",
    rej: "document.getElementById('show-rej').parentElement", others: "document.getElementById('show-others').parentElement",
    bone: "document.getElementById('bone').parentElement",
    zoom: "document.getElementById('zoom-toggle')", wl: "document.getElementById('wl-preset')", link: "document.getElementById('link-zoom').parentElement",
    rulers: sec("ruler-body"),
    notes: "document.getElementById('notes')", state: "document.getElementById('save-state')",
    save: "document.getElementById('save')", next: "document.getElementById('save-next')", undo: "document.getElementById('undo')",
  }, { x: a[0] - 4, y: a[1] - 6, w: a[2] + 8, h: a[3] + 14 });
}

// ── the session expired mid-save ─────────────────────────────────────────────────
if (want("expired")) {
  await size(1440, 900);
  await openCase();
  const cookies = (await send("Network.getCookies", { urls: [base + "/"] })).cookies;
  await send("Network.deleteCookies", { name: "__Host-lnq_session", url: base + "/" });
  await ev("__lnqa.st.dirty.add(1); __lnqa.save(false); 1");
  await until("!!document.getElementById('reauth')", 20000); await sleep(400);
  await shot("expired", { dialog: "document.querySelector('#reauth > div')", go: "document.getElementById('reauth-go')" });
  for (const c of cookies) await send("Network.setCookie", { name: c.name, value: c.value, url: base + "/", secure: c.secure, httpOnly: c.httpOnly, sameSite: c.sameSite });
  await nav("/annotate/lnq-annotate-worklist.html");
}

await Deno.writeTextFile(`${OUT}targets.json`, JSON.stringify({
  generated_at: new Date().toISOString(), case: CASE, note: "CSS px of each captured area; written by help/capture-shots.ts",
  shots,
}, null, 1) + "\n");
console.log(`wrote ${OUT}targets.json`);
ws.close();
await fetch(`${CDP}/json/close/${target.id}`).catch(() => {});
Deno.exit(0);
