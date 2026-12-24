/**
 * Regenerate the user-guide screenshots (help/shots/*.webp) and where each control is in them
 * (help/shots/targets.json), by driving LNQ Annotate in a real browser. The guide and cheat sheet
 * draw their arrows and callouts from targets.json, so after a UI change re-run this and the
 * arrows follow.
 *
 * Runs against the LOCAL production-shaped stack only (SlicerLNQ-Chronicler/ops/lnq-auth/e2e/
 * local_stack.py: lnq-auth + Caddy + a throwaway CouchDB), in a Chrome started with
 * --remote-debugging-port=9333. Nothing is saved: the one save it starts (to show the "sign-in
 * expired" prompt) never gets past the prompt.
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
const CDP = "http://127.0.0.1:9333";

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
await ev("localStorage.removeItem('lnqa.fpMl')");                // the default flag size (50 mL)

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
  const flagRow = "[...document.querySelectorAll('#rows tr.case')].find(r => r.querySelector('.flag'))";
  const progRow = "[...document.querySelectorAll('#rows tr.case')].find(r => r.querySelector('.pill.in_progress'))";
  await shot("worklist", {
    row: "document.querySelector('#rows tr.case:nth-child(3)')",
    pills: "document.querySelector('#rows tr.case:nth-child(3) td:nth-child(4)')",
    progress: `${progRow}?.querySelector('.pill.in_progress')`,
    flag: `${flagRow}?.querySelector('.flag')`,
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

// ── the case screen ──────────────────────────────────────────────────────────────
if (want("case") || want("panel")) {
  await size(1440, 900);
  await openCase();
  // hover a node so the data probe shows what is under the mouse
  const [hx, hy] = await pt("axial", [349, 234, 106]);
  await mouse("mouseMoved", hx, hy); await sleep(400);
  if (want("case")) {
    await shot("case", {
      title: "document.querySelector('header h1')", caseid: "document.getElementById('case-label')",
      flags: "document.getElementById('flags')", worklist: "document.getElementById('to-worklist')",
      guide: "document.getElementById('to-guide')", cheat: "document.getElementById('to-cheat')",
      who: "document.getElementById('who')", status: "document.getElementById('status')",
      axial: "document.getElementById('cell-axial')", coronal: "document.getElementById('cell-coronal')",
      sagittal: "document.getElementById('cell-sagittal')", slicelabel: "document.getElementById('l-axial')",
      probe: "document.getElementById('p-axial')", node: `[${hx}, ${hy}]`,
      panel: "document.querySelector('aside')", nodebox: "document.getElementById('node-box')",
      large: sec("fp-ml"), cands: sec("cand-slider"), footer: "document.querySelector('footer')",
    });
  }
  if (want("panel")) {
    await size(1440, 1760);                                         // tall enough for the whole panel
    await sleep(600);
    const a = await ev("(() => { const r = document.querySelector('aside').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()");
    const caseBottom = await ev(`${sec("save")}.getBoundingClientRect().bottom`);
    await shot("panel", {
      nodebox: "document.getElementById('node-box')", removemode: "document.getElementById('b-remove-mode')",
      large: sec("fp-ml"), fpml: "document.getElementById('fp-ml')", largelist: "document.getElementById('large')",
      cands: sec("cand-slider"), candslider: "document.getElementById('cand-slider')", candlist: "document.getElementById('cands')",
      candsize: "document.getElementById('cand-min').parentElement",
      rulers: sec("ruler-body"), rulerbtn: "document.getElementById('b-ruler2')", rulerbtn1: "document.getElementById('b-ruler')",
      segs: sec("anat-body"), display: sec("ly-model"), style: "document.getElementById('st-outline').parentElement", casebox: sec("save"),
    }, { x: a[0], y: a[1], w: a[2], h: Math.min(a[3], caseBottom - a[1] + 10) });
  }
}

// ── large outputs: keep or remove ────────────────────────────────────────────────
if (want("large")) {
  await size(1440, 900);
  await openCase();
  await ev("__lnqa.gotoLarge(0), 1"); await sleep(1500);
  const rep = await ev("__lnqa.large()[0].rep");
  await shot("large", {
    flags: "document.getElementById('flags')", fpml: "document.getElementById('fp-ml')",
    row: "document.querySelector('#large-body tr')", keep: "document.querySelector('#large-body button[data-keep]')",
    remove: "document.querySelector('#large-body button[data-rm]')",
    note: "document.querySelector('#ext-note .check')", bkeep: "document.getElementById('b-keep')",
    bremove: "document.getElementById('b-remove')", nodeax: at("axial", rep), nodecor: at("coronal", rep),
    banner: "document.getElementById('mode-banner')",
  });
}

// ── adjust an existing node's extent ─────────────────────────────────────────────
if (want("edit")) {
  await size(1440, 900);
  await openCase();
  const ijk = [349, 234, 108];
  await ev(`__lnqa.clickIjk(${JSON.stringify(ijk)}), 1`); await sleep(500);
  await key("z"); await sleep(900);
  await ev("__lnqa.setExtent(0.2), 1"); await sleep(900);
  await shot("edit", {
    banner: "document.getElementById('mode-banner')", title: "document.getElementById('node-title')",
    chips: "document.getElementById('node-anat')", extent: "document.getElementById('extent')",
    extvalue: "document.getElementById('ext-value')", extsize: "document.getElementById('ext-size')",
    note: "document.getElementById('ext-note')", paint: "document.getElementById('b-paint')",
    erase: "document.getElementById('b-erase')", brush: "document.getElementById('brush')",
    done: "document.getElementById('b-done')", cancel: "document.getElementById('b-cancel')",
    keep: "document.getElementById('b-keep')", remove: "document.getElementById('b-remove')",
    view3d: "document.getElementById('c3d')", nodeax: at("axial", ijk), nodecor: at("coronal", ijk),
    nodesag: at("sagittal", ijk), zoom: "document.getElementById('zoom-toggle')",
  });
  await ev("__lnqa.cancel(), 1");
}

// ── rulers: measure a node, name it, the list ────────────────────────────────────
if (want("ruler")) {
  await size(1440, 900);
  await openCase();
  const ijk = [349, 234, 108];
  await ev(`__lnqa.clickIjk(${JSON.stringify(ijk)}), 1`); await sleep(500);
  await key("z"); await sleep(900);
  await key("Escape"); await sleep(400);                            // the zoom stays
  // across the node on the slice shown (z centres the views on the node's box), through its middle, edge to edge
  const r = await ev(`(() => { const st = __lnqa.st, k = __lnqa.sliceIndex(), [x0, y0, k0] = ${JSON.stringify(ijk)};
    const b = st.bitAt(st.index(x0, y0, k0)), comp = st.component(b, st.index(x0, y0, k0)), m = 1 << b;
    let n = 0, sy = 0; for (const i of comp) { const p = st.ijkOf(i); if (p[2] === k) { n++; sy += p[1]; } }
    const y = Math.round(sy / n); let lo = 1e9, hi = -1;
    for (let x = 0; x < st.dims[0]; x++) if (st.seg[st.index(x, y, k)] & m) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
    return { y, k, lo, hi }; })()`) as { y: number; k: number; lo: number; hi: number };
  const [ax, ay] = await pt("axial", [r.lo - 0.5, r.y, r.k]);
  const [bx, by] = await pt("axial", [r.hi + 0.5, r.y, r.k]);
  await key("c"); await sleep(300);
  await mouse("mouseMoved", ax, ay); await mouse("mousePressed", ax, ay, { button: "left", buttons: 1, clickCount: 1 });
  for (let i = 1; i <= 10; i++) await mouse("mouseMoved", ax + (bx - ax) * i / 10, ay + (by - ay) * i / 10, { button: "left", buttons: 1 });
  await mouse("mouseReleased", bx, by, { button: "left", clickCount: 1 }); await sleep(300);
  await key("c"); await sleep(300);
  await ev("document.querySelector('#ruler-body button[data-ren]').click(), 1"); await sleep(200);
  await send("Input.insertText", { text: "short axis" });
  await key("Enter"); await sleep(300);
  await mouse("mouseMoved", bx, by); await sleep(400);              // hover its end: the grab handle
  await shot("ruler", {
    line: `[${(ax + bx) / 2}, ${(ay + by) / 2}]`, end2: `[${bx}, ${by}]`, label: `[${bx + 60}, ${by - 16}]`,
    row: "document.querySelector('#ruler-body tr')", rename: "document.querySelector('#ruler-body button[data-ren]')",
    del: "document.querySelector('#ruler-body button[data-del]')", btn: "document.getElementById('b-ruler2')",
    list: "document.getElementById('rulers')", count: "document.getElementById('ruler-count')",
  });
}

// ── hunting for missed nodes: candidates + residual heat ────────────────────────
if (want("candidates") || want("add")) {
  await size(1440, 900);
  await openCase();
  const k = await ev("__lnqa.candidates().findIndex(c => !c.overlap && c.ml > 1.5)");
  const cd = await ev(`__lnqa.candidates()[${k}]`);
  if (want("candidates")) {
    // visit the candidate and back out (esc): the views stay there, framed on it by z
    await ev(`__lnqa.gotoCandidate(${k}), 1`); await sleep(500);
    await ev("__lnqa.cancel(), 1"); await sleep(200);
    await key("z"); await sleep(700);
    await key("h"); await sleep(800);
    await ev(`(() => { const t = document.getElementById('cands'); const r = document.querySelectorAll('#cand-body tr')[${k}]; t.scrollTop = Math.max(0, r.offsetTop - 60); })()`);
    await sleep(300);
    await shot("candidates", {
      slider: "document.getElementById('cand-slider')", thr: "document.getElementById('cand-thr')",
      count: "document.getElementById('cand-count')", size: "document.getElementById('cand-min').parentElement",
      list: "document.getElementById('cands')", row: `document.querySelectorAll('#cand-body tr')[${k}]`,
      heatbox: "document.getElementById('ly-heat').closest('tr')", heat: at("axial", cd.peakIjk), heatcor: at("coronal", cd.peakIjk),
      nkey: "[...document.querySelectorAll('#cands')].map(c => c.closest('section').querySelector('.readout .muted'))[0]",
    });
    await key("h");
  }
  if (want("add")) {
    await ev(`__lnqa.gotoCandidate(${k}), 1`); await sleep(600);
    await key("z"); await sleep(900);
    await shot("add", {
      banner: "document.getElementById('mode-banner')", title: "document.getElementById('node-title')",
      chips: "document.getElementById('node-anat')", extent: "document.getElementById('extent')",
      extvalue: "document.getElementById('ext-value')", extsize: "document.getElementById('ext-size')",
      note: "document.getElementById('ext-note')", done: "document.getElementById('b-done')",
      cancel: "document.getElementById('b-cancel')", row: "document.querySelector('#cand-body tr.cur')",
      nodeax: at("axial", cd.peakIjk), nodecor: at("coronal", cd.peakIjk), view3d: "document.getElementById('c3d')",
    });
    await ev("__lnqa.cancel(), 1");
  }
}

// ── remove mode ──────────────────────────────────────────────────────────────────
if (want("remove")) {
  await size(1440, 900);
  await openCase();
  const ijk = [349, 234, 108];
  await ev(`__lnqa.sliceTo(${JSON.stringify(ijk)}), 1`); await sleep(300);
  await key("z"); await sleep(700);
  await key("r"); await sleep(400);
  const [x, y] = await pt("axial", ijk);
  await mouse("mouseMoved", x, y); await mouse("mousePressed", x, y, { button: "left", clickCount: 1 });
  await mouse("mouseReleased", x, y, { button: "left", clickCount: 1 }); await sleep(300);
  await mouse("mouseMoved", 1300, 160); await sleep(300);           // off the views: no hover readout
  await shot("remove", {
    banner: "document.getElementById('mode-banner')", removed: at("axial", ijk), removedcor: at("coronal", ijk),
    toast: "document.getElementById('toast')", undo: "document.getElementById('undo')",
    modebtn: "document.getElementById('b-remove-mode')", rejlayer: "document.getElementById('ly-rejected').closest('tr')",
    state: "document.getElementById('save-state')",
  });
  await key("u"); await key("Escape");
}

// ── paint / erase ────────────────────────────────────────────────────────────────
if (want("paint")) {
  await size(1440, 900);
  await openCase();
  const ijk = [375, 220, 78];                       // an inguinal node
  await ev(`__lnqa.clickIjk(${JSON.stringify(ijk)}), 1`); await sleep(500);
  await key("z"); await sleep(900);
  await key("b"); await sleep(300);
  const [x, y] = await pt("axial", ijk);
  // one short stroke beside the node, then hover so the brush footprint shows
  await mouse("mouseMoved", x + 22, y - 4);
  await mouse("mousePressed", x + 22, y - 4, { button: "left", clickCount: 1 });
  for (let i = 1; i <= 8; i++) await mouse("mouseMoved", x + 22 + i * 3, y - 4 + i, { button: "left", buttons: 1 });
  await mouse("mouseReleased", x + 46, y + 4, { button: "left", clickCount: 1 }); await sleep(400);
  await mouse("mouseMoved", x + 70, y + 26); await sleep(400);
  await shot("paint", {
    banner: "document.getElementById('mode-banner')", paint: "document.getElementById('b-paint')",
    erase: "document.getElementById('b-erase')", brush: "document.getElementById('brush')",
    brushv: "document.getElementById('brush-v')", note: "document.getElementById('ext-note')",
    cursor: `[${x + 70}, ${y + 26}]`, stroke: `[${x + 34}, ${y}]`, chips: "document.getElementById('node-anat')",
    cancel: "document.getElementById('b-cancel')",
  });
  await key("Escape");
}

// ── finishing a case: complete + save (side-panel close-up) ─────────────────────
if (want("finish")) {
  await size(1440, 1760);                                           // the whole panel on screen, the Case section included
  await openCase();
  await ev("__lnqa.keepLarge(0), 1"); await sleep(400);
  await ev(`(() => { const c = document.querySelector("#anat-body input[data-complete='3']"); c.click(); return 1; })()`);
  await ev(`document.getElementById('notes').value = 'L inguinal node: soft-tissue window helps', 1`);
  await sleep(400);
  const a = await ev(`(() => { const s = ${sec("anat-body")}.getBoundingClientRect(), e = ${sec("save")}.getBoundingClientRect(); return [s.left, s.top, s.width, e.bottom - s.top]; })()`);
  await shot("finish", {
    show: "document.querySelector('#anat-body input[data-vis]')", ml: "document.querySelector('#anat-body tr td:nth-child(3)')",
    clear: "document.querySelector('#anat-body button[data-clear]')", complete: "document.querySelector(\"#anat-body input[data-complete='3']\")",
    completecol: "document.querySelector('#anat-body tr td:nth-child(5)')", all: "document.getElementById('all-complete').parentElement",
    layers: "document.querySelector('table.layers')", fill: "document.getElementById('fill')",
    zoom: "document.getElementById('zoom-toggle')", wl: "document.getElementById('wl-preset')", link: "document.getElementById('link-zoom').parentElement",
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
