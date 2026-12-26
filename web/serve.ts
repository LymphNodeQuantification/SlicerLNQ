/**
 * Dev server for the LNQ web app: bundles the TS on demand and serves the payload tree.
 *
 * Payloads live outside the repo (they are ~1 GB), so they are mounted at /payloads rather
 * than copied in. Bundling on request keeps the edit-reload loop to a browser refresh.
 *
 *   deno run -A --config web/deno.json web/serve.ts [--port 8788] [--payloads DIR]
 *
 * LNQ Trainer: --trainer DIR mounts replay bundles at /trainer/<name>/ (lnq-trainer.html?replay=).
 *   --trainer-api URL --trainer-token TOKEN   proxies /trainer-api/* to a running trainer server
 *                                             (lnq-trainer.html?server), token kept server-side.
 *
 * LNQ Annotate additions:
 *   --db lnq-dev            the ONE CouchDB database /couch/* is mapped onto (default lnq-dev).
 *                           Production `lnq` is refused unless --allow-production yes.
 *   --chronicle-conf FILE   where the admin credential is read (server-side only; it never
 *                           reaches the browser). Default ../../SlicerLNQ-Chronicler/chronicle.conf
 *   --config FILE           annotate config (project ids per anatomy), served as /config.json
 *   COUCH_URL in the conf   (optional) another CouchDB, e.g. a local throwaway one for save tests:
 *                           then nothing touches lnq-chronicle at all
 *   --range-delay-ms N      (tests) hold each byte-range response N ms, to watch a CT arrive
 *                           slab by slab (web/test/annotate-slabs.ts)
 *   --no-ranges yes         (tests) ignore Range headers, as some proxies do: the app must fall back
 * /auth/me answers for the config's dev user (production: lnq-auth answers it from the
 * signed-in session), so the app's sign-in code path runs unchanged here.
 * /data/ct_lymph_nodes/nrrd/<case>_0000.nrrd serves ONLY the CT; the NIH masks next to it
 * (nrrd/<case>.nrrd) are never served by this route.
 */
const args = new Map<string, string>();
for (let i = 0; i < Deno.args.length; i += 2) args.set(Deno.args[i].replace(/^--/, ""), Deno.args[i + 1]);
const port = Number(args.get("port") ?? 8788);
const rangeDelayMs = Number(args.get("range-delay-ms") ?? 0);
const noRanges = args.get("no-ranges") === "yes";
const payloads = args.get("payloads") ??
  new URL("../../../../lnq-data/web-payloads", import.meta.url).pathname;
// The ORIGINAL full-resolution tree, served as-is. The source NRRDs are already what the
// viewer should show; nothing is cropped or resampled on the way out.
const data = args.get("data") ??
  new URL("../../../../lnq-data/idc/ct_lymph_nodes", import.meta.url).pathname;
// LNQ Trainer replay bundles (lnq_trainer_server export-replay), mounted at /trainer.
const trainer = args.get("trainer") ??
  new URL("../../../../lnq-data/trainer-replays", import.meta.url).pathname;
// A running LNQ Trainer server (usually an ssh tunnel to the GPU host), reached by the page as
// /trainer-api/*. Its bearer token stays here, like the Chronicle credential.
const trainerApi = (args.get("trainer-api") ?? "").replace(/\/$/, "");
const trainerToken = args.get("trainer-token") ?? Deno.env.get("LNQ_TRAINER_TOKEN") ?? "";
const here = new URL(".", import.meta.url).pathname;

// ── LNQ Annotate: dev database proxy ────────────────────────────────────────────
const db = args.get("db") ?? "lnq-dev";
if (db === "lnq" && args.get("allow-production") !== "yes") {
  console.error("refusing to proxy the production database `lnq` (pass --allow-production yes)");
  Deno.exit(2);
}
const confPath = args.get("chronicle-conf") ??
  new URL("../../SlicerLNQ-Chronicler/chronicle.conf", import.meta.url).pathname;
const annotateConfigPath = args.get("config") ?? `${here}annotate-config.dev.json`;
const devSaves = args.get("dev-saves") ?? new URL("../../../../lnq-data/dev-saves", import.meta.url).pathname;
let couchBase = "", couchAuth = "";
try {
  const conf = Object.fromEntries((await Deno.readTextFile(confPath)).split("\n")
    .map((l) => l.trim()).filter((l) => l && !l.startsWith("#") && l.includes("="))
    .map((l) => [l.slice(0, l.indexOf("=")).trim(), l.slice(l.indexOf("=") + 1).trim().replace(/^["']|["']$/g, "")]));
  couchBase = conf.COUCH_URL ? conf.COUCH_URL.replace(/\/$/, "") : `https://${conf.DOMAIN_NAME}`;
  couchAuth = "Basic " + btoa(`admin:${conf.COUCHDB_ADMIN_PASSWORD}`);
} catch (e) {
  console.warn(`no chronicle.conf (${(e as Error).message}); /couch saves go to ${devSaves} only`);
}

/** Proxy /couch/<rest> -> <couchBase>/<db>/<rest>. If Chronicle is unreachable, writes are kept
 *  under dev-saves/ so a demo never stalls (reads then 404). */
async function couchProxy(req: Request, rest: string): Promise<Response> {
  const url = new URL(req.url);
  if (rest.startsWith("_") && !/^_all_docs$/.test(rest.split("?")[0])) {
    return new Response(JSON.stringify({ error: "forbidden", reason: "only documents and _all_docs" }), { status: 403 });
  }
  const target = `${couchBase}/${db}/${rest}${url.search}`;
  const body = req.method === "GET" || req.method === "HEAD" ? undefined : new Uint8Array(await req.arrayBuffer());
  try {
    if (!couchBase) throw new Error("no chronicle configured");
    const r = await fetch(target, {
      method: req.method, body,
      headers: { authorization: couchAuth, referer: couchBase, "content-type": req.headers.get("content-type") ?? "application/json" },
    });
    return new Response(r.body, { status: r.status, headers: { "content-type": r.headers.get("content-type") ?? "application/json" } });
  } catch (e) {
    if (body) {
      const f = `${devSaves}/${db}/${decodeURIComponent(rest).replace(/[^\w.:-]+/g, "_")}`;
      await Deno.mkdir(`${devSaves}/${db}`, { recursive: true });
      await Deno.writeFile(f, body);
      console.warn(`chronicle unreachable (${(e as Error).message}); saved ${f}`);
      return new Response(JSON.stringify({ ok: true, offline: true, rev: "0-offline" }), { status: 201 });
    }
    return new Response(JSON.stringify({ error: "offline" }), { status: 503 });
  }
}

const TYPES: Record<string, string> = {
  html: "text/html; charset=utf-8", js: "text/javascript; charset=utf-8",
  json: "application/json", css: "text/css", nrrd: "application/octet-stream",
};
const typeOf = (p: string) => TYPES[p.split(".").pop()!.toLowerCase()] ?? "application/octet-stream";

/**
 * `deno bundle` rather than esbuild directly: it resolves the `@slicerlive/*` bare
 * specifiers through web/deno.json's import map natively. esbuild would need the same
 * mapping restated as --alias or a tsconfig `paths` block, since it has no notion of a
 * Deno config (passing --config to it is an error).
 */
async function bundle(entry: string): Promise<string> {
  const cmd = new Deno.Command(Deno.execPath(), {
    args: ["bundle", "--quiet", "--config", `${here}deno.json`, "--platform", "browser", entry],
    stdout: "piped", stderr: "piped",
  });
  const { code, stdout, stderr } = await cmd.output();
  if (code !== 0) throw new Error(new TextDecoder().decode(stderr));
  return new TextDecoder().decode(stdout);
}

let currentRange: string | null = null;   // the request's Range header (LNQ CT slabs fetch byte ranges)
async function serveFile(path: string): Promise<Response> {
  const range = currentRange;              // read before any await: requests interleave
  try {
    const f = await Deno.readFile(path);
    const m = range && !noRanges ? /^bytes=(\d+)-(\d*)$/.exec(range) : null;
    if (m) {
      const a = +m[1], b = m[2] ? Math.min(+m[2], f.length - 1) : f.length - 1;
      if (a > b || a >= f.length) return new Response("bad range", { status: 416, headers: { "content-range": `bytes */${f.length}` } });
      if (rangeDelayMs) await new Promise((r) => setTimeout(r, rangeDelayMs));
      return new Response(f.subarray(a, b + 1), {
        status: 206,
        headers: { "content-type": typeOf(path), "content-range": `bytes ${a}-${b}/${f.length}`, "accept-ranges": "bytes", "cache-control": "no-store" },
      });
    }
    return new Response(f, {
      headers: {
        "accept-ranges": "bytes",
        "content-type": typeOf(path),
        // Payload volumes are immutable once published; let the browser keep them.
        // Source volumes and published payloads are immutable; let the browser keep them.
        "cache-control": /\.(nrrd|json)$/.test(path) && !path.endsWith("cases.json")
          ? "public, max-age=3600"
          : "no-store",
      },
    });
  } catch {
    return new Response("not found", { status: 404 });
  }
}

console.log(`LNQ web  http://localhost:${port}/lnq-worklist.html`);
console.log(`annotate http://localhost:${port}/lnq-annotate-worklist.html   (db ${db}${db === "lnq" ? " PRODUCTION" : ""})`);
console.log(`payloads ${payloads}`);
console.log(`data     ${data}`);
console.log(`couch    ${couchBase || "(none: offline saves)"}/${db}`);

Deno.serve({ port }, async (req) => {
  const url = new URL(req.url);
  currentRange = req.headers.get("range");
  let p = decodeURIComponent(url.pathname);
  if (p === "/") p = "/lnq-worklist.html";

  if (p.startsWith("/couch/")) return couchProxy(req, url.pathname.slice("/couch/".length));
  if (p === "/auth/me") {
    let user = "pieper";
    try { user = JSON.parse(await Deno.readTextFile(annotateConfigPath)).user ?? user; } catch { /* default */ }
    return new Response(JSON.stringify({ user, name: user, roles: [`${db}-annotator`], dev_server: true,
      app: { db, can_read: true, can_write: true } }), { headers: { "content-type": TYPES.json, "cache-control": "no-store" } });
  }
  if (p === "/config.json") {
    try {
      const cfg = JSON.parse(await Deno.readTextFile(annotateConfigPath));
      cfg.db = db; cfg.dev = db !== "lnq";
      cfg.payloadBase ??= "payloads/ct_lymph_nodes/v1";      // relative: the app may live under /annotate/
      // every built payload is annotatable: the curated demo cases first, then the rest
      try {
        const idx = JSON.parse(await Deno.readTextFile(`${payloads}/ct_lymph_nodes/v1/index.json`));
        for (const c of idx.cases ?? []) if (!cfg.cases.includes(c.case_id)) cfg.cases.push(c.case_id);
      } catch { /* no index yet */ }
      return new Response(JSON.stringify(cfg), { headers: { "content-type": TYPES.json, "cache-control": "no-store" } });
    } catch (e) {
      return new Response(JSON.stringify({ error: String(e) }), { status: 500 });
    }
  }
  const ct = p.match(/^\/data\/ct_lymph_nodes\/nrrd\/(MED|ABD)_LYMPH_(\d{3})_0000\.nrrd$/);
  if (ct) return serveFile(`${data}/nrrd/${ct[1]}_LYMPH_${ct[2]}_0000.nrrd`);
  if (p.startsWith("/trainer-api/")) {
    if (!trainerApi) return new Response("no trainer server: start with --trainer-api URL --trainer-token TOKEN", { status: 503 });
    const r = await fetch(trainerApi + url.pathname.slice("/trainer-api".length) + url.search, {
      method: req.method,
      headers: { authorization: `Bearer ${trainerToken}`, "content-type": req.headers.get("content-type") ?? "application/json" },
      body: req.method === "GET" || req.method === "HEAD" ? undefined : await req.arrayBuffer(),
    }).catch((e) => new Response(`trainer server unreachable: ${e.message}`, { status: 502 }));
    return new Response(r.body, { status: r.status, headers: { "content-type": r.headers.get("content-type") ?? "application/octet-stream",
      "cache-control": r.headers.get("cache-control") ?? "no-store" } });
  }
  if (p.startsWith("/payloads/")) return serveFile(payloads + p.slice("/payloads".length));
  if (p.startsWith("/trainer/") && !p.includes("..")) return serveFile(trainer + p.slice("/trainer".length));
  if (p.startsWith("/data/")) return serveFile(data + p.slice("/data".length));

  // Bundle <name>.js from <name>-browser.ts on demand.
  const m = p.match(/^\/([\w-]+)\.js$/);
  if (m) {
    const entry = `${here}${m[1]}-browser.ts`;
    try {
      return new Response(await bundle(entry), {
        headers: { "content-type": TYPES.js, "cache-control": "no-store" },
      });
    } catch (e) {
      console.error(`bundle ${entry}:\n${e}`);
      return new Response(`/* bundle failed:\n${e}\n*/`, { status: 500, headers: { "content-type": TYPES.js } });
    }
  }
  return serveFile(here + p.replace(/^\//, ""));
});
