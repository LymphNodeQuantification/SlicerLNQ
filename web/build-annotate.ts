/**
 * Build LNQ Annotate as static files for Caddy (production: /annotate/ and /annotate-dev/).
 *
 *   deno run -A --config web/deno.json web/build-annotate.ts [--out web/dist/annotate]
 *       [--dev-config web/annotate-config.dev.json] [--prod-config FILE] [--payloads DIR]
 *
 * Output:
 *   <out>/app/                  the pages + bundled JS (+ version.json), shared by both apps
 *   <out>/config/annotate-dev/config.json   from the dev config, every built payload case
 *   <out>/config/annotate/config.json       only when --prod-config is given (written by
 *                                           SlicerLNQ-Chronicler/bin/setup-annotate-projects.py --prod)
 *
 * Every URL the app uses is relative to its page (config.json, couch/, payloads/, data/), so the same
 * bundle serves /annotate/ (db lnq) and /annotate-dev/ (db lnq-dev); Caddy maps each prefix onto its
 * database. No `user` is written: who saves comes from the sign-in (/auth/me).
 */
const args = new Map<string, string>();
for (let i = 0; i < Deno.args.length; i += 2) args.set(Deno.args[i].replace(/^--/, ""), Deno.args[i + 1]);
const here = new URL(".", import.meta.url).pathname;
const out = args.get("out") ?? `${here}dist/annotate`;
const payloads = args.get("payloads") ?? new URL("../../../../lnq-data/web-payloads", import.meta.url).pathname;
const devConfig = args.get("dev-config") ?? `${here}annotate-config.dev.json`;
const prodConfig = args.get("prod-config");

async function bundle(entry: string): Promise<string> {
  const { code, stdout, stderr } = await new Deno.Command(Deno.execPath(), {
    args: ["bundle", "--quiet", "--config", `${here}deno.json`, "--platform", "browser", "--minify", entry],
    stdout: "piped", stderr: "piped",
  }).output();
  if (code !== 0) throw new Error(new TextDecoder().decode(stderr));
  return new TextDecoder().decode(stdout);
}

async function git(...a: string[]) {
  const r = await new Deno.Command("git", { args: ["-C", here, ...a], stdout: "piped", stderr: "null" }).output();
  return new TextDecoder().decode(r.stdout).trim();
}

/** Cases with a built payload: the config's curated cases first, then the rest of the index. */
async function withAllCases(cfg: Record<string, unknown>) {
  const idx = JSON.parse(await Deno.readTextFile(`${payloads}/ct_lymph_nodes/v1/index.json`)) as { cases: { case_id: string }[] };
  const built = new Set(idx.cases.map((c) => c.case_id));
  const cases = [...new Set([...(cfg.cases as string[] ?? []), ...idx.cases.map((c) => c.case_id)])].filter((c) => built.has(c));
  return { ...cfg, cases };
}

async function writeConfig(app: string, cfg: Record<string, unknown>, db: string, dev: boolean) {
  const { user: _drop, ...rest } = cfg;
  const c = { ...(await withAllCases(rest)), db, dev, payloadBase: "payloads/ct_lymph_nodes/v1" };
  for (const [a, p] of Object.entries(c.projects as Record<string, { project_id: string }>)) {
    if (!/^project:[0-9a-f-]{36}$/.test(p.project_id)) throw new Error(`${app}: bad project id for ${a}`);
  }
  await Deno.mkdir(`${out}/config/${app}`, { recursive: true });
  await Deno.writeTextFile(`${out}/config/${app}/config.json`, JSON.stringify(c, null, 1) + "\n");
  console.log(`config ${app}: db ${db}, ${(c.cases as string[]).length} cases`);
}

await Deno.remove(out, { recursive: true }).catch(() => {});
await Deno.mkdir(`${out}/app`, { recursive: true });
for (const name of ["lnq-annotate", "lnq-annotate-worklist"]) {
  await Deno.writeTextFile(`${out}/app/${name}.js`, await bundle(`${here}${name}-browser.ts`));
  await Deno.copyFile(`${here}${name}.html`, `${out}/app/${name}.html`);
  console.log(`app ${name}.html + .js`);
}
// the case-prep worker (annotate/prep.ts): no page of its own
await Deno.writeTextFile(`${out}/app/lnq-annotate-prep.js`, await bundle(`${here}lnq-annotate-prep-browser.ts`));
await Deno.writeTextFile(`${out}/app/lnq-annotate-basins.js`, await bundle(`${here}lnq-annotate-basins-browser.ts`));
console.log("app lnq-annotate-prep.js (worker)");
// the user guide and cheat sheet (help/*.html, their CSS/JS and the screenshots; not the capture script)
async function copyHelp(from: string, to: string) {
  await Deno.mkdir(to, { recursive: true });
  let n = 0;
  for await (const e of Deno.readDir(from)) {
    if (e.isDirectory) { n += await copyHelp(`${from}/${e.name}`, `${to}/${e.name}`); continue; }
    if (!/\.(html|css|js|json|webp|png|svg)$/.test(e.name)) continue;
    await Deno.copyFile(`${from}/${e.name}`, `${to}/${e.name}`);
    n++;
  }
  return n;
}
console.log(`app help/: ${await copyHelp(`${here}help`, `${out}/app/help`)} files`);
const version = {
  built_at: new Date().toISOString(), git: await git("rev-parse", "--short", "HEAD"),
  dirty: (await git("status", "--porcelain", "--", ".")).length > 0,
};
await Deno.writeTextFile(`${out}/app/version.json`, JSON.stringify(version) + "\n");

const dev = JSON.parse(await Deno.readTextFile(devConfig));
if (dev.db === "lnq") throw new Error("the dev config points at production lnq");
await writeConfig("annotate-dev", dev, "lnq-dev", true);
if (prodConfig) {
  const prod = JSON.parse(await Deno.readTextFile(prodConfig));
  if (prod.db !== "lnq") throw new Error(`--prod-config is for db ${prod.db}, not lnq`);
  await writeConfig("annotate", prod, "lnq", false);
}
console.log(`built ${out} (${version.git}${version.dirty ? ", uncommitted changes" : ""})`);
