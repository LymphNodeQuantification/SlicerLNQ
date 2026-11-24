/**
 * LNQ Annotate worklist: the cohort's cases with each anatomy's latest Chronicle status, node
 * counts, active time and last save -- the progress view for the (view-only) admin, and the
 * annotator's queue. Reads the payload index and the web Annotations in the configured db.
 *
 * Opens cases in a named window ("lnq-annotate"), so the worklist can live on another monitor
 * and keep driving the same viewer window.
 */
import { allWebAnnotations, type AnnotateConfig } from "./annotate/chronicle.ts";
import { authFetch, whoAmI } from "./annotate/auth.ts";

const $ = (id: string) => document.getElementById(id)!;
const ANAT_COLORS: Record<string, string> = {
  axillary: "#ff9664", mediastinal: "#c864e6", abdominopelvic: "#78dc78", inguinal: "#f0dc3c",
};
const ORDER = ["mediastinal", "axillary", "abdominopelvic", "inguinal"];

async function main() {
  const cfg = await (await authFetch("config.json", { cache: "no-store" })).json() as AnnotateConfig;
  if (cfg.dev) { $("dev").style.display = "inline"; $("dev").textContent = `DEV · ${cfg.db}`; }
  const me = await whoAmI();
  const who = $("who");
  who.textContent = me.devServer ? `dev user ${me.user}` : me.name;
  if (!me.canWrite) who.textContent += " · view only";
  if (!me.devServer) {
    const a = document.createElement("a"); a.href = `/auth/logout?next=${encodeURIComponent("/auth/")}`; a.textContent = "sign out";
    who.append(" · ", a);
  }
  const index = await (await authFetch(`${cfg.payloadBase}/index.json`)).json() as
    { cases: { case_id: string; anatomy_ml: Record<string, number>; fp_flags: string[]; auto_points: number }[] };
  const anns = await allWebAnnotations().catch(() => []);
  const projToAnat: Record<string, string> = {};
  for (const [a, p] of Object.entries(cfg.projects)) projToAnat[p.project_id] = a;
  // head per (case, anatomy)
  const head = new Map<string, Record<string, unknown>>();
  for (const d of anns) {
    const a = projToAnat[d.project_id as string];
    if (!a) continue;
    const k = `${d.case_id}|${a}`;
    const h = head.get(k);
    if (!h || (d.version as number) > (h.version as number)) head.set(k, d);
  }
  const byCase = new Map(index.cases.map((c) => [c.case_id, c]));
  const cases = cfg.cases.filter((c) => byCase.has(c));
  const rows = $("rows");
  let approved = 0, touched = 0;
  cases.forEach((cid, k) => {
    const c = byCase.get(cid)!;
    const tr = document.createElement("tr");
    tr.className = "case";
    let nodes = { add: 0, adjust: 0, delete: 0 }, active = 0, last = "", kept = 0;
    // large outputs: the saved review state when there is one, else the payload's size flag
    const flags: string[] = [];
    const pills = ORDER.map((a) => {
      const h = head.get(`${cid}|${a}`);
      const s = (h?.status as string) ?? "todo";
      if (h) {
        touched++;
        if (s === "approved") approved++;
        for (const n of (h.nodes as { action: string }[]) ?? []) if (n.action in nodes) nodes[n.action as keyof typeof nodes]++;
        active = Math.max(active, ((h.timing as { active_s?: number })?.active_s) ?? 0);
        const t = h.created_at as string;
        if (t > last) last = t;
      }
      const lo = h?.large_outputs as { unreviewed?: number; components?: { decision: string }[] } | undefined;
      kept += (lo?.components ?? []).filter((x) => x.decision === "kept").length;
      if (lo && typeof lo.unreviewed === "number") { if (lo.unreviewed > 0) flags.push(`${a} ×${lo.unreviewed}`); }
      else if (c.fp_flags.includes(a)) flags.push(a);
      const lab = s === "approved" ? "complete" : s === "in_progress" ? "in progress" : "todo";
      return `<span class="pill ${s}"><span class="sw" style="background:${ANAT_COLORS[a]}"></span>${a} ${lab}${h ? ` v${h.version}` : ""}</span>`;
    }).join("");
    const ml = ORDER.map((a) => `<span class="sw" style="background:${ANAT_COLORS[a]}"></span>${Math.round(c.anatomy_ml[a] ?? 0)}`).join(" &nbsp;");
    tr.innerHTML = `<td>${k + 1}</td><td><b>${cid}</b>${flags.length ? ` <span class="flag" title="large outputs not yet kept or removed">⚠ large: ${flags.join(", ")}</span>` : ""}</td>
      <td>${ml}</td><td>${pills}</td>
      <td>${nodes.add} added · ${nodes.adjust} adjusted · ${nodes.delete} removed${kept ? ` · ${kept} large kept` : ""}</td>
      <td>${active ? `${Math.floor(active / 60)}m ${active % 60}s` : "—"}</td>
      <td class="muted">${last ? new Date(last).toLocaleString() : "—"}</td>`;
    tr.onclick = () => {
      const w = globalThis.open(`lnq-annotate.html?case=${cid}`, "lnq-annotate");
      w?.focus();
    };
    rows.appendChild(tr);
  });
  $("status").textContent = `${cases.length} cases · ${touched} anatomy annotations · ${approved} complete · db ${cfg.db}`;
  setTimeout(() => location.reload(), 60_000);   // a live-ish progress view
}
main().catch((e) => { $("status").textContent = String(e); });
