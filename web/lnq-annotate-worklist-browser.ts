/**
 * LNQ Annotate worklist: the cohort's cases with each anatomy's latest Chronicle status (the v2
 * per-model review: accepted / rejected / unset clusters), active time and last save -- the
 * progress view for the (view-only) admin, and the annotator's queue. Reads the payload index and
 * the web Annotations in the configured db.
 *
 * Opens cases in a named window ("lnq-annotate"), so the worklist can live on another monitor
 * and keep driving the same viewer window.
 */
import { allWebAnnotations, type AnnotateConfig, applyReader } from "./annotate/chronicle.ts";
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
  // a reader with projects of their own sees (and opens) those; ?round=main shows the main round, view only
  const q = new URLSearchParams(location.search);
  const canWrite = applyReader(cfg, me.user, me.canWrite, q);
  const round = q.get("round") ? `&round=${encodeURIComponent(q.get("round")!)}` : "";
  if (cfg.study) {
    const s = $("study");
    s.style.display = "inline";
    s.textContent = cfg.study + " ";
    const a = document.createElement("a");
    a.style.color = "#cfe0ff";
    a.href = round ? "lnq-annotate-worklist.html" : "lnq-annotate-worklist.html?round=main";
    a.textContent = round ? "· back to my reads" : "· show the main round";
    s.append(a);
  }
  const who = $("who");
  who.textContent = me.devServer ? `dev user ${me.user}` : me.name;
  if (!canWrite) who.textContent += " · view only";
  if (!me.devServer) {
    const a = document.createElement("a"); a.href = `/auth/logout?next=${encodeURIComponent("/auth/")}`; a.textContent = "sign out";
    who.append(" · ", a);
  }
  const index = await (await authFetch(`${cfg.payloadBase}/index.json`)).json() as
    { cases: { case_id: string; anatomy_ml: Record<string, number> }[] };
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
    let acc = 0, rej = 0, moved = 0, unset = 0, active = 0, last = "", old = 0;
    const pills = ORDER.map((a) => {
      const h = head.get(`${cid}|${a}`);
      // the per-model review (v2) only: an earlier tool's saves are not loaded, so they count as not started
      const rv = (h?.review as { schema?: number; accepted?: number; rejected?: number; reassigned_out?: number; unset?: number } | undefined);
      const v2 = !!h && rv?.schema === 2;
      if (h && !v2) old++;
      const s = v2 ? (h!.status as string) : "todo";
      if (v2) {
        touched++;
        if (s === "approved") approved++;
        acc += rv!.accepted ?? 0; rej += rv!.rejected ?? 0; moved += rv!.reassigned_out ?? 0; unset += rv!.unset ?? 0;
        active = Math.max(active, ((h!.timing as { active_s?: number })?.active_s) ?? 0);
        const t = h!.created_at as string;
        if (t > last) last = t;
      }
      const lab = s === "approved" ? "complete" : s === "in_progress" ? `${rv!.unset ?? 0} unset` : "todo";
      return `<span class="pill ${s}" title="${v2 ? `${rv!.accepted ?? 0} accepted · ${rv!.rejected ?? 0} rejected · ${rv!.unset ?? 0} unset` : "not started"}">` +
        `<span class="sw" style="background:${ANAT_COLORS[a]}"></span>${a} ${lab}${v2 ? ` v${h!.version}` : ""}</span>`;
    }).join("");
    const ml = ORDER.map((a) => `<span class="sw" style="background:${ANAT_COLORS[a]}"></span>${Math.round(c.anatomy_ml[a] ?? 0)}`).join(" &nbsp;");
    tr.innerHTML = `<td>${k + 1}</td><td><b>${cid}</b>${old ? ` <span class="muted" title="saved with the earlier version of the tool; not loaded">· earlier save ignored</span>` : ""}</td>
      <td>${ml}</td><td>${pills}</td>
      <td>${acc || rej ? `${acc} accepted · ${rej} rejected${moved ? ` · ${moved} moved` : ""}${unset ? ` · <span class="flag">${unset} unset</span>` : ""}` : "—"}</td>
      <td>${active ? `${Math.floor(active / 60)}m ${active % 60}s` : "—"}</td>
      <td class="muted">${last ? new Date(last).toLocaleString() : "—"}</td>`;
    tr.onclick = () => {
      const w = globalThis.open(`lnq-annotate.html?case=${cid}${round}`, "lnq-annotate");
      w?.focus();
    };
    rows.appendChild(tr);
  });
  $("status").textContent = `${cases.length} cases · ${touched} anatomy annotations · ${approved} complete · db ${cfg.db}`;
  setTimeout(() => location.reload(), 60_000);   // a live-ish progress view
}
main().catch((e) => { $("status").textContent = String(e); });
