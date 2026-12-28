/**
 * LNQ Annotate worklist: the cohort's cases with each anatomy's latest Chronicle status (the v2
 * per-model review: accepted / rejected / unset clusters), active time and last save -- the
 * progress view for the (view-only) admin, and the annotator's queue. Reads the payload index and
 * the web Annotations in the configured db.
 *
 * Opens cases in a named window ("lnq-annotate"), so the worklist can live on another monitor
 * and keep driving the same viewer window.
 */
import { allWebAnnotations, type AnnotateConfig, applyReader, keepQuery } from "./annotate/chronicle.ts";
import { authFetch, whoAmI } from "./annotate/auth.ts";
import { drain, outboxAvailable, unsent } from "./annotate/outbox.ts";

const $ = (id: string) => document.getElementById(id)!;
const ANAT_COLORS: Record<string, string> = {
  axillary: "#ff9664", mediastinal: "#c864e6", abdominopelvic: "#78dc78", inguinal: "#f0dc3c",
};
const ORDER = ["mediastinal", "axillary", "abdominopelvic", "inguinal"];

/** Decisions by confidence (1 low .. 5 high), and how many a checker agreed with or overrode. */
function confidenceCell(c: { decisions?: number; by_confidence?: Record<string, number>; agreed?: number; overridden?: number } | null): string {
  if (!c?.decisions) return "—";
  const b = c.by_confidence ?? {};
  const low = (b["1"] ?? 0) + (b["2"] ?? 0), mid = b["3"] ?? 0, rated = [1, 2, 3, 4, 5].reduce((t, k) => t + (b[String(k)] ?? 0), 0);
  const parts = [low ? `<span class="flag">${low} ≤ 2</span>` : "", mid ? `${mid} at 3` : "", rated ? `${rated} rated` : "no ratings",
    c.agreed ? `${c.agreed} agreed` : "", c.overridden ? `${c.overridden} overridden` : ""].filter(Boolean);
  return `<span title="${[1, 2, 3, 4, 5].map((k) => `${k}: ${b[String(k)] ?? 0}`).join(" · ")} · none: ${b.none ?? 0}">${parts.join(" · ")}</span>`;
}

async function main() {
  const cfg = await (await authFetch("config.json", { cache: "no-store" })).json() as AnnotateConfig;
  if (cfg.dev) { $("dev").style.display = "inline"; $("dev").textContent = `DEV · ${cfg.db}`; }
  const me = await whoAmI();
  // a reader with projects of their own sees (and opens) those; ?round=main shows the main round, view only
  const q = new URLSearchParams(location.search);
  const canWrite = applyReader(cfg, me.user, me.canWrite, q);
  // the round / check mode (?round=main, ?review=<reader>) carries over to the cases it opens
  const round = keepQuery(q);
  const link = (href: string, text: string) => {
    const a = document.createElement("a");
    a.style.color = "#cfe0ff"; a.href = href; a.textContent = text;
    return a;
  };
  const s = $("study");
  if (cfg.reviewOf) {
    s.style.display = "inline";
    s.textContent = cfg.study + " ";
    s.append(link("lnq-annotate-worklist.html", "· back to my worklist"));
  } else if (cfg.study) {
    s.style.display = "inline";
    s.textContent = cfg.study + " ";
    s.append(link(q.get("round") ? "lnq-annotate-worklist.html" : "lnq-annotate-worklist.html?round=main",
      q.get("round") ? "· back to my reads" : "· show the main round"));
  }
  // someone who is not a reader can check a reader's reads (agree with or override their decisions)
  if (!cfg.reviewOf && !cfg.readers?.[me.user]) {
    for (const r of Object.keys(cfg.readers ?? {})) {
      s.style.display = "inline";
      s.append(" ", link(`lnq-annotate-worklist.html?review=${encodeURIComponent(r)}`, `check ${r}'s reads`));
    }
  }
  const who = $("who");
  who.textContent = me.devServer ? `dev user ${me.user}` : me.name;
  if (!canWrite) who.textContent += " · view only";
  if (!me.devServer) {
    const a = document.createElement("a"); a.href = `/auth/logout?next=${encodeURIComponent("/auth/")}`; a.textContent = "sign out";
    who.append(" · ", a);
  }
  // saves kept in this browser that have not reached the server yet (a case page closed while it was
  // still sending one, or the server was down): sent first, so the table below includes them
  cfg.user = me.user;
  if (canWrite && await outboxAvailable()) {
    const waiting = await unsent(cfg).catch(() => []);
    if (waiting.length) {
      $("status").textContent = `sending ${waiting.length} save${waiting.length > 1 ? "s" : ""} kept in this browser…`;
      const failed = await drain(cfg, () => {}).catch(() => waiting);
      if (failed.length) {
        const el = $("save-alert");
        el.textContent = `${failed.length} save${failed.length > 1 ? "s" : ""} could not be sent (${[...new Set(failed.map((j) => j.caseId))].join(", ")}: ` +
          `${failed[0].error ?? "failed"}). ${failed.length > 1 ? "They are" : "It is"} kept in this browser and sent again each time a case or this page opens.`;
        el.hidden = false;
      }
    }
  }
  const index = await (await authFetch(`${cfg.payloadBase}/index.json`)).json() as
    { cases: { case_id: string; anatomy_ml: Record<string, number> }[] };
  // which cases have anatomy flags yet (the segmentation runs a case at a time; 2026-12-28)
  const anatIndex = await authFetch(`${cfg.payloadBase}/anatomy-index.json`, { cache: "no-store" })
    .then((r) => (r.ok ? r.json() : null)).catch(() => null) as { tool: string; version: string; cases: string[] } | null;
  const hasAnat = new Set(anatIndex?.cases ?? []);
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
    // the whole case's decisions, from its newest save (every save carries them)
    let summary: { decisions?: number; by_confidence?: Record<string, number>; agreed?: number; overridden?: number } | null = null, newest = "";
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
        const cs = (rv as { case?: typeof summary }).case;
        if (cs && t > newest) { newest = t; summary = cs; }
      }
      const lab = s === "approved" ? "complete" : s === "in_progress" ? `${rv!.unset ?? 0} unset` : "todo";
      return `<span class="pill ${s}" title="${v2 ? `${rv!.accepted ?? 0} accepted · ${rv!.rejected ?? 0} rejected · ${rv!.unset ?? 0} unset` : "not started"}">` +
        `<span class="sw" style="background:${ANAT_COLORS[a]}"></span>${a} ${lab}${v2 ? ` v${h!.version}` : ""}</span>`;
    }).join("");
    const ml = ORDER.map((a) => `<span class="sw" style="background:${ANAT_COLORS[a]}"></span>${Math.round(c.anatomy_ml[a] ?? 0)}`).join(" &nbsp;");
    const an = hasAnat.has(cid) ? ` <span class="muted" title="anatomy flags available (${anatIndex!.tool} ${anatIndex!.version})">· anatomy ✓</span>` : "";
    tr.innerHTML = `<td>${k + 1}</td><td><b>${cid}</b>${an}${old ? ` <span class="muted" title="saved with the earlier version of the tool; not loaded">· earlier save ignored</span>` : ""}</td>
      <td>${ml}</td><td>${pills}</td>
      <td>${acc || rej ? `${acc} accepted · ${rej} rejected${moved ? ` · ${moved} moved` : ""}${unset ? ` · <span class="flag">${unset} unset</span>` : ""}` : "—"}</td>
      <td>${confidenceCell(summary)}</td>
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
