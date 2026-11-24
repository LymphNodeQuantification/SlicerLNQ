/**
 * LNQ worklist: the cohort table, as the landing surface.
 *
 * Columns and the derived "rescue" delta mirror LNQReviewLib/cohort_list.py so the browser
 * and the desktop module show the same numbers for the same case. Sorting is numeric (the
 * desktop table had to work around PythonQt to get that; here it is just a comparator).
 *
 * Notes are held per case. They are kept in localStorage for now and are NOT yet written to
 * Chronicle -- that needs the per-user auth story, which is deliberately still open. The
 * column is wired so swapping the backing store is a one-function change.
 */
interface Payload { dims: [number, number, number]; mb: number; roles: string[] }
interface Row { case_id: string; has_gt: boolean; _rescue: number | null; _payload: Payload | null;
                [k: string]: unknown }
interface Cases { anatomy: string; anatomies: string[]; cases: Row[] }

type Fmt = "str" | "delta" | "num4" | "num3" | "num2" | "notes";
const COLUMNS: Array<[string, string, Fmt]> = [
  ["Case", "case_id", "str"],
  ["Δ rescue", "_rescue", "delta"],
  ["Dice p≥0.5", "dice_p0.5", "num4"],
  ["Dice p≥0.001", "dice_p0.001", "num4"],
  ["Sens p≥0.5", "sensitivity_p0.5", "num3"],
  ["Prec p≥0.5", "precision_p0.5", "num3"],
  ["GT (mL)", "gt_volume_mL", "num2"],
  ["Pred p≥0.5 (mL)", "pred_volume_mL_p0.5", "num2"],
  ["Missed > p≥0.001", "missed_above_p0.001_frac", "num3"],
  ["Abd/pelv (mL)", "abdominopelvic-v1_volume_mL", "num2"],
  ["Axillary (mL)", "axillary-v1_volume_mL", "num2"],
  ["Inguinal (mL)", "inguinal-v1_volume_mL", "num2"],
  ["Notes", "_notes", "notes"],
];
const DECIMALS: Record<string, number> = { num4: 4, num3: 3, num2: 2, delta: 4 };

const noteKey = (anatomy: string, caseId: string) => `lnq.note.${anatomy}.${caseId}`;
const getNote = (a: string, c: string) => localStorage.getItem(noteKey(a, c)) ?? "";
const setNote = (a: string, c: string, v: string) =>
  v ? localStorage.setItem(noteKey(a, c), v) : localStorage.removeItem(noteKey(a, c));

function cell(row: Row, key: string, fmt: Fmt): { text: string; title?: string; cls: string } {
  if (fmt === "str") return { text: String(row[key] ?? ""), cls: "l" };
  if (fmt === "notes") return { text: "", cls: "l" };
  const v = row[key] as number | null;
  if (v === null || v === undefined) return { text: "—", cls: "r dim" };
  const text = v.toFixed(DECIMALS[fmt] ?? 3);
  if (fmt !== "delta") return { text, cls: "r" };
  // Rescue: positive means a permissive threshold recovers Dice the default missed --
  // i.e. the model saw the node but under-scored it. Those are the reviewable ones.
  return { text: (v > 0 ? "+" : "") + text, cls: "r " + (v > 0.02 ? "good" : v < -0.02 ? "bad" : "") };
}

async function main() {
  const root = new URLSearchParams(location.search).get("root") ?? "/payloads";
  const el = (id: string) => document.getElementById(id)!;
  let data: Cases;
  try {
    data = await (await fetch(`${root}/cases.json`)).json();
  } catch (e) {
    el("status").textContent = `could not load ${root}/cases.json — run web/worker/build_cases.py`;
    return;
  }

  let sortKey = "_rescue", sortDesc = true;
  let filterUnpublished = false;

  const thead = el("thead"), tbody = el("tbody");
  thead.innerHTML = "";
  const tr = document.createElement("tr");
  for (const [label, key, fmt] of COLUMNS) {
    const th = document.createElement("th");
    th.textContent = label;
    th.className = fmt === "str" || fmt === "notes" ? "l" : "r";
    th.onclick = () => {
      if (key === "_notes") return;
      if (sortKey === key) sortDesc = !sortDesc; else { sortKey = key; sortDesc = true; }
      render();
    };
    tr.appendChild(th);
  }
  thead.appendChild(tr);

  function render() {
    const rows = data.cases
      .filter((r) => !filterUnpublished || r._payload)
      .sort((a, b) => {
        const x = a[sortKey], y = b[sortKey];
        if (typeof x === "string" || typeof y === "string") {
          return String(x).localeCompare(String(y)) * (sortDesc ? -1 : 1);
        }
        const nx = x as number | null, ny = y as number | null;
        if (nx === null || nx === undefined) return 1;   // blanks sink, either direction
        if (ny === null || ny === undefined) return -1;
        return (nx - ny) * (sortDesc ? -1 : 1);
      });

    tbody.innerHTML = "";
    for (const r of rows) {
      const tr = document.createElement("tr");
      if (!r._payload) tr.className = "unpublished";
      for (const [, key, fmt] of COLUMNS) {
        const td = document.createElement("td");
        if (fmt === "notes") {
          const input = document.createElement("input");
          input.value = getNote(data.anatomy, r.case_id);
          input.placeholder = "…";
          input.onchange = () => setNote(data.anatomy, r.case_id, input.value);
          td.appendChild(input);
        } else {
          const c = cell(r, key, fmt);
          td.textContent = c.text;
          td.className = c.cls;
          if (key === "case_id" && r._payload) {
            td.title = `${r._payload.dims.join("×")} · ${r._payload.mb} MB · ${r._payload.roles.join(", ")}`;
          }
        }
        tr.appendChild(td);
      }
      if (r._payload) {
        tr.onclick = (e) => {
          if ((e.target as HTMLElement).tagName === "INPUT") return;
          location.href = `lnq-review.html?case=${encodeURIComponent(r.case_id)}` +
            `&anatomy=${encodeURIComponent(data.anatomy)}&root=${encodeURIComponent(root)}`;
        };
      }
      tbody.appendChild(tr);
    }
    const shown = rows.length, pub = data.cases.filter((r) => r._payload).length;
    el("status").textContent =
      `${shown} shown · ${pub}/${data.cases.length} published · ${data.anatomy} · sorted by ${sortKey}`;
  }

  (el("only-published") as HTMLInputElement).onchange = (e) => {
    filterUnpublished = (e.target as HTMLInputElement).checked;
    render();
  };
  render();
}

main();
