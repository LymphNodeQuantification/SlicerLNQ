#!/usr/bin/env python3
"""Build cases.json: the worklist index, from qc.csv plus what was actually published.

Mirrors LNQReviewLib/cohort_list.py -- same columns, same derived "rescue" delta -- so the
browser worklist and the desktop cohort table show the same numbers. Rows are annotated
with whether a payload exists, so the worklist can grey out anything not yet published.
"""
import argparse, csv, glob, json, os


def maybe_float(s):
    """cohort_list.py:124 -- blank and the literal True/False are not numbers."""
    try:
        return float(s) if s not in (None, "", "True", "False") else None
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser("~/lnq-data/idc/ct_lymph_nodes"))
    ap.add_argument("--payloads", default=os.path.expanduser("~/lnq-data/web-payloads"))
    ap.add_argument("--anatomy", default="mediastinal-v1")
    ap.add_argument("--out", default=None, help="default: <payloads>/cases.json")
    a = ap.parse_args()
    out = a.out or f"{a.payloads}/cases.json"

    qc = f"{a.data_root}/qc/{a.anatomy}/qc.csv"
    rows = []
    if os.path.exists(qc):
        with open(qc, newline="") as f:
            for r in csv.DictReader(f):
                d_low, d_high = maybe_float(r.get("dice_p0.001")), maybe_float(r.get("dice_p0.5"))
                # "Rescue": how much Dice a permissive threshold recovers over the model's
                # default operating point. Large positive = the model saw it but scored it low.
                r["_rescue"] = (d_low - d_high) if (d_low is not None and d_high is not None) else None
                for k in list(r):
                    if k not in ("case_id", "has_gt", "_rescue"):
                        r[k] = maybe_float(r[k])
                r["has_gt"] = str(r.get("has_gt")).lower() == "true"
                rows.append(r)

    # Which (case, anatomy) payloads actually exist, and how big they are.
    published = {}
    for m in glob.glob(f"{a.payloads}/*/*/meta.json"):
        d = json.load(open(m))
        published.setdefault(d["case_id"], {})[d["anatomy"]] = {
            "dims": d["dims"],
            "mb": round(sum(f["bytes"] for f in d["files"].values()) / 1e6, 1),
            "roles": sorted(d["files"]),
        }
    for r in rows:
        r["_payload"] = published.get(r["case_id"], {}).get(a.anatomy)

    anatomies = sorted({an for v in published.values() for an in v})
    json.dump({"anatomy": a.anatomy, "anatomies": anatomies,
               "generated_from": os.path.basename(qc) if os.path.exists(qc) else None,
               "cases": rows}, open(out, "w"), indent=1)
    have = sum(1 for r in rows if r["_payload"])
    print(f"{out}: {len(rows)} rows, {have} with a published {a.anatomy} payload")


if __name__ == "__main__":
    main()
