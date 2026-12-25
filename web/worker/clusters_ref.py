#!/usr/bin/env python3
"""Python reference for LNQ Annotate v2's per-model clusters (web/annotate/case-state.ts
clustersAt): every 26-connected component of {q_model >= c} on a case with nothing decided, as a
sorted list of sizes. SimpleITK ConnectedComponent(fullyConnected=True) on the payload's own
integer codes, so the sizes must match the browser's exactly (web/test/cluster-parity.ts).
    python3 -I web/worker/clusters_ref.py probes.json > results.json
"""
import json, os, sys
import SimpleITK as sitk

PAYLOADS = os.path.expanduser("~/lnq-data/web-payloads/ct_lymph_nodes/v1")


def main():
    probes = json.load(open(sys.argv[1]))
    out, cache = [], {}
    for p in probes:
        key = (p["case"], p["model"])
        if key not in cache:
            cache = {key: sitk.ReadImage(f"{PAYLOADS}/{p['case']}/q-{p['model']}.nrrd")}
        q = cache[key]
        mask = sitk.Cast(sitk.GreaterEqual(q, int(p["code"])), sitk.sitkUInt8)
        cc = sitk.ConnectedComponent(mask, True)
        st = sitk.LabelShapeStatisticsImageFilter()
        st.Execute(cc)
        sizes = sorted((st.GetNumberOfPixels(l) for l in st.GetLabels()), reverse=True)
        out.append({**p, "sizes": sizes})
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
