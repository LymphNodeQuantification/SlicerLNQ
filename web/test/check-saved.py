#!/usr/bin/env python3
"""Check LNQ Annotate saves in a DEV database from the Python side (what nnU-Net export will see).

For every web Annotation (annotation:lnqweb.*) in the db: download its .seg.nrrd blob, read it
with SimpleITK, and check (1) it is on exactly the CT grid (same_grid), (2) it is binary 0/1,
(3) its voxel count equals the Annotation's `voxels`, and (4) its blob sha256 matches its id.
Also parses the markups and events blobs.

    python3 -I web/test/check-saved.py --db lnq-dev [--case MED_LYMPH_087]
"""
import argparse, base64, hashlib, json, os, sys, tempfile, urllib.parse, urllib.request

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "worker"))
from lnq_publish import same_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--db", default="lnq-dev")
ap.add_argument("--case")
ap.add_argument("--data-root", default=os.path.expanduser("~/lnq-data/idc/ct_lymph_nodes"))
ap.add_argument("--conf", default=os.path.join(os.path.dirname(__file__), "..", "..", "..", "SlicerLNQ-Chronicler", "chronicle.conf"))
a = ap.parse_args()
if a.db == "lnq":
    sys.exit("dev databases only")
conf = dict(l.strip().split("=", 1) for l in open(a.conf) if "=" in l and not l.strip().startswith("#"))
# COUCH_URL (a local throwaway CouchDB, as for the saving tests) wins over the production domain
base = conf["COUCH_URL"].strip().rstrip("/") if conf.get("COUCH_URL") else f"https://{conf['DOMAIN_NAME'].strip()}"
auth = "Basic " + base64.b64encode(f"admin:{conf['COUCHDB_ADMIN_PASSWORD'].strip().strip(chr(34))}".encode()).decode()


def get(path, raw=False):
    r = urllib.request.Request(base + path, headers={"Authorization": auth, "Referer": base})
    with urllib.request.urlopen(r, timeout=120) as resp:
        return resp.read() if raw else json.load(resp)


q = urllib.parse.urlencode({"include_docs": "true", "startkey": json.dumps("annotation:lnqweb."),
                            "endkey": json.dumps("annotation:lnqweb.￰")})
docs = [r["doc"] for r in get(f"/{a.db}/_all_docs?{q}")["rows"]]
if a.case:
    docs = [d for d in docs if d["case_id"] == a.case]
ok = True
for d in docs:
    blob = d["seg_ref"]["blob_id"]
    bdoc = get(f"/{a.db}/{urllib.parse.quote(blob, safe='')}")
    name = next(iter(bdoc["_attachments"]))
    data = get(f"/{a.db}/{urllib.parse.quote(blob, safe='')}/{urllib.parse.quote(name)}", raw=True)
    sha_ok = hashlib.sha256(data).hexdigest() == blob.split(":", 1)[1]
    with tempfile.NamedTemporaryFile(suffix=".seg.nrrd", delete=False) as f:
        f.write(data)
        path = f.name
    seg = sitk.ReadImage(path)
    os.unlink(path)
    ct = sitk.ImageFileReader()
    ct.SetFileName(f"{a.data_root}/nrrd/{d['case_id']}_0000.nrrd")
    ct.ReadImageInformation()
    ref = sitk.Image(ct.GetSize(), sitk.sitkUInt8)
    ref.SetOrigin(ct.GetOrigin()); ref.SetSpacing(ct.GetSpacing()); ref.SetDirection(ct.GetDirection())
    arr = sitk.GetArrayViewFromImage(seg)
    vals = set(np.unique(arr).tolist())
    n = int((arr > 0).sum())
    good = sha_ok and same_grid(seg, ref, 1e-6) and vals <= {0, 1} and n == d["voxels"]
    ok &= good
    extra = []
    for ref_key in ("markups_ref", "events_ref", "rejected_ref", "review_ref"):
        r = d.get(ref_key)
        if not r:
            continue
        bd = get(f"/{a.db}/{urllib.parse.quote(r['blob_id'], safe='')}")
        nm = next(iter(bd["_attachments"]))
        raw = get(f"/{a.db}/{urllib.parse.quote(r['blob_id'], safe='')}/{urllib.parse.quote(nm)}", raw=True)
        if ref_key == "review_ref":
            rv = json.loads(raw)
            extra.append(f"review: {len(rv['clusters'])} decided clusters")
        elif ref_key == "markups_ref":
            extra.append(f"{len(json.loads(raw)['markups'][0]['controlPoints'])} points")
        elif ref_key == "events_ref":
            extra.append(f"{len(raw.splitlines())} events")
        else:
            extra.append(f"rejected {r.get('voxels')} vox")
    print(f"{'OK ' if good else 'BAD'} {d['_id']}  {d['status']:<11} voxels {n} (doc {d['voxels']})  "
          f"grid {'same' if same_grid(seg, ref, 1e-6) else 'DIFFERENT'}  values {sorted(vals)}  sha {'ok' if sha_ok else 'BAD'}  "
          f"segment '{seg.GetMetaData('Segment0_Name') if seg.HasMetaDataKey('Segment0_Name') else '?'}'  {', '.join(extra)}")
print("all good" if ok else "PROBLEMS FOUND")
sys.exit(0 if ok else 1)
