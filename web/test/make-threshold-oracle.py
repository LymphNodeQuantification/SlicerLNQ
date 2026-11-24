#!/usr/bin/env python3
"""Emit the threshold-parity oracle from the SHIPPING Slicer module.

Must run inside Slicer (LNQReviewLib/tools.py imports qt/slicer/vtk at module level), so
this is fed to a running Slicer's MCP `execute_python`. Reimplementing the maths here
instead would only test the port against itself.

    # with a Slicer running the slicer-mcp server on :2027
    python3 web/test/make-threshold-oracle.py > /tmp/threshold_oracle.json
    deno run -A --no-check --config web/deno.json \
        web/test/threshold-parity.ts /tmp/threshold_oracle.json
"""
import json, os, sys, urllib.request

MCP = os.environ.get("SLICER_MCP", "http://localhost:2027/mcp")
CODE = r'''
import json, importlib, sys
sys.path.insert(0, "%s")
from LNQReviewLib import tools
importlib.reload(tools)
C = tools.ThresholdController
ticks = list(range(0, 1001, 25)) + [1, 7, 333, 999]
__result = json.dumps({
    "constants": {"LOG_MIN": C.LOG_MIN, "LOG_MAX": C.LOG_MAX, "SLIDER_TICKS": C.SLIDER_TICKS},
    "sliderToThreshold": {str(t): C.sliderToThreshold(t) for t in ticks},
    "thresholdToSlider": {repr(p): C.thresholdToSlider(p)
                          for p in [1e-5, 1e-4, 1e-3, 0.01, 0.1, 0.3, 0.5, 0.9, 1.0, 0.0, -1.0]},
})
''' % os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "LNQReview")

req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
       "params": {"name": "execute_python", "arguments": {"code": CODE}}}
r = urllib.request.Request(MCP, data=json.dumps(req).encode(),
                           headers={"Content-Type": "application/json",
                                    "Accept": "application/json"})
with urllib.request.urlopen(r, timeout=120) as f:
    body = json.load(f)
text = body["result"]["content"][0]["text"]
# execute_python returns __result; it may arrive as a JSON string or already decoded.
d = json.loads(text)
if isinstance(d, str):
    d = json.loads(d)
json.dump(d, sys.stdout, indent=2)
