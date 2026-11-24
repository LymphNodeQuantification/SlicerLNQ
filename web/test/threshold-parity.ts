/**
 * Does the TS threshold mapping agree with the Slicer module it was ported from?
 *
 * The oracle comes from LNQReviewLib/tools.py's ThresholdController running inside a live
 * Slicer -- see web/test/make-threshold-oracle.py. It is deliberately not reimplemented
 * here, which would only test this file against itself.
 *
 * Run: deno run -A --no-check --config web/deno.json web/test/threshold-parity.ts <oracle.json>
 */
import { sliderToThreshold, thresholdToSlider } from "../lnq-review-scene.ts";

const path = Deno.args[0];
if (!path) { console.error("usage: threshold-parity.ts <oracle.json>"); Deno.exit(2); }
const oracle = JSON.parse(await Deno.readTextFile(path)) as {
  sliderToThreshold: Record<string, number>;
  thresholdToSlider: Record<string, number>;
};

// Both sides do the same float64 arithmetic, so agreement should be to rounding, not "close".
const REL_TOL = 1e-12;
let fails = 0, checks = 0;

for (const [tick, want] of Object.entries(oracle.sliderToThreshold)) {
  const got = sliderToThreshold(Number(tick));
  const rel = want === 0 ? Math.abs(got) : Math.abs(got - want) / Math.abs(want);
  checks++;
  if (!(rel <= REL_TOL)) {
    console.error(`  FAIL sliderToThreshold(${tick}) = ${got} want ${want} (rel ${rel.toExponential(2)})`);
    fails++;
  }
}
for (const [p, want] of Object.entries(oracle.thresholdToSlider)) {
  const got = thresholdToSlider(Number(p));
  checks++;
  if (got !== want) {
    console.error(`  FAIL thresholdToSlider(${p}) = ${got} want ${want}`);
    fails++;
  }
}

// Round-trip: a tick -> p -> tick must land back on itself across the whole range.
for (let t = 0; t <= 1000; t++) {
  checks++;
  const back = thresholdToSlider(sliderToThreshold(t));
  if (back !== t) { console.error(`  FAIL round-trip tick ${t} -> ${back}`); fails++; }
}

console.log(`${checks} checks, ${fails} failure(s)`);
Deno.exit(fails ? 1 : 0);
