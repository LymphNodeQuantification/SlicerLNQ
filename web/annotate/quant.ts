/**
 * LNQ residual codes: the browser side of web/worker/lnqweb_quant.py.
 *
 * Python is the ONLY quantizer. The browser receives uint16 codes and compares integers, so a
 * threshold chosen here selects exactly the voxels the Python reference selects. These helpers
 * only map between codes, probabilities (for display/logging) and slider positions.
 *
 *   code(p) = 0 if p < 1e-8, else min(65535, 1 + floor((log10 p + 8) * 65534/8))
 *   p_lo(k) = 10 ** ((k - 1) / (65534/8) - 8)       smallest p with code k
 */
export const DECADES = 8;
export const SCALE = 65534 / DECADES;       // 8191.75 codes per decade (0.028 % steps)
export const MAX_CODE = 65535;

/** Smallest probability that maps to code k (0 for k = 0). */
export function pLo(k: number): number {
  return k <= 0 ? 0 : 10 ** ((k - 1) / SCALE - DECADES);
}

/** Code for a probability. Display/preset use only: data codes always come from Python. */
export function codeOf(p: number): number {
  if (!(p >= 1e-8)) return 0;
  return Math.min(MAX_CODE, 1 + Math.floor((Math.log10(p) + DECADES) * SCALE));
}

/** Slider (0..ticks) <-> code, linear in log p between [loP, 1]. */
export function sliderToCode(tick: number, ticks: number, loP: number): number {
  const c0 = codeOf(loP);
  const f = Math.min(Math.max(tick / ticks, 0), 1);
  return Math.round(c0 + f * (MAX_CODE - c0));
}
export function codeToSlider(code: number, ticks: number, loP: number): number {
  const c0 = codeOf(loP);
  return Math.round(Math.min(Math.max((code - c0) / (MAX_CODE - c0), 0), 1) * ticks);
}

export function fmtP(p: number): string {
  if (p <= 0) return "0";
  if (p >= 0.01) return p.toFixed(p >= 0.1 ? 2 : 3);
  return p.toExponential(1);
}
