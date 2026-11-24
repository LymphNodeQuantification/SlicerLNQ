/**
 * The layer recipe LNQReview uses, ported from the desktop module so the browser shows the
 * same thing. Everything is visible at once -- the point of review is comparing layers, so
 * none of them may hide another:
 *
 *   slices   CT grayscale background
 *            + probability as an Inferno heatmap FOREGROUND (compositing "add", so
 *              sub-threshold voxels contribute nothing -- Slicer's SetApplyThreshold look)
 *            + NIH annotation as a pale-yellow OVERLAY: fill 0.15 + outline 1.0
 *            + LNQ prediction as a purple LABEL layer at 0.35
 *   3d       probability volume-rendered as a narrow iso-band at the threshold
 *            + both segmentations as semi-transparent surfaces (0.33)
 *
 * Values are the desktop module's, not invented here:
 *   LNQReview.py:145-152  NIH  fill 0.15, outline 1.0, 3D 0.33, colour (1.00, 0.95, 0.55)
 *   LNQReview.py:157-165  model fill 0.35,             3D 0.33, colour (0.78, 0.39, 0.90)
 *   LNQReview.py:212-243  CT background + probability Inferno foreground at 0.55
 *   LNQReview.py:478-533  the log-space iso-band and its Inferno-ish RGB points
 */

/** Slicer's "SetWindowLevelMinMax(threshold, 1.0)" expressed as (window, level). */
export function windowLevelFromThreshold(t: number): [number, number] {
  const lo = Math.min(Math.max(t, 0), 0.999), hi = 1.0;
  return [Math.max(hi - lo, 1e-6), (hi + lo) / 2];
}

/** Inferno control points (matplotlib), enough of them to read as the same colormap. */
const INFERNO: Array<[number, number, number]> = [
  [0.001, 0.000, 0.014], [0.087, 0.045, 0.216], [0.231, 0.060, 0.437],
  [0.380, 0.087, 0.505], [0.525, 0.133, 0.498], [0.666, 0.190, 0.442],
  [0.797, 0.280, 0.346], [0.896, 0.404, 0.226], [0.961, 0.559, 0.095],
  [0.985, 0.735, 0.084], [0.961, 0.926, 0.351], [0.988, 0.998, 0.645],
];

function ramp(stops: Array<[number, number, number]>, t: number): [number, number, number] {
  const x = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2), f = x - i;
  const a = stops[i], b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/**
 * 256-entry Inferno LUT for the slice foreground.
 *
 * Index 0 is forced to black: with compositing "add" the low end of the ramp is what shows
 * through everywhere the probability is below threshold, and Inferno's own dark-purple floor
 * would tint the whole CT. Black adds nothing, which is what Slicer's applied threshold does.
 */
export function infernoLUT(): Uint8Array {
  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = i === 0 ? [0, 0, 0] : ramp(INFERNO, i / 255);
    lut[i * 4] = r * 255; lut[i * 4 + 1] = g * 255; lut[i * 4 + 2] = b * 255; lut[i * 4 + 3] = 255;
  }
  return lut;
}

/**
 * The 3D iso-band transfer function: a narrow opacity spike where the probability crosses
 * the threshold, so the 3D view shows the same iso-surface the slice threshold implies.
 *
 * The band is half a decade wide in LOG space (LNQReview.py:487-492). That matters: at
 * p=0.001 a linear +/-10% band would be 1e-4 wide, far below the ray-caster's sampling
 * density, and would simply not render.
 */
export function isoBandLUT(threshold: number): Uint8Array {
  const t = Math.max(1e-5, Math.min(0.999, threshold));
  const logEps = 0.5;
  const lo = Math.max(1e-6, t / 10 ** logEps);
  const hi = Math.min(1.0, t * 10 ** logEps);

  // Same control points as the desktop module's RGB transfer function.
  const rgbAt = (p: number): [number, number, number] => {
    const stops: Array<[number, [number, number, number]]> = [
      [0.0, [0.05, 0.03, 0.18]], [lo, [0.40, 0.10, 0.40]],
      [t, [1.00, 0.75, 0.10]], [hi, [0.95, 0.55, 0.10]], [1.0, [1.00, 0.95, 0.85]],
    ];
    for (let i = 0; i < stops.length - 1; i++) {
      const [x0, c0] = stops[i], [x1, c1] = stops[i + 1];
      if (p <= x1) {
        const f = x1 > x0 ? (p - x0) / (x1 - x0) : 0;
        return [c0[0] + (c1[0] - c0[0]) * f, c0[1] + (c1[1] - c0[1]) * f, c0[2] + (c1[2] - c0[2]) * f];
      }
    }
    return stops[stops.length - 1][1];
  };
  // Opacity: 0 at 0, 0 at lo, 1 at t, 0 at hi, 0 at 1 — the spike.
  const alphaAt = (p: number): number => {
    if (p <= lo || p >= hi) return 0;
    return p <= t ? (p - lo) / Math.max(t - lo, 1e-9) : 1 - (p - t) / Math.max(hi - t, 1e-9);
  };

  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const p = i / 255;
    const [r, g, b] = rgbAt(p);
    lut[i * 4] = r * 255; lut[i * 4 + 1] = g * 255; lut[i * 4 + 2] = b * 255;
    lut[i * 4 + 3] = Math.round(alphaAt(p) * 255);
  }
  return lut;
}

/** Layer colours and opacities, exactly the desktop module's. */
export const NIH_COLOR: [number, number, number] = [1.00, 0.95, 0.55];   // pale yellow
export const PRED_COLOR: [number, number, number] = [0.78, 0.39, 0.90];  // purple
export const NIH_FILL_2D = 0.15;
export const NIH_OUTLINE_2D = 1.0;
export const PRED_FILL_2D = 0.35;
export const SURFACE_3D_OPACITY = 0.33;
export const PROB_FG_OPACITY = 0.55;
