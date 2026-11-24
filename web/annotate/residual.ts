/**
 * Sparse residual store: per model, the voxels whose probability code is non-zero
 * (p >= the payload's storage floor, 1e-6), as a sorted Uint32 index array plus Uint16 codes.
 *
 * A dense uint16 volume per model would be 350 MB x 4; the sparse form is ~6 bytes per stored
 * voxel (typically 50k-1M voxels; 11M for the worst FP-heavy model in the demo set). Lookups are
 * binary searches; region growing first pulls a dense ROI box out row by row.
 *
 * LNQ-local by design (plan: residual tools stay in LNQ for now).
 */
export class SparseCodes {
  constructor(readonly idx: Uint32Array, readonly code: Uint16Array) {}
  get n() { return this.idx.length; }

  /** First position whose index is >= i (searches only i's row once indexRows() has run). */
  lowerBound(i: number): number {
    if (this.rowStart) {
      const row = Math.floor(i / this.dx);
      if (row + 1 >= this.rowStart.length) return this.idx.length;
      let lo = this.rowStart[row], hi = this.rowStart[row + 1];
      while (lo < hi) { const mid = (lo + hi) >>> 1; if (this.idx[mid] < i) lo = mid + 1; else hi = mid; }
      return lo;
    }
    let lo = 0, hi = this.idx.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (this.idx[mid] < i) lo = mid + 1; else hi = mid;
    }
    return lo;
  }

  get(i: number): number {
    if (this.rowStart) {
      // per-row index: search only this (y,z) row's entries
      const row = Math.floor(i / this.dx);
      let lo = this.rowStart[row], hi = this.rowStart[row + 1];
      while (lo < hi) { const mid = (lo + hi) >>> 1; if (this.idx[mid] < i) lo = mid + 1; else hi = mid; }
      return lo < this.rowStart[row + 1] && this.idx[lo] === i ? this.code[lo] : 0;
    }
    const p = this.lowerBound(i);
    return p < this.idx.length && this.idx[p] === i ? this.code[p] : 0;
  }

  /** Build the per-row start table (rows = dy*dz, row length dx): lookups become a search within
   *  one row instead of over all entries — what makes whole-scan region growing interactive. */
  rowStart: Uint32Array | null = null;
  private dx = 1;
  indexRows(dims: [number, number, number]) {
    const [dx, dy, dz] = dims;
    const rows = dy * dz;
    const rs = new Uint32Array(rows + 1);
    let p = 0;
    for (let r = 0; r <= rows; r++) {
      const start = r * dx;
      while (p < this.idx.length && this.idx[p] < start) p++;
      rs[r] = p;
    }
    rs[rows] = this.idx.length;
    this.rowStart = rs;
    this.dx = dx;
  }

  /** Build from a dense code volume (two passes, no intermediate growth). */
  static fromDense(dense: Uint16Array): SparseCodes {
    let n = 0;
    for (let i = 0; i < dense.length; i++) if (dense[i] !== 0) n++;
    const idx = new Uint32Array(n), code = new Uint16Array(n);
    let k = 0;
    for (let i = 0; i < dense.length; i++) {
      const c = dense[i];
      if (c !== 0) { idx[k] = i; code[k] = c; k++; }
    }
    return new SparseCodes(idx, code);
  }

  /** Copy this model's codes for the box [lo, hi] (inclusive, x,y,z) into `out` (box-local
   *  C-order, x fastest). Row by row: one binary search per (y,z) row of the box. */
  extractBox(dims: [number, number, number], lo: number[], hi: number[], out: Uint16Array) {
    const [dx, dy] = dims;
    const bx = hi[0] - lo[0] + 1, by = hi[1] - lo[1] + 1;
    out.fill(0);
    for (let z = lo[2]; z <= hi[2]; z++) {
      for (let y = lo[1]; y <= hi[1]; y++) {
        const rowStart = (z * dy + y) * dx + lo[0], rowEnd = rowStart + bx - 1;
        let p = this.lowerBound(rowStart);
        const base = ((z - lo[2]) * by + (y - lo[1])) * bx - lo[0];
        while (p < this.idx.length && this.idx[p] <= rowEnd) {
          out[base + (this.idx[p] - (z * dy + y) * dx)] = this.code[p];
          p++;
        }
      }
    }
  }
}
