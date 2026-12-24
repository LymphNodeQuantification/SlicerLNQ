/**
 * Outlines of a 2D binary mask as closed loops along voxel edges, for the marching-ants contour
 * of a node's adjusted extent (a dash pattern has to run along ONE path per loop; separate
 * per-edge segments would restart the dashes at every voxel edge and nothing would "march").
 *
 * The mask is w x h, row-major (x fastest), cell (x, y) covering [x, x+1] x [y, y+1] in corner
 * coordinates. Every edge between an inside and an outside cell (the grid border counts as
 * outside) is directed with the inside on its left; edges are chained into loops at their
 * corners, and straight runs collapse to their two ends. Loops come back as flat [x0, y0, x1, y1,
 * ...] corner coordinates (the closing edge is implied). DOM-free.
 */
export function maskLoops(mask: Uint8Array, w: number, h: number): number[][] {
  const W = w + 1;
  const key = (x: number, y: number) => y * W + x;
  // outgoing edges per start corner: a corner has at most two (where cells touch diagonally)
  const out = new Map<number, number[]>();
  const add = (x0: number, y0: number, x1: number, y1: number) => {
    const k = key(x0, y0), e = out.get(k);
    if (e) e.push(key(x1, y1)); else out.set(k, [key(x1, y1)]);
  };
  const at = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && mask[y * w + x] !== 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!mask[y * w + x]) continue;
    if (!at(x, y - 1)) add(x, y, x + 1, y);
    if (!at(x + 1, y)) add(x + 1, y, x + 1, y + 1);
    if (!at(x, y + 1)) add(x + 1, y + 1, x, y + 1);
    if (!at(x - 1, y)) add(x, y + 1, x, y);
  }
  const loops: number[][] = [];
  for (const [start, ends] of out) {
    while (ends.length) {
      const pts: number[] = [];
      let cur = start, next = ends.pop()!;
      pts.push(cur % W, Math.floor(cur / W));
      for (let guard = 0; guard < 4 * (w + 1) * (h + 1); guard++) {
        pts.push(next % W, Math.floor(next / W));
        cur = next;
        if (cur === start) break;
        const nx = out.get(cur);
        if (!nx || !nx.length) break;
        next = nx.pop()!;
      }
      // drop the repeated start and the corners in the middle of straight runs
      if (pts.length >= 4 && pts[pts.length - 2] === pts[0] && pts[pts.length - 1] === pts[1]) pts.length -= 2;
      loops.push(simplify(pts));
    }
  }
  return loops;
}

/** Remove the vertices of a closed loop where the direction does not change. */
function simplify(p: number[]): number[] {
  const n = p.length / 2;
  if (n < 3) return p;
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = (i + n - 1) % n, c = (i + 1) % n;
    const dx0 = p[2 * i] - p[2 * a], dy0 = p[2 * i + 1] - p[2 * a + 1];
    const dx1 = p[2 * c] - p[2 * i], dy1 = p[2 * c + 1] - p[2 * i + 1];
    if (dx0 * dy1 - dy0 * dx1 !== 0) out.push(p[2 * i], p[2 * i + 1]);
  }
  return out;
}
