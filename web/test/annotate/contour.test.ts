/**
 * maskLoops (annotate/contour.ts): closed loops along voxel edges.
 *
 *   deno test -A web/test/annotate/contour.test.ts
 */
import { assert, assertEquals } from "jsr:@std/assert@1";
import { maskLoops } from "../../annotate/contour.ts";

const grid = (rows: string[]) => {
  const h = rows.length, w = rows[0].length, m = new Uint8Array(w * h);
  rows.forEach((r, y) => [...r].forEach((c, x) => { m[y * w + x] = c === "#" ? 1 : 0; }));
  return { m, w, h };
};
/** Signed area of a loop (shoelace): positive = counter-clockwise in a y-up frame. */
const area = (p: number[]) => {
  let s = 0;
  for (let i = 0; i < p.length; i += 2) { const j = (i + 2) % p.length; s += p[i] * p[j + 1] - p[j] * p[i + 1]; }
  return s / 2;
};

Deno.test("one voxel: a 4-corner square", () => {
  const { m, w, h } = grid(["#"]);
  const loops = maskLoops(m, w, h);
  assertEquals(loops.length, 1);
  assertEquals(loops[0].length, 8);
  assertEquals(Math.abs(area(loops[0])), 1);
});

Deno.test("rectangle collapses to its 4 corners", () => {
  const { m, w, h } = grid(["....", ".###", ".###", "...."]);
  const loops = maskLoops(m, w, h);
  assertEquals(loops.length, 1);
  assertEquals(loops[0].length / 2, 4);
  assertEquals(Math.abs(area(loops[0])), 6);
});

Deno.test("a hole gives an inner loop of opposite orientation; total area = filled cells", () => {
  const { m, w, h } = grid(["#####", "#...#", "#.#.#", "#...#", "#####"]);
  const loops = maskLoops(m, w, h);
  assertEquals(loops.length, 3);                    // outer, the hole, the island in it
  const filled = [...m].reduce((a, b) => a + b, 0);
  assertEquals(loops.reduce((s, l) => s + area(l), 0), filled);
});

Deno.test("cells touching only at a corner still give closed loops covering every edge", () => {
  const { m, w, h } = grid(["#.", ".#"]);
  const loops = maskLoops(m, w, h);
  const corners = loops.reduce((s, l) => s + l.length / 2, 0);
  assertEquals(loops.reduce((s, l) => s + area(l), 0), 2);
  assert(corners >= 8);
});

Deno.test("random masks: signed areas sum to the filled count", () => {
  let seed = 7;
  const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
  for (let t = 0; t < 50; t++) {
    const w = 3 + Math.floor(rnd() * 20), h = 3 + Math.floor(rnd() * 20), m = new Uint8Array(w * h);
    for (let i = 0; i < m.length; i++) m[i] = rnd() < 0.45 ? 1 : 0;
    const loops = maskLoops(m, w, h);
    assertEquals(loops.reduce((s, l) => s + area(l), 0), m.reduce((a, b) => a + b, 0), `trial ${t}`);
  }
});
