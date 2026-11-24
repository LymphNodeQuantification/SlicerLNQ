// Draws the numbered callouts (label + arrow + target outline) over the user-guide screenshots.
// Where each control is comes from shots/targets.json, written by capture-shots.ts, so after the
// screenshots are re-captured the arrows still land on the right controls.
//
// Markup:
//   <figure class="shot" data-shot="case" [data-margin="l t r b"] [data-fs="17"]>
//     <img src="shots/case.webp" alt="…">
//     <ol class="callouts">
//       <li data-t="caseid flags" data-at="140,115" data-label="Case">…explained in the list…</li>
//       <li data-t="axial" data-at="120,250" data-label="Axial view" data-style="tag">…</li>
//     </ol>
//   </figure>
// data-t: target names (space-separated; one arrow to each). data-at: the label's centre, in the
// screenshot's CSS px (may lie in the margin). No data-label: a numbered badge only.
// data-style: "tag" = label only (no arrow, no outline), "nobox" = arrow without the target outline.
const NS = "http://www.w3.org/2000/svg";
const PINK = "#ff2d8a";

function el(name, attrs, parent) {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (parent) parent.appendChild(e);
  return e;
}

/** Where the segment from c towards p leaves the box (cx±hw, cy±hh). */
function exitBox(c, p, hw, hh) {
  const dx = p[0] - c[0], dy = p[1] - c[1];
  const t = Math.min(dx ? hw / Math.abs(dx) : Infinity, dy ? hh / Math.abs(dy) : Infinity);
  return t >= 1 ? c : [c[0] + dx * t, c[1] + dy * t];
}

function draw(fig, s) {
  const img = fig.querySelector("img");
  const [ml, mt, mr, mb] = (fig.dataset.margin || "0 0 0 0").split(/[ ,]+/).map(Number);
  const W = s.w + ml + mr, H = s.h + mt + mb;
  const fs = +(fig.dataset.fs || Math.max(14, Math.min(19, W / 80)));
  const svg = el("svg", { viewBox: `${-ml} ${-mt} ${W} ${H}`, role: "img", "aria-label": img.alt, class: "callout-svg" });
  const defs = el("defs", {}, svg);
  const mk = el("marker", { id: `ah-${s.file}`, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" }, defs);
  el("path", { d: "M0,0 L10,5 L0,10 z", fill: PINK }, mk);
  el("image", { href: img.currentSrc || img.src, x: 0, y: 0, width: s.w, height: s.h }, svg);
  el("rect", { x: 0.5, y: 0.5, width: s.w - 1, height: s.h - 1, fill: "none", stroke: "var(--line)", "stroke-width": 1 }, svg);
  const outlines = el("g", {}, svg), arrows = el("g", {}, svg), labels = el("g", {}, svg);
  fig.querySelector(".frame")?.appendChild(svg) ?? img.after(svg);
  img.hidden = true;

  fig.querySelectorAll("ol.callouts > li").forEach((li, i) => {
    const n = i + 1;
    const style = li.dataset.style || "";
    const targets = (li.dataset.t || "").split(/\s+/).filter(Boolean).map((k) => {
      const t = s.t[k];
      if (!t) console.warn(`${s.file}: no target ${k}`);
      else if (t.x > s.w || t.y > s.h || t.x + (t.w || 0) < 0 || t.y + (t.h || 0) < 0) { console.warn(`${s.file}: ${k} is outside the shot`); return null; }
      return t;
    }).filter(Boolean);
    const [lx, ly] = (li.dataset.at || "0,0").split(",").map(Number);
    const text = li.dataset.label || "";
    // the label: a numbered badge, plus text when there is any
    const g = el("g", { class: "callout" }, labels);
    const r = fs * 0.78;
    let hw = r, hh = r;
    if (text) {
      const tx = el("text", { x: 0, y: 0, "font-size": fs, "font-weight": 600, fill: "#fff", "dominant-baseline": "central" }, g);
      tx.textContent = text;
      const tw = tx.getComputedTextLength ? tx.getComputedTextLength() : text.length * fs * 0.55;
      const padX = fs * 0.5, w = r * 2 + fs * 0.35 + tw + padX * 2, h = fs * 1.75;
      hw = w / 2; hh = h / 2;
      g.insertBefore(el("rect", { x: lx - hw, y: ly - hh, width: w, height: h, rx: h / 2, fill: PINK, stroke: "#fff", "stroke-width": 1.5 }), tx);
      el("circle", { cx: lx - hw + padX * 0.6 + r, cy: ly, r: r * 0.92, fill: "#fff" }, g);
      const num = el("text", { x: lx - hw + padX * 0.6 + r, y: ly, "font-size": fs * 0.92, "font-weight": 800, fill: PINK,
        "text-anchor": "middle", "dominant-baseline": "central" }, g);
      num.textContent = n;
      tx.setAttribute("x", lx - hw + padX * 0.6 + r * 2 + fs * 0.35);
      tx.setAttribute("y", ly);
    } else {
      el("circle", { cx: lx, cy: ly, r, fill: PINK, stroke: "#fff", "stroke-width": 2 }, g);
      const num = el("text", { x: lx, y: ly, "font-size": fs * 0.95, "font-weight": 800, fill: "#fff", "text-anchor": "middle", "dominant-baseline": "central" }, g);
      num.textContent = n;
    }
    if (style === "tag") return;
    for (const t of targets) {
      const isPt = !("w" in t);
      const c = isPt ? [t.x, t.y] : [t.x + t.w / 2, t.y + t.h / 2];
      const pad = isPt ? fs * 0.65 : 3;
      if (!isPt && style !== "nobox") {
        el("rect", { x: t.x - pad, y: t.y - pad, width: t.w + 2 * pad, height: t.h + 2 * pad, rx: 5, fill: "none",
          stroke: PINK, "stroke-width": Math.max(2, fs / 7) }, outlines);
      } else if (isPt) {
        el("circle", { cx: t.x, cy: t.y, r: pad, fill: "none", stroke: PINK, "stroke-width": Math.max(2, fs / 7) }, outlines);
      }
      const from = exitBox([lx, ly], c, hw + 2, hh + 2);
      // a badge sitting on (or in) its target needs no arrow
      if (!isPt && Math.abs(from[0] - c[0]) <= t.w / 2 + pad + 2 && Math.abs(from[1] - c[1]) <= t.h / 2 + pad + 2) continue;
      const to = isPt
        ? (() => { const d = Math.hypot(c[0] - from[0], c[1] - from[1]) || 1; return [c[0] - (c[0] - from[0]) / d * (pad + 3), c[1] - (c[1] - from[1]) / d * (pad + 3)]; })()
        : exitBox(c, from, t.w / 2 + pad + 2, t.h / 2 + pad + 2);
      if (Math.hypot(to[0] - from[0], to[1] - from[1]) < 6) continue;
      const d = `M${from[0].toFixed(1)},${from[1].toFixed(1)} L${to[0].toFixed(1)},${to[1].toFixed(1)}`;
      el("path", { d, stroke: "rgba(0,0,0,.55)", "stroke-width": Math.max(4, fs / 3.2), fill: "none", "stroke-linecap": "round" }, arrows);
      el("path", { d, stroke: PINK, "stroke-width": Math.max(2.2, fs / 6.5), fill: "none", "marker-end": `url(#ah-${s.file})` }, arrows);
    }
  });
  if (!fig.style.getPropertyValue("--fig-w")) fig.style.setProperty("--fig-w", `${W}px`);
}

async function main() {
  const figs = [...document.querySelectorAll("figure.shot[data-shot]")];
  if (!figs.length) return;
  let data;
  try { data = await (await fetch("shots/targets.json", { cache: "no-cache" })).json(); }
  catch (e) { console.warn("callouts: no shots/targets.json", e); return; }
  for (const fig of figs) {
    const s = data.shots[fig.dataset.shot];
    if (!s) { console.warn(`callouts: no shot ${fig.dataset.shot}`); continue; }
    const img = fig.querySelector("img");
    const go = () => draw(fig, s);
    if (img.complete && img.naturalWidth) go(); else img.addEventListener("load", go, { once: true });
    if (img.loading === "lazy") img.loading = "eager";     // the SVG copy needs it loaded
  }
}
main();
