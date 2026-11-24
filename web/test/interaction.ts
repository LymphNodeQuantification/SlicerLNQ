/**
 * Do the mouse controls actually respond?
 *
 * Screenshots cannot catch a dead control surface -- the page renders perfectly while
 * swallowing every event (which is exactly what happened when the slice/camera controls
 * were attached to the WebGPU canvas underneath the crosshair overlay). So this drives real
 * CDP input at the page and asserts the view state moved.
 *
 *   deno run -A --no-check web/test/interaction.ts <review-url>
 */
const url = Deno.args[0];
if (!url) { console.error("usage: interaction.ts <review-url>"); Deno.exit(2); }

const targets = await (await fetch("http://localhost:9222/json/list")).json();
const page = targets.find((t: { type: string }) => t.type === "page");
if (!page) { console.error("no page target on :9222"); Deno.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pend = new Map<number, (v: unknown) => void>();
// deno-lint-ignore no-explicit-any
const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => {
  const m = ++id;
  ws.send(JSON.stringify({ id: m, method, params }));
  return new Promise((r) => pend.set(m, r));
};
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)!(m.result); pend.delete(m.id); }
};
await new Promise((r) => ws.onopen = r);

const evalJs = async (expr: string) => {
  const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
  return r.result?.value;
};
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

await send("Page.navigate", { url });
// Wait for the app to publish its seam (a full-res CT takes a few seconds to load).
let ready = false;
for (let i = 0; i < 60; i++) {
  if (await evalJs("!!globalThis.__lnq")) { ready = true; break; }
  await sleep(1000);
}
if (!ready) { console.error("FAIL: page never initialised (__lnq absent)"); Deno.exit(1); }

/** Centre of a cell's overlay canvas, in CSS px. */
const centreOf = async (id: string) =>
  await evalJs(`(() => { const r = document.getElementById(${JSON.stringify(id)}).getBoundingClientRect();
    return { x: Math.round(r.left + r.width/2), y: Math.round(r.top + r.height/2) }; })()`);

const drag = async (id: string, dx: number, dy: number, mods = 0, button = "left") => {
  const c = await centreOf(id);
  const btn = button === "left" ? 1 : button === "middle" ? 4 : 2;
  await send("Input.dispatchMouseEvent", { type: "mousePressed", x: c.x, y: c.y, button, buttons: btn, clickCount: 1, modifiers: mods });
  for (let i = 1; i <= 5; i++) {
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: c.x + (dx*i/5)|0, y: c.y + (dy*i/5)|0, button, buttons: btn, modifiers: mods });
  }
  await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: c.x + dx, y: c.y + dy, button, buttons: 0, modifiers: mods });
  await sleep(250);
};
const wheel = async (id: string, dy: number, mods = 0) => {
  const c = await centreOf(id);
  await send("Input.dispatchMouseEvent", { type: "mouseWheel", x: c.x, y: c.y, deltaX: 0, deltaY: dy, modifiers: mods });
  await sleep(250);
};
const hover = async (id: string, dx: number, dy: number, mods = 0) => {
  const c = await centreOf(id);
  await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: c.x + dx, y: c.y + dy, buttons: 0, modifiers: mods });
  await sleep(250);
};

const SHIFT = 8;   // CDP modifier bits: alt=1, ctrl=2, meta=4, shift=8
const CTRL = 2;

let fails = 0;
const check = async (name: string, act: () => Promise<void>, probe: string) => {
  const before = JSON.stringify(await evalJs(probe));
  await act();
  const after = JSON.stringify(await evalJs(probe));
  const moved = before !== after;
  console.log(`  ${moved ? "ok  " : "FAIL"} ${name}`);
  if (!moved) { console.log(`       unchanged: ${before}`); fails++; }
};

console.log("slice views");
await check("wheel steps the slice", () => wheel("o-axial", 120), "__lnq.offsets()");
await check("ctrl+wheel zooms", () => wheel("o-axial", -120, CTRL), "__lnq.viewState().axial.zoom");
await check("shift+left-drag pans", () => drag("o-axial", 60, 40, SHIFT), "__lnq.viewState().axial");
await check("middle-drag pans", () => drag("o-coronal", 50, 30, 0, "middle"), "__lnq.viewState().coronal");
await check("right-drag zooms", () => drag("o-sagittal", 0, 60, 0, "right"), "__lnq.viewState().sagittal.zoom");
await check("left-drag scrolls", () => drag("o-coronal", 0, 40), "__lnq.offsets()");

console.log("3d view");
await check("left-drag rotates", () => drag("o-threeD", 70, 20), "__lnq.camera().position");
await check("shift+left-drag pans", () => drag("o-threeD", 40, 40, SHIFT), "__lnq.camera().focalPoint");
await check("wheel zooms", () => wheel("o-threeD", -120), "__lnq.camera().position");

console.log("crosshair");
await check("shift+hover on a slice sets it", () => hover("o-axial", 25, -15, SHIFT), "__lnq.crosshair()");
// The 3D path is different code: a GPU pick, not an inverse slice transform. The pick only
// reports a hit where accumulated opacity crosses 50%, and the 3D layers are deliberately
// semi-transparent (0.33), so most of the viewport is a legitimate miss. Ask the renderer
// where a hit actually is before aiming -- hovering at a fixed point (the centre) tests
// nothing but luck, which is how this check previously produced a false failure.
{
  const hit = await evalJs(`(async () => {
    const sc = globalThis.__lnqScene; if (!sc) return null;
    for (let v = 0.25; v <= 0.75; v += 0.1) {
      for (let u = 0.25; u <= 0.75; u += 0.1) {
        if (await sc.pick(u, v)) return { u, v };
      }
    }
    return null;
  })()`);
  if (!hit) {
    console.log("  skip shift+hover in 3d picks (no pickable geometry in view)");
  } else {
    const r = await evalJs(`(() => { const b = document.getElementById("o-threeD").getBoundingClientRect();
      return { w: b.width, h: b.height }; })()`);
    const dx = Math.round((hit.u - 0.5) * r.w), dy = Math.round((hit.v - 0.5) * r.h);
    // Clear it first, so "unchanged" cannot be satisfied by a stale value from the slice hover.
    await evalJs(`globalThis.dispatchEvent(new KeyboardEvent("keyup", { key: "Shift" }))`);
    await check(`shift+hover in 3d picks (u=${hit.u.toFixed(2)}, v=${hit.v.toFixed(2)})`,
      () => hover("o-threeD", dx, dy, SHIFT), "__lnq.crosshair()");
  }
}
await check("slice shift+hover jumps the other views", () => hover("o-coronal", -20, 30, SHIFT), "__lnq.offsets()");

ws.close();
console.log(fails ? `\n${fails} control(s) NOT responding` : "\nall mouse controls respond");
Deno.exit(fails ? 1 : 0);
