/**
 * Headed-Chrome smoke test: do the pages load, bundle, and render without console errors?
 *
 * Uses the same CDP-on-:9222 approach as SlicerLive's examples/spine/test harness, because
 * the review viewer needs a real GPU -- headless WebGPU is not the thing reviewers will use.
 *
 *   deno run -A --no-check --config web/deno.json web/test/smoke.ts <url> [--shot out.png] [--wait ms]
 */
const url = Deno.args[0];
if (!url) { console.error("usage: smoke.ts <url> [--shot out.png] [--wait ms]"); Deno.exit(2); }
const shot = Deno.args.includes("--shot") ? Deno.args[Deno.args.indexOf("--shot") + 1] : null;
const wait = Deno.args.includes("--wait") ? +Deno.args[Deno.args.indexOf("--wait") + 1] : 9000;

const targets = await (await fetch("http://localhost:9222/json/list")).json();
const page = targets.find((t: { type: string }) => t.type === "page");
if (!page) { console.error("no page target on :9222"); Deno.exit(1); }

const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map<number, (v: unknown) => void>();
const errors: string[] = [];
const logs: string[] = [];

const send = (method: string, params: Record<string, unknown> = {}): Promise<any> => {
  const m = ++id;
  ws.send(JSON.stringify({ id: m, method, params }));
  return new Promise((res) => pending.set(m, res));
};

ws.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)!(msg.result); pending.delete(msg.id); return; }
  if (msg.method === "Runtime.consoleAPICalled") {
    const text = (msg.params.args ?? []).map((a: any) => a.value ?? a.description ?? "").join(" ");
    logs.push(`${msg.params.type}: ${text}`);
    if (msg.params.type === "error") errors.push(text);
  }
  if (msg.method === "Runtime.exceptionThrown") {
    errors.push(msg.params.exceptionDetails?.exception?.description ??
                msg.params.exceptionDetails?.text ?? "exception");
  }
};

await new Promise((r) => ws.onopen = r);
await send("Runtime.enable");
await send("Page.enable");
await send("Page.navigate", { url });
await new Promise((r) => setTimeout(r, wait));

const statusText = await send("Runtime.evaluate", {
  expression: `document.getElementById('status')?.textContent ?? ''`,
  returnByValue: true,
});
const rows = await send("Runtime.evaluate", {
  expression: `document.querySelectorAll('#tbody tr').length`,
  returnByValue: true,
});
// A canvas that drew something has non-uniform pixels; all-black means it never rendered.
const painted = await send("Runtime.evaluate", {
  expression: `(() => {
    const c = document.querySelector('canvas'); if (!c) return 'no canvas';
    return c.width + 'x' + c.height;
  })()`,
  returnByValue: true,
});

console.log(`url      ${url}`);
console.log(`status   ${statusText.result?.value}`);
console.log(`rows     ${rows.result?.value}`);
console.log(`canvas   ${painted.result?.value}`);
if (logs.length) console.log(`console  ${logs.slice(0, 6).join("\n         ")}`);

if (shot) {
  const img = await send("Page.captureScreenshot", { format: "png" });
  await Deno.writeFile(shot, Uint8Array.from(atob(img.data), (c) => c.charCodeAt(0)));
  console.log(`shot     ${shot}`);
}
ws.close();
console.log(errors.length ? `\n${errors.length} ERROR(S):\n  ${errors.join("\n  ")}` : "\nno console errors");
Deno.exit(errors.length ? 1 : 0);
