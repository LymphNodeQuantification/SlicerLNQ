/**
 * Who is signed in, and how to keep working when the sign-in expires.
 *
 * Production: Caddy sends every request under /annotate/ (and /annotate-dev/) through lnq-auth
 * (`forward_auth`). `/auth/me?for=<this page>` says who the user is and whether they may write
 * in this app. The dev server (web/serve.ts) answers the same endpoint for its fixed dev user.
 *
 * `authFetch` is `fetch` that survives an expired session. On a 401 it shows a modal ("your work
 * in this tab is safe"), the user signs in again in a popup, and the SAME request is retried, so a
 * save that hit the expiry simply continues. Everything the annotator did stays in memory
 * meanwhile. Concurrent 401s share one sign-in.
 */
export interface Me {
  user: string;
  name: string;
  email?: string;
  roles: string[];
  canWrite: boolean;
  devServer: boolean;
}

const AUTH = "/auth";

export async function whoAmI(): Promise<Me> {
  const r = await fetch(`${AUTH}/me?for=${encodeURIComponent(location.pathname)}`, { cache: "no-store" });
  if (r.status === 401) {
    // not signed in at all: a top-level sign-in brings the user back to this page
    location.href = `${AUTH}/login?next=${encodeURIComponent(location.pathname + location.search)}`;
    await new Promise(() => {});          // the page is going away
  }
  if (!r.ok) throw new Error(`sign-in check failed: HTTP ${r.status}`);
  const j = await r.json() as { user: string; name?: string; email?: string; roles?: string[];
    app?: { can_write?: boolean }; dev_server?: boolean };
  return { user: j.user, name: j.name ?? j.user, email: j.email, roles: j.roles ?? [],
    canWrite: !!j.app?.can_write, devServer: !!j.dev_server };
}

let pending: Promise<void> | null = null;
/** Re-authentications so far (test seam). */
export const authStats = { reauths: 0 };

/** Show the "sign in again" modal and resolve once /auth/me answers 200 again. */
export function reauthenticate(): Promise<void> {
  if (pending) return pending;
  pending = new Promise<void>((resolve) => {
    authStats.reauths++;
    const ov = document.createElement("div");
    ov.id = "reauth";
    ov.setAttribute("role", "dialog");
    ov.style.cssText = "position:fixed;inset:0;z-index:1000;background:rgba(8,10,14,.72);display:flex;align-items:center;justify-content:center";
    ov.innerHTML = `<div style="background:#1e2129;border:1px solid #4a5468;border-radius:10px;padding:22px 26px;max-width:420px;
        font:14px/1.5 system-ui,sans-serif;color:#e6e6e6;box-shadow:0 10px 40px rgba(0,0,0,.5)">
      <h2 style="margin:0 0 8px;font-size:17px">Your sign-in has expired</h2>
      <p style="margin:0 0 14px">Your work in this tab is safe. Sign in again and it will carry on
        where it stopped (an interrupted save finishes by itself).</p>
      <button id="reauth-go" style="font:inherit;padding:7px 16px;border-radius:6px;border:1px solid #6a8fd0;background:#2f4f86;color:#fff;cursor:pointer">
        Sign in again</button>
      <span id="reauth-msg" style="margin-left:10px;color:#9aa"></span></div>`;
    document.body.appendChild(ov);
    const msg = ov.querySelector("#reauth-msg") as HTMLElement;
    let poll = 0;
    const done = () => {
      clearInterval(poll);
      globalThis.removeEventListener("message", onMsg);
      ov.remove();
      pending = null;
      resolve();
    };
    const check = async () => {
      try {
        const r = await fetch(`${AUTH}/me?for=${encodeURIComponent(location.pathname)}`, { cache: "no-store" });
        if (r.ok) done();
      } catch { /* offline: keep waiting */ }
    };
    const onMsg = (e: MessageEvent) => {
      if (e.origin === location.origin && (e.data as { lnqAuth?: string })?.lnqAuth === "ok") check();
    };
    globalThis.addEventListener("message", onMsg);
    (ov.querySelector("#reauth-go") as HTMLButtonElement).onclick = () => {
      const w = globalThis.open(`${AUTH}/login?popup=1&next=${encodeURIComponent(AUTH + "/")}`, "lnq-signin", "width=520,height=680");
      msg.textContent = w ? "waiting for the sign-in window…" : "allow pop-ups for this site, then press again";
      clearInterval(poll);
      poll = setInterval(check, 2000);
    };
  });
  return pending;
}

/** fetch() that, on 401, waits for the user to sign in again and retries the same request. */
export async function authFetch(input: string, init?: RequestInit): Promise<Response> {
  for (let tries = 0; ; tries++) {
    const r = await fetch(input, init);
    // a 401 that survives a fresh sign-in is not an expiry; hand it back instead of looping
    if (r.status !== 401 || tries >= 2) return r;
    await reauthenticate();
  }
}
