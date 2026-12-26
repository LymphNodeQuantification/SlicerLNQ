/**
 * Chronicle writes for LNQ Annotate.
 *
 * The browser talks to `couch/...` RELATIVE to the page, which the server maps onto ONE database:
 * the dev server (web/serve.ts) pins it to `lnq-dev` and refuses production; in production Caddy
 * serves /annotate/couch/ -> lnq and /annotate-dev/couch/ -> lnq-dev behind lnq-auth, with the
 * signed-in user's own CouchDB identity (created_by must equal it; the validator checks).
 *
 * Signed-in annotators may only CREATE documents, so a Blob is written in ONE request together
 * with its bytes (multipart/related), never as a doc followed by an attachment update.
 *
 * Every saved artefact is a content-addressed Blob (blob:<sha256>, attachment holds the bytes);
 * each anatomy's state is an immutable Annotation whose id is deterministic,
 *   annotation:lnqweb.<project8>.<case>.v<NNN>
 * so a concurrent second save of the same version gets 409 instead of forking the chain.
 */
import { authFetch } from "./auth.ts";

export interface AnnotateConfig {
  db: string;
  dev: boolean;
  user: string;          // set from the sign-in (whoAmI), not trusted from config.json
  projects: Record<string, { project_id: string; predecessor: string; protocol_id: string; model: string; bit: number }>;
  cases: string[];
  payloadBase: string;
  appVersion: string;
  /** Readers with projects of their own (e.g. Steve's non-expert NIH reader study): a signed-in user
   *  listed here saves into these projects, never into the main round's `projects`. */
  readers?: Record<string, { label: string; projects: AnnotateConfig["projects"] }>;
  /** Set by applyReader: what the page is showing, for the header. */
  study?: string;
  /** Set by applyReader for ?review=<reader>: whose reads this page is checking. */
  reviewOf?: string;
}

/** The query suffix that keeps a page in the same round / check mode on its links ("&round=..."). */
export function keepQuery(q: URLSearchParams): string {
  return ["round", "review"].filter((k) => q.get(k)).map((k) => `&${k}=${encodeURIComponent(q.get(k)!)}`).join("");
}

/** Point the page at the signed-in user's own reader-study projects, if the config lists any for
 *  them. `?round=main` shows the main round's projects instead, VIEW ONLY: a reader study never
 *  writes into another reader's chains. Returns whether this page may save.
 *
 *  `?review=<reader>` (2026-12-26): CHECK that reader's reads. The page shows the reader's
 *  projects, and a save is the next version of the reader's chain, by the checker: every decision
 *  keeps its author, an agreement is recorded with it, and an override keeps the original in the
 *  decision's history. The reader's own versions are never changed. */
export function applyReader(cfg: AnnotateConfig, user: string, canWrite: boolean, q: URLSearchParams): boolean {
  const of = q.get("review");
  if (of && of !== user) {
    const rr = cfg.readers?.[of];
    if (!rr) { cfg.study = `no reader "${of}" in this config · view only`; return false; }
    cfg.projects = rr.projects;
    cfg.reviewOf = of;
    cfg.study = `checking ${of}'s reads (${rr.label})`;
    return canWrite;
  }
  const r = cfg.readers?.[user];
  if (!r) return canWrite;
  if (q.get("round") === "main") { cfg.study = "main round · view only"; return false; }
  cfg.projects = r.projects;
  cfg.study = r.label;
  return canWrite;
}

const enc = encodeURIComponent;

async function couch(method: string, path: string, body?: BodyInit | null, type = "application/json") {
  const r = await authFetch(`couch/${path}`, { method, body, headers: body ? { "content-type": type } : {} });
  let j: Record<string, unknown> = {};
  try { j = await r.json(); } catch { /* attachment GETs etc. */ }
  return { status: r.status, json: j };
}

export async function getDoc(id: string) {
  const r = await couch("GET", enc(id));
  return r.status === 200 ? r.json : null;
}

/** A stored Blob: its id, and the name its bytes are attached under. */
export interface BlobRef { id: string; attachment: string }

/** Store bytes as blob:<sha256> with its attachment, in one write. Idempotent: the id is the content
 *  hash, so a second save of the same bytes finds it already there (409) -- possibly attached under
 *  ANOTHER name, when another case wrote the same bytes (an anatomy's markups with no points is the
 *  same file in every case). The bytes are the same either way, so that blob is used, and the
 *  caller records the attachment name it really has (BlobRef.attachment). */
export async function putBlob(cfg: AnnotateConfig, sha: string, bytes: Uint8Array, name: string, mime: string): Promise<BlobRef> {
  const id = `blob:${sha}`;
  const doc = {
    _id: id, type: "Blob", name, version: 1, predecessor: null,
    created_at: new Date().toISOString(), created_by: cfg.user,
    sha256: sha, size: bytes.length, mime_type: mime,
    locations: [{ kind: "https", value: `https://lnq-chronicle.isomics.dev/${cfg.db}/${enc(id)}/${enc(name)}` }],
    _attachments: { [name]: { follows: true, content_type: mime, length: bytes.length } },
  };
  const boundary = "lnqblob" + crypto.randomUUID().replaceAll("-", "");
  const te = new TextEncoder();
  const head = te.encode(`--${boundary}\r\nContent-Type: application/json\r\n\r\n${JSON.stringify(doc)}\r\n--${boundary}\r\n\r\n`);
  const tail = te.encode(`\r\n--${boundary}--`);
  const body = new Uint8Array(head.length + bytes.length + tail.length);
  body.set(head); body.set(bytes, head.length); body.set(tail, head.length + bytes.length);
  const r = await couch("PUT", enc(id), body as BodyInit, `multipart/related;boundary="${boundary}"`);
  if (r.status === 201 || r.status === 202) return { id, attachment: name };
  if (r.status === 409) {
    const have = await getDoc(id) as { _attachments?: Record<string, unknown> } | null;
    const atts = Object.keys(have?._attachments ?? {});
    if (atts.includes(name)) return { id, attachment: name };    // already stored, same name
    if (atts.length) return { id, attachment: atts[0] };          // the same bytes, stored for another case
    throw new Error(`blob ${name}: ${id} exists without its attachment`);
  }
  throw new Error(`blob ${name}: HTTP ${r.status} ${JSON.stringify(r.json)}`);
}

/** The latest web Annotation for (project, case), or null. */
export async function headAnnotation(projectId: string, caseId: string) {
  const prefix = `annotation:lnqweb.${projectId.slice(8, 16)}.${caseId}.v`;
  const q = `_all_docs?include_docs=true&startkey=${enc(JSON.stringify(prefix))}&endkey=${enc(JSON.stringify(prefix + "￰"))}`;
  const r = await couch("GET", q);
  const rows = (r.json.rows as { doc: Record<string, unknown> }[] | undefined) ?? [];
  let best: Record<string, unknown> | null = null;
  for (const row of rows) if (!best || (row.doc.version as number) > (best.version as number)) best = row.doc;
  return best;
}

export async function putAnnotation(doc: Record<string, unknown>) {
  const r = await couch("PUT", enc(doc._id as string), JSON.stringify(doc));
  if (r.status !== 201 && r.status !== 202) throw new Error(`annotation: HTTP ${r.status} ${JSON.stringify(r.json)}`);
  return r.json;
}

export async function allWebAnnotations(): Promise<Record<string, unknown>[]> {
  const prefix = "annotation:lnqweb.";
  const q = `_all_docs?include_docs=true&startkey=${enc(JSON.stringify(prefix))}&endkey=${enc(JSON.stringify(prefix + "￰"))}`;
  const r = await couch("GET", q);
  return ((r.json.rows as { doc: Record<string, unknown> }[] | undefined) ?? []).map((x) => x.doc);
}
