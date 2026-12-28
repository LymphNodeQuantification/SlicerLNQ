/**
 * Saves that outlive the page (Steve, 2026-12-27): "saves should be going on in the background while
 * next is loading. Keep the feedback and add alert if save failed. Keep local copy in browser
 * storage in case server fails for some reason."
 *
 * A save is first BUILT in full from the case state (every blob's bytes, and each anatomy's
 * Annotation without the fields only the server's chain decides: _id, version, predecessor) and
 * written to IndexedDB. Only then is it uploaded: by the page itself (Save), or by the next case's
 * page while that one opens (Save & next), which no longer waits for the network.
 *
 *  - Jobs upload one at a time, oldest first, under a Web Lock, so two open tabs never send the
 *    same job twice and a case's versions stay in the order they were saved.
 *  - Each anatomy records its version once written, so a retry after a partial failure never
 *    writes it again; a version already on the server with this job's saved_at (the reply was
 *    lost) counts as written.
 *  - A job that fails stays pending and is retried on every page load (and by Retry).
 *  - The newest finished job of each case stays as that case's local copy. Opening a case with an
 *    unsent job sends it first; if the server cannot take it, the case opens from the local copy.
 *
 * Only the signed-in user's own jobs for this page's database are ever sent. Real case data stays
 * in this browser's storage, on this machine (nothing goes anywhere the save would not have).
 */
import { type AnnotateConfig, type BlobRef, headAnnotation, putAnnotation, putBlob } from "./chronicle.ts";
import { nrrdFromRuns, sha256Hex } from "./writers.ts";

/** A blob of a save: its bytes, or (a label) its .seg.nrrd header and mask as runs, made into bytes
 *  only when it is sent (so Save & next does not wait for gzip over the whole scan). */
export interface JobBlob {
  key: string;
  name: string;
  mime: string;
  bytes?: Uint8Array;
  nrrd?: { header: Uint8Array; n: number; runs: Int32Array };
}
/** A blob's bytes (made from its runs for a label). */
export async function blobBytes(b: JobBlob): Promise<Uint8Array> {
  if (b.bytes) return b.bytes;
  if (b.nrrd) return await nrrdFromRuns(b.nrrd.header, b.nrrd.n, b.nrrd.runs);
  throw new Error(`blob ${b.name}: no content`);
}
export interface JobAnatomy {
  anatomy: string;
  projectId: string;
  /** The Annotation without _id, name, version, predecessor, created_at and its blob refs. */
  doc: Record<string, unknown>;
  /** Keys (in `blobs`) of its label and its markups. */
  seg: string;
  mk: string;
  /** Set once written: "v3". */
  written?: string;
}
export interface SaveJob {
  id: string;
  db: string;
  caseId: string;
  user: string;
  /** When Save was pressed (ISO); also every Annotation's timing.saved_at. */
  createdAt: string;
  state: "pending" | "failed" | "done";
  tries: number;
  error?: string;
  doneAt?: string;
  blobs: JobBlob[];
  /** Keys of the blobs every anatomy refers to. */
  events: string;
  review: string;
  rejected: string | null;
  rejectedVoxels: number | null;
  anatomies: JobAnatomy[];
  /** To open the case from this copy when the server has not got it: notes, rulers, complete flags. */
  notes: string;
  rulers: unknown[];
  complete: Record<string, boolean>;
}

const DB = "lnq-annotate-outbox", STORE = "jobs";
let dbP: Promise<IDBDatabase> | null = null;

/** The database, opened once. Never holds up the page: an open that does not finish in 3 s (another
 *  tab deleting or upgrading it, storage stuck) counts as no storage. Another tab's delete or
 *  upgrade closes this connection rather than waiting on it. */
function openDb(): Promise<IDBDatabase> {
  if (!dbP) {
    dbP = new Promise<IDBDatabase>((res, rej) => {
      const timer = setTimeout(() => rej(new Error("IndexedDB did not open in 3 s")), 3000);
      const r = indexedDB.open(DB, 1);
      r.onupgradeneeded = () => r.result.createObjectStore(STORE, { keyPath: "id" });
      r.onsuccess = () => {
        clearTimeout(timer);
        const db = r.result;
        db.onversionchange = () => { db.close(); dbP = null; };
        res(db);
      };
      r.onerror = () => { clearTimeout(timer); rej(r.error ?? new Error("IndexedDB unavailable")); };
      r.onblocked = () => { clearTimeout(timer); rej(new Error("IndexedDB blocked")); };
    });
    dbP.catch(() => { dbP = null; });
  }
  return dbP;
}
function tx<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T> | void): Promise<T | undefined> {
  return openDb().then((db) => new Promise<T | undefined>((res, rej) => {
    const t = db.transaction(STORE, mode);
    const req = f(t.objectStore(STORE));
    t.oncomplete = () => res(req ? req.result : undefined);
    t.onerror = () => rej(t.error ?? new Error("IndexedDB write failed"));
    t.onabort = () => rej(t.error ?? new Error("IndexedDB write aborted (storage full?)"));
  }));
}

/** Can this browser keep jobs? (No: private windows with storage blocked, etc. Saves then upload
 *  straight away, as before.) */
export async function outboxAvailable(): Promise<boolean> {
  try { await openDb(); return true; } catch { return false; }
}
export const putJob = (j: SaveJob) => tx("readwrite", (s) => s.put(j)).then(() => {});
export const deleteJob = (id: string) => tx("readwrite", (s) => s.delete(id)).then(() => {});
export async function allJobs(): Promise<SaveJob[]> {
  return ((await tx<SaveJob[]>("readonly", (s) => s.getAll() as IDBRequest<SaveJob[]>)) ?? []).sort((a, b) => a.createdAt.localeCompare(b.createdAt));
}
/** This user's jobs for this database not yet on the server, oldest first (optionally one case's). */
export async function unsent(cfg: AnnotateConfig, caseId?: string): Promise<SaveJob[]> {
  return (await allJobs()).filter((j) => j.db === cfg.db && j.user === cfg.user && j.state !== "done" && (!caseId || j.caseId === caseId));
}
/** The newest job of a case (sent or not): its local copy. */
export async function localCopy(cfg: AnnotateConfig, caseId: string): Promise<SaveJob | null> {
  const js = (await allJobs()).filter((j) => j.db === cfg.db && j.user === cfg.user && j.caseId === caseId);
  return js.length ? js[js.length - 1] : null;
}

export const jobSteps = (j: SaveJob) => j.blobs.length + 2 * j.anatomies.length;

/** Upload one job (no lock, no bookkeeping in IndexedDB beyond what `persist` does). */
export async function uploadJob(cfg: AnnotateConfig, j: SaveJob, onStep?: (done: number, total: number) => void,
  persist?: (j: SaveJob) => Promise<void>): Promise<string[]> {
  const total = jobSteps(j);
  let done = j.anatomies.filter((a) => a.written).length * 2;
  const tick = () => onStep?.(++done, total);
  onStep?.(done, total);
  const refs = new Map<string, BlobRef>();
  const need = new Set<string>([j.events, j.review, ...(j.rejected ? [j.rejected] : []),
    ...j.anatomies.filter((a) => !a.written).flatMap((a) => [a.seg, a.mk])]);
  await Promise.all(j.blobs.map(async (b) => {
    if (need.has(b.key)) { const bytes = await blobBytes(b); refs.set(b.key, await putBlob(cfg, await sha256Hex(bytes), bytes, b.name, b.mime)); }
    tick();
  }));
  const ref = (k: string) => { const r = refs.get(k)!; return { blob_id: r.id, attachment: r.attachment }; };
  const results = await Promise.allSettled(j.anatomies.map(async (a) => {
    if (a.written) return;
    const head = await headAnnotation(a.projectId, j.caseId);
    tick();
    const savedAt = (a.doc.timing as { saved_at?: string } | undefined)?.saved_at;
    if (head && head.created_by === j.user && (head.timing as { saved_at?: string } | undefined)?.saved_at === savedAt) {
      a.written = `v${head.version}`;            // written before; the reply was lost
    } else {
      const v = ((head?.version as number) ?? 0) + 1;
      await putAnnotation({
        _id: `annotation:lnqweb.${a.projectId.slice(8, 16)}.${j.caseId}.v${String(v).padStart(3, "0")}`,
        type: "Annotation", name: `${j.caseId} ${a.anatomy} v${v}`, version: v, predecessor: head?._id ?? null,
        created_at: new Date().toISOString(),
        ...a.doc,
        // each ref names the attachment its blob really has (another case may have stored the same bytes first)
        seg_ref: ref(a.seg), markups_ref: ref(a.mk), events_ref: ref(j.events), review_ref: ref(j.review),
        rejected_ref: j.rejected ? { ...ref(j.rejected), voxels: j.rejectedVoxels } : null,
      });
      a.written = `v${v}`;
    }
    tick();
    await persist?.(j).catch(() => {});
  }));
  const failed = results.find((r): r is PromiseRejectedResult => r.status === "rejected");
  if (failed) throw failed.reason;
  return j.anatomies.map((a) => `${a.anatomy} ${a.written}`);
}

export interface DrainEvent {
  job: SaveJob;
  phase: "start" | "step" | "done" | "failed";
  done?: number;
  total?: number;
  saved?: string[];
  error?: string;
}

/** Send this user's unsent jobs (optionally one case's), oldest first, one at a time across tabs.
 *  A case whose job fails keeps its later jobs back (the chain's order). Returns the jobs that failed. */
export async function drain(cfg: AnnotateConfig, onEvent: (e: DrainEvent) => void, caseId?: string): Promise<SaveJob[]> {
  const run = async () => {
    const failedCases = new Set<string>(), failed: SaveJob[] = [];
    for (const j of await unsent(cfg, caseId)) {
      if (failedCases.has(j.caseId)) continue;
      onEvent({ job: j, phase: "start" });
      try {
        const saved = await uploadJob(cfg, j, (done, total) => onEvent({ job: j, phase: "step", done, total }), putJob);
        j.state = "done"; j.doneAt = new Date().toISOString(); j.error = undefined;
        await putJob(j);
        await keepNewestDone(j);
        onEvent({ job: j, phase: "done", saved });
      } catch (err) {
        j.state = "failed"; j.tries++; j.error = (err as Error).message ?? String(err);
        await putJob(j).catch(() => {});
        failedCases.add(j.caseId); failed.push(j);
        onEvent({ job: j, phase: "failed", error: j.error });
      }
    }
    return failed;
  };
  const locks = (navigator as Navigator & { locks?: { request: (n: string, f: () => Promise<SaveJob[]>) => Promise<SaveJob[]> } }).locks;
  return locks ? await locks.request(`lnq-outbox:${cfg.db}`, run) : await run();
}

/** A case keeps only its newest finished job (its local copy). */
async function keepNewestDone(j: SaveJob) {
  const older = (await allJobs()).filter((x) => x.db === j.db && x.user === j.user && x.caseId === j.caseId && x.state === "done" && x.id !== j.id &&
    x.createdAt < j.createdAt);
  for (const x of older) await deleteJob(x.id);
}
