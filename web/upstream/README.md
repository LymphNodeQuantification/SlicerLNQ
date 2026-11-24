# Proposed changes to SlicerLive

LNQ consumes SlicerLive as a resource; anything LNQ-specific stays in this repo. Only
*generically* useful changes belong upstream.

Patches rather than commits in the SlicerLive clone, on purpose: `SlicerLive/CLAUDE.md`
warns that several Claude sessions and Steve often work that tree at once (HEAD moved from
`a78adff` to `0a1007b` while this was being written), and that a wholesale rewrite there has
already destroyed another session's committed work.

## Nothing here is currently recommended.

Both candidates were investigated and both turned out not to be needed. Kept as a record so
they are not re-proposed.

### Withdrawn — `RGBAVolumeField` in-place texture swap

Originally proposed because re-baking a segmentation forced a new field plus a full
`SceneRenderer.build()`. **Already fixed upstream**: `setTexture(tex, destroyPrev)` and a
`texture` getter landed between `a78adff` and `0a1007b`. LNQ uses that API now.

### Withdrawn — `0001-nrrd-typed-array-buffer-generic.patch`

`deno check render/nrrd.ts` fails on `main`:

    TS2345: Argument of type 'Uint8Array<ArrayBufferLike>' is not assignable to
            parameter of type 'BodyInit | null | undefined'.

Since TypeScript 5.7 typed arrays are generic over their backing buffer, and bare
`Uint8Array` means `Uint8Array<ArrayBufferLike>` — which `BodyInit`/`BufferSource` reject,
because `ArrayBufferLike` admits `SharedArrayBuffer`.

**This is a known and deliberately accepted condition upstream, not a bug.**
`.github/workflows/test.yml:21` says so directly:

    # GPU-facing modules trip TS lib strictness under deno check (BufferSource);
    # the model/protocol files are checked

CI is green because it type-checks only the model/protocol entry points and excludes the
GPU-facing ones. Patching `nrrd.ts` alone would fix a file nobody checks while leaving the
policy unchanged — so the patch is **not** recommended, and is retained only as a worked
example of the fix pattern (narrow at the source: `buf.subarray(end) as Uint8Array<ArrayBuffer>`,
zero-copy, no runtime change; it does typecheck and lint clean, and was verified against real
LNQ volumes).

**Real scope, if bringing GPU-facing modules under `deno check` is ever wanted** — 26 sites,
measured at `0a1007b`:

| file | TS2345 |
|---|---|
| `render/scene-renderer.ts` | 13 |
| `render/bake.ts` | 5 |
| `render/slice-renderer.ts` | 4 |
| `render/scene-volume.ts` | 2 |
| `render/nrrd.ts` | 1 |
| `render/textures.ts` | 1 |

That is a mechanical but repo-wide change and a policy decision for SlicerLive, not
something LNQ should drive. LNQ runs its own bundles with `--no-check` against these modules
and type-checks its own files, which are clean.
