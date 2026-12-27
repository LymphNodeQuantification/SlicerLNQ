/**
 * The LNQ Annotate 3D view (v2): the CT volume-rendered as BONES ONLY (a threshold transfer
 * function, so contrast-filled vessels stay out of the way), with the current model's clusters in
 * it, so their size and distribution read at a glance while the threshold is dragged:
 *
 *   unset clusters      the model's colour, translucent
 *   accepted clusters   the model's colour, opaque
 *   the cluster being edited   a bright highlight
 *
 * Three SceneRenderer fields ray-marched together (depth-correct): the CT (uint8, sampled to at
 * most ~24 M voxels), and two uint8 cluster fields over the model's probability box (max-pooled, so
 * a node smaller than one 3D cell still shows). Rejected clusters are not drawn in 3D.
 */
import { SceneRenderer } from "@slicerlive/render/scene-renderer.ts";
import { ImageField } from "@slicerlive/render/fields.ts";
import { lutFromTransferFunctions } from "@slicerlive/render/scene-volume.ts";
import { attachCameraControls, framedCamera } from "@slicerlive/render/demos/camera-control.ts";
import type { Gpu } from "@slicerlive/render/device.ts";
import type { Vec3 } from "@slicerlive/render/mat4.ts";
import type { CaseState, Vec3i } from "./case-state.ts";
import { halfToFloat } from "./half.ts";

const HU_LO = -1000, HU_HI = 2000;           // the CT's byte range in 3D
export const DEFAULT_BONE_HU = 300;

interface Crop { lo: Vec3i; dims: Vec3i; stride: number }

export class View3D {
  readonly scene: SceneRenderer;
  readonly cam = framedCamera([0, 0, 0], 100);
  private ctx: GPUCanvasContext;
  private ct: ImageField;
  private ctCrop: Crop;
  private cand: ImageField | null = null;
  private dec: ImageField | null = null;
  private crop: Crop | null = null;
  private bufCand: Uint8Array | null = null;
  private bufDec: Uint8Array | null = null;
  boneHu = DEFAULT_BONE_HU;
  model = -1;

  /** ctLater: start with no bones (air) and leave the CT to updateCt (the caller fills it after
   *  the first frame, or as a CT arrives slab by slab), so the slices show sooner. */
  constructor(private gpu: Gpu, private srgb: GPUTextureFormat, private canvas: HTMLCanvasElement, private st: CaseState,
    ctHalf: Uint16Array, private onChange: () => void, ctLater = false) {
    const dev = gpu.device;
    this.ctx = canvas.getContext("webgpu") as GPUCanvasContext;
    this.ctx.configure({ device: dev, format: navigator.gpu.getPreferredCanvasFormat(), viewFormats: [srgb], alphaMode: "opaque" });
    this.scene = new SceneRenderer(gpu, srgb);
    // the CT as bytes over [HU_LO, HU_HI], one table lookup per sample (half-float bits -> byte)
    const tab = this.ctTab;
    for (let h = 0; h < 65536; h++) {
      const f = halfToFloat(h);
      tab[h] = Number.isFinite(f) ? Math.max(0, Math.min(255, Math.round(((f - HU_LO) / (HU_HI - HU_LO)) * 255))) : 0;
    }
    this.ctCrop = cropOf([0, 0, 0], st.dims.map((d) => d - 1) as Vec3i, 24e6);
    const { dims, stride } = this.ctCrop;
    const bytes = ctLater ? new Uint8Array(dims[0] * dims[1] * dims[2]) : this.ctBytes(ctHalf, 0, dims[2]);
    const sp = st.spacing.map((v) => v * stride) as Vec3;
    this.ct = new ImageField(dev, bytes, dims as Vec3, sp, this.boneLut(), {
      clim: [0, 255], ijkToRAS: subMatrix(st, this.ctCrop), opacityUnitDistance: Math.min(...sp), shade: [0.25, 0.8, 0.25, 20],
    });
    this.build();
    attachCameraControls(canvas, this.cam, { onChange: () => this.onChange() });
    this.frameAll();
  }

  private readonly ctTab = new Uint8Array(65536);
  /** The strided CT bytes of crop slices [cz0, cz1). */
  private ctBytes(ctHalf: Uint16Array, cz0: number, cz1: number): Uint8Array {
    const { dims, stride } = this.ctCrop, [dx, dy] = this.st.dims, tab = this.ctTab;
    const bytes = new Uint8Array(dims[0] * dims[1] * (cz1 - cz0));
    for (let z = cz0; z < cz1; z++) for (let y = 0; y < dims[1]; y++) {
      const row = ((z * stride) * dy + y * stride) * dx, o = ((z - cz0) * dims[1] + y) * dims[0];
      for (let x = 0; x < dims[0]; x++) bytes[o + x] = tab[ctHalf[row + x * stride]];
    }
    return bytes;
  }
  /** CT slices [z0, z1) have arrived (a CT loading slab by slab): refresh the bones there. */
  updateCt(ctHalf: Uint16Array, z0: number, z1: number) {
    const stride = this.ctCrop.stride, cz0 = Math.ceil(z0 / stride), cz1 = Math.min(this.ctCrop.dims[2], Math.ceil(z1 / stride));
    if (cz1 <= cz0) return;
    this.ct.updateSlab(cz0, this.ctBytes(ctHalf, cz0, cz1), cz1 - cz0);
    this.onChange();
  }

  /** Bones only: transparent below the threshold, ivory above. */
  private boneLut(): Uint8Array {
    const t = this.boneHu;
    return lutFromTransferFunctions(
      [[HU_LO, 0.75, 0.7, 0.6], [t, 0.85, 0.8, 0.7], [t + 600, 0.97, 0.95, 0.88], [HU_HI, 1, 1, 0.95]],
      [[HU_LO, 0], [t - 40, 0], [t + 120, 0.5], [t + 500, 0.85], [HU_HI, 0.9]],
      [HU_LO, HU_HI]);
  }
  setBoneHu(hu: number) { this.boneHu = hu; this.ct.setLUT(this.boneLut()); this.onChange(); }

  private build() {
    const f: ImageField[] = [this.ct];
    if (this.cand) f.push(this.cand);
    if (this.dec) f.push(this.dec);
    this.scene.build(f);
    this.scene.setBackground(0.02, 0.03, 0.05);      // after build: the uniforms exist from then on
  }

  /** Show model slot m's clusters (m < 0: bones only), in its colour, over its probability box
   *  (and any extra box, e.g. clusters reassigned into it). */
  setModel(m: number, color: number[], extra?: { lo: Vec3i; hi: Vec3i } | null) {
    this.cand?.destroy(); this.dec?.destroy();
    this.cand = this.dec = null; this.crop = null; this.bufCand = this.bufDec = null;
    this.model = m;
    if (m >= 0) {
      const st = this.st, md = st.meta.models.find((x) => x.bit === st.models[m].bit) as unknown as Record<string, { lo: Vec3i; hi: Vec3i } | undefined>;
      const bb = md["bbox_1e-6"] ?? { lo: [0, 0, 0] as Vec3i, hi: st.dims.map((d) => d - 1) as Vec3i };
      const lo = [0, 1, 2].map((a) => Math.min(bb.lo[a], extra?.lo[a] ?? Infinity)) as Vec3i;
      const hi = [0, 1, 2].map((a) => Math.max(bb.hi[a], extra?.hi[a] ?? -Infinity)) as Vec3i;
      this.crop = cropOf(lo, hi, 12e6);
      const { dims, stride } = this.crop, n = dims[0] * dims[1] * dims[2];
      const sp = st.spacing.map((v) => v * stride) as Vec3, mat = subMatrix(st, this.crop);
      const c = color;
      const lc = new Uint8Array(256 * 4), ld = new Uint8Array(256 * 4);
      for (let i = 0; i < 256; i++) {
        if (i >= 100) { lc[i * 4] = c[0]; lc[i * 4 + 1] = c[1]; lc[i * 4 + 2] = c[2]; lc[i * 4 + 3] = 110; }
        if (i >= 208) { ld[i * 4] = 255; ld[i * 4 + 1] = 245; ld[i * 4 + 2] = 170; ld[i * 4 + 3] = 250; }
        else if (i >= 96) {
          ld[i * 4] = Math.min(255, c[0] * 0.7 + 70); ld[i * 4 + 1] = Math.min(255, c[1] * 0.7 + 70); ld[i * 4 + 2] = Math.min(255, c[2] * 0.7 + 70);
          ld[i * 4 + 3] = 235;
        }
      }
      const opts = { clim: [0, 255] as [number, number], ijkToRAS: mat, opacityUnitDistance: Math.min(...sp), shade: [0.3, 0.75, 0.35, 24] as [number, number, number, number] };
      this.bufCand = new Uint8Array(n); this.bufDec = new Uint8Array(n);
      this.cand = new ImageField(this.gpu.device, this.bufCand, dims as Vec3, sp, lc, opts);
      this.dec = new ImageField(this.gpu.device, this.bufDec, dims as Vec3, sp, ld, opts);
    }
    this.build();
    this.onChange();
  }

  /** Refill the cluster fields: unset clusters, accepted ones, and the extent being edited. */
  fill(unset: Int32Array[], accepted: Int32Array[], editing: Int32Array | null) {
    const crop = this.crop, bc = this.bufCand, bd = this.bufDec;
    if (!crop || !bc || !bd || !this.cand || !this.dec) return;
    bc.fill(0); bd.fill(0);
    const st = this.st, [dx, dy] = st.dims, sv = dx * dy, { lo, dims, stride } = crop;
    const put = (buf: Uint8Array, vox: Int32Array, val: number) => {
      for (let k = 0; k < vox.length; k++) {
        const i = vox[k], z = (i / sv) | 0, r = i - z * sv, y = (r / dx) | 0, x = r - y * dx;
        const cx = ((x - lo[0]) / stride) | 0, cy = ((y - lo[1]) / stride) | 0, cz = ((z - lo[2]) / stride) | 0;
        if (cx < 0 || cy < 0 || cz < 0 || cx >= dims[0] || cy >= dims[1] || cz >= dims[2]) continue;
        const o = (cz * dims[1] + cy) * dims[0] + cx;
        if (buf[o] < val) buf[o] = val;
      }
    };
    for (const v of unset) put(bc, v, 255);
    for (const v of accepted) put(bd, v, 160);
    if (editing) put(bd, editing, 255);
    this.cand.updateSlab(0, bc, dims[2]);
    this.dec.updateSlab(0, bd, dims[2]);
    this.onChange();
  }

  /** The whole scan in view, from the front. */
  frameAll() {
    const st = this.st, c = ijkToRas(st, st.dims.map((d) => (d - 1) / 2));
    const r = 0.5 * Math.hypot(...st.dims.map((d, a) => d * st.spacing[a]));
    this.place(framedCamera(c, r * 0.75));
  }
  /** Turn to a box: keep the viewing direction and distance, move the focal point onto it. */
  lookAt(lo: Vec3i, hi: Vec3i) {
    const c = ijkToRas(this.st, [0, 1, 2].map((a) => (lo[a] + hi[a]) / 2));
    const cam = this.cam, d = [0, 1, 2].map((a) => cam.position[a] - cam.focalPoint[a]);
    cam.focalPoint = c as Vec3;
    cam.position = [c[0] + d[0], c[1] + d[1], c[2] + d[2]];
    this.onChange();
  }
  private place(fc: ReturnType<typeof framedCamera>) {
    this.cam.position = fc.position; this.cam.focalPoint = fc.focalPoint; this.cam.viewUp = fc.viewUp;
    this.onChange();
  }

  render() {
    const c = this.canvas;
    const r = Math.min(globalThis.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(c.clientWidth * r)), h = Math.max(1, Math.round(c.clientHeight * r));
    if (!c.clientWidth || !c.clientHeight) return;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const cam = this.cam;
    this.scene.setCamera(cam.position, cam.focalPoint, cam.viewUp, cam.viewAngle, c.width, c.height);
    this.scene.renderToView(this.ctx.getCurrentTexture().createView({ format: this.srgb }), c.width, c.height);
  }

  /** The RAS point under (u, v) in [0, 1] where the ray's opacity reaches 50 % (bone or a cluster). */
  async pick(u: number, v: number): Promise<Vec3 | null> {
    this.render();
    return await this.scene.pick(u, v);
  }
}

function cropOf(lo: Vec3i, hi: Vec3i, maxVox: number): Crop {
  const full = [0, 1, 2].map((a) => hi[a] - lo[a] + 1);
  const stride = Math.max(1, Math.ceil(Math.cbrt((full[0] * full[1] * full[2]) / maxVox)));
  return { lo: [...lo] as Vec3i, dims: full.map((d) => Math.ceil(d / stride)) as Vec3i, stride };
}
/** ijkToRAS of a strided crop; a cell's centre sits in the middle of the voxels it pools. */
function subMatrix(st: CaseState, c: Crop): number[] {
  const m = st.meta.grid.ijkToRAS, sub = [...m], o = (c.stride - 1) / 2;
  for (let r = 0; r < 3; r++) {
    sub[r * 4 + 3] = m[r * 4] * (c.lo[0] + o) + m[r * 4 + 1] * (c.lo[1] + o) + m[r * 4 + 2] * (c.lo[2] + o) + m[r * 4 + 3];
    for (let k = 0; k < 3; k++) sub[r * 4 + k] = m[r * 4 + k] * c.stride;
  }
  return sub;
}
function ijkToRas(st: CaseState, p: number[]): Vec3 {
  const m = st.meta.grid.ijkToRAS;
  return [0, 1, 2].map((r) => m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3]) as Vec3;
}
