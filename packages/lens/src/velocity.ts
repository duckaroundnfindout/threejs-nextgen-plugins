/**
 * Per-object motion vectors for rigid objects that moved since the previous frame.
 *
 * Camera motion is reconstructed from depth in the motion pass, so only objects whose
 * `matrixWorld` changed need extra work. For each of them a proxy (sharing geometry, instance
 * matrices, skeleton and morph influences) is drawn with a velocity shader into an internal-res
 * RGBA16F target: xy = current uv - previous uv (unjittered), z = previous view depth, a = 1.
 * There is no depth buffer: the fragment shader depth-tests itself against the main pass depth
 * (equal within a small relative tolerance), so only visible surfaces write.
 *
 * Fallbacks (camera-only vectors, documented in the README):
 *  - BatchedMesh (Strata), custom ShaderMaterial / RawShaderMaterial objects unless
 *    `userData.lensVelocity === true`, anything with `userData.lensVelocity === false`.
 *  - InstancedMesh: per-instance motion is NOT tracked (the object transform is); Horde crowds
 *    therefore get camera-only vectors.
 *  - SkinnedMesh: root (object) motion only; bone animation uses the current pose for both frames.
 */
import {
  Color,
  HalfFloatType,
  InstancedMesh,
  Matrix4,
  Mesh,
  NearestFilter,
  RGBAFormat,
  Scene,
  ShaderMaterial,
  SkinnedMesh,
  WebGLRenderTarget,
} from 'three';
import type { BufferGeometry, IUniform, Material, Object3D, PerspectiveCamera, Texture, WebGLRenderer } from 'three';
import type { FrameContext } from '@threejs-nextgen/core';

const VEL_VERT = /* glsl */ `
#include <common>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
uniform mat4 uPrevModel;
uniform mat4 uCurVP;
uniform mat4 uPrevVP;
varying vec4 vCur;
varying vec4 vPrev;
void main() {
  #include <skinbase_vertex>
  #include <begin_vertex>
  #include <morphtarget_vertex>
  #include <skinning_vertex>
  vec4 lp = vec4(transformed, 1.0);
  #ifdef USE_INSTANCING
  lp = instanceMatrix * lp;
  #endif
  vec4 wc = modelMatrix * lp;
  vec4 wp = uPrevModel * lp;
  gl_Position = projectionMatrix * viewMatrix * wc;   // jittered: matches the main pass coverage
  vCur = uCurVP * wc;
  vPrev = uPrevVP * wp;
}`;

const VEL_FRAG = /* glsl */ `
uniform sampler2D tDepth;
uniform float uNear;
uniform float uFar;
varying vec4 vCur;
varying vec4 vPrev;
float linZ(float d) { float z = d * 2.0 - 1.0; return (2.0 * uNear * uFar) / (uFar + uNear - z * (uFar - uNear)); }
void main() {
  float sd = texelFetch(tDepth, ivec2(gl_FragCoord.xy), 0).r;
  float a = linZ(gl_FragCoord.z), b = linZ(sd);
  if (a > b * 1.003 + 0.002) discard;
  vec2 c = vCur.xy / vCur.w * 0.5;
  vec2 p = vPrev.xy / vPrev.w * 0.5;
  gl_FragColor = vec4(c - p, vPrev.w, 1.0);
}`;

interface Rec {
  last: Matrix4;
  prev: Matrix4;
  seen: number;
  movedAt: number;
  proxy: Mesh | null;
  material: ShaderMaterial | null;
}

export class VelocityPass {
  readonly target: WebGLRenderTarget;
  /** Number of objects drawn into the velocity target last frame. */
  count = 0;
  private readonly scene = new Scene();
  private readonly records = new WeakMap<Object3D, Rec>();
  private readonly moving: Rec[] = [];
  private readonly live: Rec[] = [];
  private frame = 0;
  private readonly shared: Record<string, IUniform> = {
    uCurVP: { value: new Matrix4() },
    uPrevVP: { value: new Matrix4() },
    tDepth: { value: null },
    uNear: { value: 0.1 },
    uFar: { value: 1000 },
  };
  private readonly clear = new Color();

  constructor() {
    this.target = new WebGLRenderTarget(1, 1, {
      type: HalfFloatType,
      format: RGBAFormat,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      depthBuffer: false,
      generateMipmaps: false,
    });
    this.scene.matrixWorldAutoUpdate = false;
  }

  setSize(w: number, h: number): void {
    if (this.target.width !== w || this.target.height !== h) this.target.setSize(w, h);
  }

  private visit = (obj: Object3D): void => {
    const o = obj as Mesh & { isInstancedMesh?: boolean; isBatchedMesh?: boolean; isSkinnedMesh?: boolean };
    if (!(o as unknown as { isMesh?: boolean }).isMesh || o.isBatchedMesh) return;
    const flag = o.userData.lensVelocity as boolean | undefined;
    if (flag === false) return;
    const mat = (Array.isArray(o.material) ? o.material[0] : o.material) as Material & { isShaderMaterial?: boolean };
    if (!mat || mat.transparent || !mat.depthWrite || !mat.visible) return;
    if (mat.isShaderMaterial && flag !== true) return;
    let rec = this.records.get(o);
    if (!rec) {
      rec = { last: o.matrixWorld.clone(), prev: new Matrix4(), seen: this.frame, movedAt: -1e9, proxy: null, material: null };
      this.records.set(o, rec);
      return;
    }
    const moved = rec.seen === this.frame - 1 && !rec.last.equals(o.matrixWorld);
    if (moved) {
      rec.prev.copy(rec.last);
      rec.movedAt = this.frame;
      const proxy = this.ensureProxy(rec, o, mat);
      proxy.matrixWorld.copy(o.matrixWorld);
      (rec.material!.uniforms.uPrevModel.value as Matrix4).copy(rec.prev);
      if (o.isInstancedMesh) (proxy as InstancedMesh).count = (o as unknown as InstancedMesh).count;
      proxy.visible = true;
      this.moving.push(rec);
    }
    rec.last.copy(o.matrixWorld);
    rec.seen = this.frame;
  };

  private ensureProxy(rec: Rec, o: Mesh, mat: Material): Mesh {
    if (rec.proxy) {
      if (rec.proxy.geometry !== o.geometry) rec.proxy.geometry = o.geometry as BufferGeometry;
      return rec.proxy;
    }
    const material = new ShaderMaterial({
      vertexShader: VEL_VERT,
      fragmentShader: VEL_FRAG,
      uniforms: { ...this.shared, uPrevModel: { value: new Matrix4() } },
      side: mat.side,
      depthTest: false,
      depthWrite: false,
    });
    let proxy: Mesh;
    const src = o as Mesh & { isInstancedMesh?: boolean; isSkinnedMesh?: boolean };
    if (src.isInstancedMesh) {
      const im = o as unknown as InstancedMesh;
      const p = new InstancedMesh(o.geometry, material, im.count);
      p.instanceMatrix = im.instanceMatrix;
      proxy = p;
    } else if (src.isSkinnedMesh) {
      const sm = o as unknown as SkinnedMesh;
      const p = new SkinnedMesh(o.geometry, material);
      p.bindMode = sm.bindMode;
      p.bind(sm.skeleton, sm.bindMatrix);
      proxy = p;
    } else {
      proxy = new Mesh(o.geometry, material);
    }
    proxy.matrixAutoUpdate = false;
    proxy.matrixWorldAutoUpdate = false;
    proxy.frustumCulled = o.frustumCulled;
    if (o.morphTargetInfluences) proxy.morphTargetInfluences = o.morphTargetInfluences;
    if (o.morphTargetDictionary) proxy.morphTargetDictionary = o.morphTargetDictionary;
    this.scene.add(proxy);
    rec.proxy = proxy;
    rec.material = material;
    this.live.push(rec);
    return proxy;
  }

  /**
   * Find moved objects and draw their velocities. Returns true if the target holds valid data.
   * Must run after the main pass (uses its depth) while the camera is still jittered.
   */
  render(ctx: FrameContext, depth: Texture): boolean {
    this.frame = ctx.frame;
    this.moving.length = 0;
    ctx.scene.traverseVisible(this.visit);
    // retire proxies of objects that stopped moving a while ago (or were removed)
    for (let i = this.live.length - 1; i >= 0; i--) {
      const rec = this.live[i];
      if (rec.movedAt !== this.frame) rec.proxy!.visible = false;
      if (this.frame - rec.movedAt > 300) {
        this.scene.remove(rec.proxy!);
        rec.material!.dispose();
        rec.proxy = null;
        rec.material = null;
        this.live[i] = this.live[this.live.length - 1];
        this.live.pop();
      }
    }
    this.count = this.moving.length;
    if (this.count === 0) return false;

    const s = this.shared;
    (s.uCurVP.value as Matrix4).copy(ctx.viewProjectionNoJitter);
    (s.uPrevVP.value as Matrix4).copy(ctx.prevViewProjectionNoJitter);
    s.tDepth.value = depth;
    s.uNear.value = ctx.near;
    s.uFar.value = ctx.far;

    const r: WebGLRenderer = ctx.renderer;
    const prevTarget = r.getRenderTarget();
    const prevAlpha = r.getClearAlpha();
    r.getClearColor(this.clear);
    const prevAuto = r.autoClear;
    r.setClearColor(0x000000, 0);
    r.autoClear = true;
    r.setRenderTarget(this.target);
    r.render(this.scene, ctx.camera as PerspectiveCamera);
    r.setRenderTarget(prevTarget);
    r.setClearColor(this.clear, prevAlpha);
    r.autoClear = prevAuto;
    return true;
  }

  dispose(): void {
    for (const rec of this.live) rec.material?.dispose();
    this.live.length = 0;
    this.target.dispose();
  }
}
