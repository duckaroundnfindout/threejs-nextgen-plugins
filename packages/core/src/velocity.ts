/**
 * Shared per-pixel motion vectors ("velocity buffer") for NextGenPipeline.
 *
 * Produced once per frame, right after the main scene pass, when any enabled effect sets
 * `needsVelocity` (Lens does when TAA / upscaling / motion blur is on). Consumers read
 * `ctx.velocityTexture` in `render()` (current frame) or in `prepare()` (PREVIOUS frame's).
 *
 * Encoding (RGBA16F, internal resolution, nearest filtering):
 *   xy  currentUv - previousUv, both UNJITTERED, in uv units. Reproject: prevUv = uv - jitterUv - xy
 *       (jitterUv = ctx.jitter / (width, height)); for a rough lookup `uv - xy` is fine.
 *   z   linear view depth of this surface point in the PREVIOUS frame (for disocclusion tests)
 *   w   0 = camera motion only (static geometry), 1 = object motion was rasterised here
 *
 * How it is built:
 *   1. a fullscreen pass writes camera motion for every pixel from the main-pass depth;
 *   2. only objects that MOVED since the previous frame are drawn on top, with a velocity shader
 *      that depth-tests itself against the main-pass depth (no extra depth buffer):
 *        - any Mesh whose matrixWorld changed (previous model matrix),
 *        - SkinnedMesh whose bone matrices changed (previous bone texture),
 *        - InstancedMesh whose instanceMatrix changed (previous instance matrices),
 *        - objects with a {@link VelocityProvider} in `userData.nextgenVelocity` (custom GPU
 *          deformation, e.g. Horde's texture-skinned crowds) whenever the provider says so.
 *   When nothing moves, the cost is one tiny fullscreen pass + a scene traversal.
 *
 * Opt out per object with `userData.nextgenVelocity = false` (legacy: `userData.lensVelocity =
 * false`). Custom ShaderMaterial objects are skipped (camera motion only) unless they set
 * `userData.nextgenVelocity = true` (rigid / three-standard vertex path) or a provider.
 * Morph target animation and BatchedMesh are not tracked (camera + object transform only).
 */
import {
  DataTexture,
  FloatType,
  HalfFloatType,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Mesh,
  NearestFilter,
  RGBAFormat,
  Scene,
  ShaderMaterial,
  SkinnedMesh,
  Vector2,
  WebGLRenderTarget,
} from 'three';
import type { BufferGeometry, IUniform, Material, Object3D, PerspectiveCamera, Side, Skeleton, Texture, WebGLRenderer } from 'three';
import { FullscreenPass } from './fullscreen';
import type { FrameContext } from './index';

/**
 * Supply motion vectors for an object whose vertices are deformed by a custom shader (GPU
 * skinning from textures, wind, vertex animation...). Put it in `object.userData.nextgenVelocity`.
 *
 * The vertex shader is a three `ShaderMaterial` vertex shader (three's built-in uniforms and
 * attributes such as `position`, `modelMatrix`, `viewMatrix`, `projectionMatrix` are available,
 * and your custom geometry attributes are bound as usual). It must call
 *     nextgenVelocity(vec3 currentLocal, vec3 previousLocal);
 * exactly once with the object-space position of the vertex this frame and in the previous
 * frame (before the model matrix). The helper (declared for you) applies the current / previous
 * model matrices and sets `gl_Position` with the jittered projection, so coverage matches the
 * main pass. `#include <common>` is already prepended.
 */
export interface VelocityProvider {
  vertexShader: string;
  /** Uniform objects are shared by reference (update `.value` in place). */
  uniforms?: Record<string, IUniform>;
  defines?: Record<string, string | number | boolean>;
  /** Face culling for the velocity draw. Default: the object's material side. */
  side?: Side;
  /**
   * Called once per frame for visible objects using this provider. Return true when the object's
   * vertices moved since the previous frame. Default: always true. (Movement of the object's own
   * matrixWorld is detected by the pipeline regardless.)
   */
  isMoving?(object: Object3D): boolean;
}

export interface VelocityStats {
  /** Objects drawn into the velocity buffer last frame (moving objects). */
  objects: number;
  /** Objects tracked (seen at least once). */
  tracked: number;
}

const VEL_HEADER = /* glsl */ `
#include <common>
uniform mat4 nextgenPrevModelMatrix;
uniform mat4 nextgenCurViewProj;
uniform mat4 nextgenPrevViewProj;
varying vec4 vNgCur;
varying vec4 vNgPrev;
void nextgenVelocity(vec3 cur, vec3 prev) {
  vec4 wc = modelMatrix * vec4(cur, 1.0);
  vec4 wp = nextgenPrevModelMatrix * vec4(prev, 1.0);
  gl_Position = projectionMatrix * viewMatrix * wc;   // jittered: matches the main pass coverage
  vNgCur = nextgenCurViewProj * wc;
  vNgPrev = nextgenPrevViewProj * wp;
}
`;

/** Built-in vertex path: rigid, InstancedMesh (+ previous instance matrices), SkinnedMesh (+ previous bones), morphs. */
const VEL_STD_VERT = /* glsl */ `
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#ifdef USE_SKINNING
uniform highp sampler2D nextgenPrevBoneTexture;
uniform mat4 nextgenPrevBindMatrixInverse;
mat4 ngPrevBone(const in float i) {
  int size = textureSize(nextgenPrevBoneTexture, 0).x;
  int j = int(i) * 4;
  int x = j % size;
  int y = j / size;
  return mat4(texelFetch(nextgenPrevBoneTexture, ivec2(x, y), 0), texelFetch(nextgenPrevBoneTexture, ivec2(x + 1, y), 0),
              texelFetch(nextgenPrevBoneTexture, ivec2(x + 2, y), 0), texelFetch(nextgenPrevBoneTexture, ivec2(x + 3, y), 0));
}
#endif
#ifdef NG_PREV_INSTANCE
attribute mat4 nextgenPrevInstanceMatrix;
#endif
void main() {
  #include <skinbase_vertex>
  #include <begin_vertex>
  #include <morphtarget_vertex>
  vec3 ngBase = transformed;
  #include <skinning_vertex>
  vec3 cur = transformed;
  vec3 prev = cur;
  #ifdef USE_SKINNING
  vec4 sv = bindMatrix * vec4(ngBase, 1.0);
  vec4 ps = ngPrevBone(skinIndex.x) * sv * skinWeight.x + ngPrevBone(skinIndex.y) * sv * skinWeight.y
          + ngPrevBone(skinIndex.z) * sv * skinWeight.z + ngPrevBone(skinIndex.w) * sv * skinWeight.w;
  prev = (nextgenPrevBindMatrixInverse * ps).xyz;
  #endif
  #ifdef USE_INSTANCING
  cur = (instanceMatrix * vec4(cur, 1.0)).xyz;
  #ifdef NG_PREV_INSTANCE
  prev = (nextgenPrevInstanceMatrix * vec4(prev, 1.0)).xyz;
  #else
  prev = (instanceMatrix * vec4(prev, 1.0)).xyz;
  #endif
  #endif
  nextgenVelocity(cur, prev);
}`;

const VEL_FRAG = /* glsl */ `
uniform highp sampler2D nextgenDepth;
uniform vec2 nextgenNearFar;
varying vec4 vNgCur;
varying vec4 vNgPrev;
float ngLinZ(float d) {
  float z = d * 2.0 - 1.0;
  return (2.0 * nextgenNearFar.x * nextgenNearFar.y) / (nextgenNearFar.y + nextgenNearFar.x - z * (nextgenNearFar.y - nextgenNearFar.x));
}
void main() {
  // manual depth test against the main pass (equal within a small relative tolerance)
  float sd = texelFetch(nextgenDepth, ivec2(gl_FragCoord.xy), 0).r;
  if (ngLinZ(gl_FragCoord.z) > ngLinZ(sd) * 1.002 + 0.002) discard;
  vec2 c = vNgCur.xy / vNgCur.w * 0.5;
  vec2 p = vNgPrev.xy / vNgPrev.w * 0.5;
  gl_FragColor = vec4(c - p, vNgPrev.w, 1.0);
}`;

const CAMERA_FRAG = /* glsl */ `
uniform sampler2D tDepth;
uniform mat4 uInvViewProj;    // current, jittered
uniform mat4 uPrevViewProj;   // previous, unjittered
uniform vec2 uJitterUv;
out vec4 fragColor;
void main() {
  float d = texelFetch(tDepth, ivec2(gl_FragCoord.xy), 0).r;
  vec4 w = uInvViewProj * vec4(vUv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
  w /= w.w;
  vec4 pc = uPrevViewProj * w;
  fragColor = vec4((vUv - uJitterUv) - (pc.xy / pc.w * 0.5 + 0.5), pc.w, 0.0);
}`;

const KIND_RIGID = 0, KIND_INSTANCED = 1, KIND_SKINNED = 2, KIND_PROVIDER = 3;

interface Rec {
  kind: number;
  last: Matrix4;
  seen: number;
  movedAt: number;
  proxy: Mesh | null;
  material: ShaderMaterial | null;
  provider: VelocityProvider | null;
  geometry: BufferGeometry | null;
  // instanced
  prevInst: InstancedBufferAttribute | null;
  instVersion: number;
  instDirty: boolean;
}

interface SkelRec {
  prev: DataTexture;
  frame: number;
  moved: boolean;
}

type AnyMesh = Mesh & { isInstancedMesh?: boolean; isBatchedMesh?: boolean; isSkinnedMesh?: boolean };

/** The velocity buffer owned by a NextGenPipeline (`pipeline.velocity`). */
export class VelocityBuffer {
  readonly target: WebGLRenderTarget;
  /** Draw moving objects (false = camera motion only, cheapest). */
  objectMotion = true;
  /** Frames an idle proxy is kept before it is released. */
  retireFrames = 300;
  readonly stats: VelocityStats = { objects: 0, tracked: 0 };
  /** True once `render` produced data at least once (texture content is meaningful). */
  valid = false;

  private readonly scene = new Scene();
  private readonly records = new WeakMap<Object3D, Rec>();
  private readonly skeletons = new WeakMap<Skeleton, SkelRec>();
  private readonly skelList: Array<[Skeleton, SkelRec]> = [];
  private readonly moving: Rec[] = [];
  private readonly live: Rec[] = [];
  private readonly instDirty: Array<[InstancedMesh, Rec]> = [];
  private frame = 0;
  // camera-fill skipping: the fill is only re-done when its inputs can have changed
  private readonly lastVP = new Matrix4();
  private lastFillFrame = -10;
  private lastObjects = 0;
  private stillFrames = 0;
  /** Fullscreen camera-motion fills skipped because nothing changed (stats). */
  skippedFills = 0;
  private readonly shared: Record<string, IUniform> = {
    nextgenCurViewProj: { value: new Matrix4() },
    nextgenPrevViewProj: { value: new Matrix4() },
    nextgenDepth: { value: null },
    nextgenNearFar: { value: new Vector2(0.1, 1000) },
  };
  private readonly cameraPass = new FullscreenPass({
    fragmentShader: CAMERA_FRAG,
    uniforms: {
      tDepth: { value: null },
      uInvViewProj: { value: new Matrix4() },
      uPrevViewProj: { value: new Matrix4() },
      uJitterUv: { value: new Vector2() },
    },
  });
  private tracked = 0;

  constructor() {
    this.target = new WebGLRenderTarget(1, 1, {
      type: HalfFloatType,
      format: RGBAFormat,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      depthBuffer: false,
      generateMipmaps: false,
    });
    this.target.texture.name = 'nextgen.velocity';
    this.scene.matrixWorldAutoUpdate = false;
  }

  get texture(): Texture { return this.target.texture; }

  setSize(w: number, h: number): void {
    if (this.target.width !== w || this.target.height !== h) this.target.setSize(w, h);
  }

  private visit = (obj: Object3D): void => {
    const o = obj as AnyMesh;
    if (!(o as unknown as { isMesh?: boolean }).isMesh || o.isBatchedMesh) return;
    const ud = o.userData;
    const flag = ud.nextgenVelocity as VelocityProvider | boolean | undefined;
    if (flag === false || ud.lensVelocity === false) return;
    const provider = typeof flag === 'object' && flag !== null ? flag : null;
    const mat = (Array.isArray(o.material) ? o.material[0] : o.material) as (Material & { isShaderMaterial?: boolean }) | undefined;
    if (!mat || !mat.visible) return;
    if (!provider) {
      if (mat.transparent || !mat.depthWrite) return;
      if (mat.isShaderMaterial && flag !== true && ud.lensVelocity !== true) return;
    }
    const frame = this.frame;
    let rec = this.records.get(o);
    if (!rec) {
      rec = {
        kind: provider ? KIND_PROVIDER : o.isInstancedMesh ? KIND_INSTANCED : o.isSkinnedMesh ? KIND_SKINNED : KIND_RIGID,
        last: o.matrixWorld.clone(), seen: frame, movedAt: -1e9, proxy: null, material: null, provider,
        geometry: null, prevInst: null, instVersion: -1, instDirty: false,
      };
      if (rec.kind === KIND_INSTANCED) rec.instVersion = (o as unknown as InstancedMesh).instanceMatrix.version;
      this.records.set(o, rec);
      this.tracked++;
      if (rec.kind === KIND_SKINNED) this.skel((o as unknown as SkinnedMesh).skeleton);
      return;
    }
    const contiguous = rec.seen === frame - 1;
    const matMoved = contiguous && !rec.last.equals(o.matrixWorld);
    let moved = matMoved;
    if (rec.kind === KIND_PROVIDER) {
      rec.provider = provider;
      if (contiguous && (provider!.isMoving ? provider!.isMoving(o) : true)) moved = true;
    } else if (rec.kind === KIND_SKINNED) {
      const sr = this.skel((o as unknown as SkinnedMesh).skeleton);
      if (contiguous && sr.moved) moved = true;
    } else if (rec.kind === KIND_INSTANCED) {
      const im = o as unknown as InstancedMesh;
      const v = im.instanceMatrix.version;
      if (v !== rec.instVersion) {
        rec.instVersion = v;
        if (contiguous && rec.prevInst) moved = true;
        // keep the previous-matrix copy current (only when it changed)
        this.instDirty.push([im, rec]);
      }
    }
    if (moved && this.objectMotion) {
      rec.movedAt = frame;
      const proxy = this.ensureProxy(rec, o, mat!);
      proxy.matrixWorld.copy(o.matrixWorld);
      (rec.material!.uniforms.nextgenPrevModelMatrix.value as Matrix4).copy(contiguous ? rec.last : o.matrixWorld);
      if (rec.kind === KIND_INSTANCED) {
        (proxy as InstancedMesh).count = (o as unknown as InstancedMesh).count;
      } else if (rec.kind === KIND_SKINNED) {
        // three updates bindMatrixInverse in updateMatrixWorld (attached mode); the proxy never
        // runs that, so mirror it. Previous frame: attached -> inverse(previous matrixWorld).
        const sm = o as unknown as SkinnedMesh;
        const p = proxy as SkinnedMesh;
        p.bindMatrix.copy(sm.bindMatrix);
        p.bindMatrixInverse.copy(sm.bindMatrixInverse);
        const pbi = rec.material!.uniforms.nextgenPrevBindMatrixInverse.value as Matrix4;
        if (sm.bindMode === 'attached') pbi.copy(contiguous ? rec.last : o.matrixWorld).invert();
        else pbi.copy(sm.bindMatrixInverse);
      }
      proxy.visible = true;
      this.moving.push(rec);
    }
    rec.last.copy(o.matrixWorld);
    rec.seen = frame;
  };

  private skel(s: Skeleton): SkelRec {
    let sr = this.skeletons.get(s);
    if (!sr) {
      if (s.boneTexture === null) s.computeBoneTexture();
      const src = s.boneMatrices!;
      const size = s.boneTexture!.image.width;
      const tex = new DataTexture(new Float32Array(src), size, size, RGBAFormat, FloatType);
      tex.needsUpdate = true;
      sr = { prev: tex, frame: this.frame, moved: false };
      this.skeletons.set(s, sr);
      this.skelList.push([s, sr]);
      return sr;
    }
    if (sr.frame !== this.frame) {
      sr.frame = this.frame;
      const a = s.boneMatrices!, b = sr.prev.image.data as Float32Array;
      let moved = a.length !== b.length;
      if (!moved) for (let i = 0, n = s.bones.length * 16; i < n; i++) if (a[i] !== b[i]) { moved = true; break; }
      sr.moved = moved;
    }
    return sr;
  }

  private ensureProxy(rec: Rec, o: AnyMesh, mat: Material): Mesh {
    if (rec.proxy) {
      if (rec.geometry !== o.geometry) {
        this.disposeProxy(rec);
      } else {
        if (rec.kind === KIND_SKINNED) {
          const sk = (o as unknown as SkinnedMesh).skeleton;
          rec.material!.uniforms.nextgenPrevBoneTexture.value = this.skel(sk).prev;
        }
        return rec.proxy;
      }
    }
    const provider = rec.provider;
    const defines: Record<string, string | number | boolean> = { ...(provider?.defines ?? {}) };
    const uniforms: Record<string, IUniform> = { ...this.shared, nextgenPrevModelMatrix: { value: new Matrix4() }, ...(provider?.uniforms ?? {}) };
    const geometry = o.geometry as BufferGeometry;
    let proxyGeometry = geometry;
    let prevInst: InstancedBufferAttribute | null = null;
    if (rec.kind === KIND_INSTANCED) {
      // proxy geometry = the same attributes (same GL buffers) + previous instance matrices
      const im = o as unknown as InstancedMesh;
      const g = new (geometry.constructor as new () => BufferGeometry)();
      g.index = geometry.index;
      for (const k of Object.keys(geometry.attributes)) g.setAttribute(k, geometry.attributes[k]);
      g.morphAttributes = geometry.morphAttributes;
      g.morphTargetsRelative = geometry.morphTargetsRelative;
      g.drawRange = geometry.drawRange;
      prevInst = new InstancedBufferAttribute(new Float32Array(im.instanceMatrix.array), 16);
      g.setAttribute('nextgenPrevInstanceMatrix', prevInst);
      defines.NG_PREV_INSTANCE = '';
      proxyGeometry = g;
    } else if (rec.kind === KIND_SKINNED) {
      uniforms.nextgenPrevBoneTexture = { value: this.skel((o as unknown as SkinnedMesh).skeleton).prev };
      uniforms.nextgenPrevBindMatrixInverse = { value: new Matrix4() };
    }
    const material = new ShaderMaterial({
      vertexShader: VEL_HEADER + (provider ? provider.vertexShader : VEL_STD_VERT),
      fragmentShader: VEL_FRAG,
      uniforms,
      defines,
      side: provider?.side ?? mat.side,
      depthTest: false,
      depthWrite: false,
    });
    let proxy: Mesh;
    if (rec.kind === KIND_INSTANCED) {
      const im = o as unknown as InstancedMesh;
      const p = new InstancedMesh(proxyGeometry, material, 0);
      p.instanceMatrix = im.instanceMatrix;
      p.count = im.count;
      proxy = p;
    } else if (rec.kind === KIND_SKINNED) {
      const sm = o as unknown as SkinnedMesh;
      const p = new SkinnedMesh(geometry, material);
      p.bindMode = sm.bindMode;
      p.bind(sm.skeleton, sm.bindMatrix);
      proxy = p;
    } else {
      proxy = new Mesh(geometry, material);
    }
    rec.prevInst = prevInst;
    proxy.matrixAutoUpdate = false;
    proxy.matrixWorldAutoUpdate = false;
    // instanced / skinned bounds are stale or expensive: only moving objects are drawn anyway
    proxy.frustumCulled = rec.kind === KIND_RIGID ? o.frustumCulled : false;
    if (o.morphTargetInfluences) proxy.morphTargetInfluences = o.morphTargetInfluences;
    if (o.morphTargetDictionary) proxy.morphTargetDictionary = o.morphTargetDictionary;
    this.scene.add(proxy);
    rec.proxy = proxy;
    rec.material = material;
    rec.geometry = o.geometry as BufferGeometry;
    this.live.push(rec);
    return proxy;
  }

  private disposeProxy(rec: Rec): void {
    if (!rec.proxy) return;
    this.scene.remove(rec.proxy);
    rec.material!.dispose();
    if (rec.kind === KIND_INSTANCED) rec.proxy.geometry.dispose(); // only the prev-matrix buffer is owned
    rec.proxy = null;
    rec.material = null;
    rec.prevInst = null;
    const i = this.live.indexOf(rec);
    if (i >= 0) { this.live[i] = this.live[this.live.length - 1]; this.live.pop(); }
  }

  /**
   * Build this frame's velocity buffer. Called by the pipeline after the main scene pass (the
   * camera is still jittered). Returns the texture.
   */
  render(ctx: FrameContext): Texture {
    this.frame = ctx.frame;
    this.moving.length = 0;
    const resized = this.target.width !== ctx.width || this.target.height !== ctx.height;
    this.setSize(ctx.width, ctx.height);
    ctx.scene.traverseVisible(this.visit);
    for (let i = this.live.length - 1; i >= 0; i--) {
      const rec = this.live[i];
      if (rec.movedAt !== this.frame) rec.proxy!.visible = false;
      if (this.frame - rec.movedAt > this.retireFrames) this.disposeProxy(rec);
    }
    this.stats.objects = this.moving.length;
    this.stats.tracked = this.tracked;

    const r: WebGLRenderer = ctx.renderer;
    const prevTarget = r.getRenderTarget();
    // 1. camera motion everywhere. Skipped when the camera has been still for 2 frames, nothing
    //    was drawn on top this frame or the previous one, and the buffer was filled last frame:
    //    then it already holds exactly this content (zero motion, same depth).
    const vpSame = this.lastVP.equals(ctx.viewProjectionNoJitter) && ctx.prevViewProjectionNoJitter.equals(ctx.viewProjectionNoJitter);
    this.stillFrames = vpSame ? this.stillFrames + 1 : 0;
    this.lastVP.copy(ctx.viewProjectionNoJitter);
    const canSkip = this.stillFrames >= 2 && this.moving.length === 0 && this.lastObjects === 0 && this.valid &&
      this.lastFillFrame >= this.frame - 1 && !resized;
    this.lastObjects = this.moving.length;
    this.lastFillFrame = this.frame;
    if (canSkip) {
      this.skippedFills++;
    } else {
      const cu = this.cameraPass.uniforms;
      cu.tDepth.value = ctx.depthTexture;
      (cu.uInvViewProj.value as Matrix4).copy(ctx.invViewProjection);
      (cu.uPrevViewProj.value as Matrix4).copy(ctx.prevViewProjectionNoJitter);
      (cu.uJitterUv.value as Vector2).set(ctx.jitter.x / ctx.width, ctx.jitter.y / ctx.height);
      this.cameraPass.render(r, this.target);
    }

    // 2. moving objects on top
    if (this.moving.length > 0) {
      const s = this.shared;
      (s.nextgenCurViewProj.value as Matrix4).copy(ctx.viewProjectionNoJitter);
      (s.nextgenPrevViewProj.value as Matrix4).copy(ctx.prevViewProjectionNoJitter);
      s.nextgenDepth.value = ctx.depthTexture;
      (s.nextgenNearFar.value as Vector2).set(ctx.near, ctx.far);
      const prevAuto = r.autoClear;
      r.autoClear = false;
      r.setRenderTarget(this.target);
      r.render(this.scene, ctx.camera as PerspectiveCamera);
      r.autoClear = prevAuto;
    }
    r.setRenderTarget(prevTarget);

    // 3. remember this frame's deformation state for the next frame
    const sl = this.skelList;
    for (let i = sl.length - 1; i >= 0; i--) {
      const [s, sr] = sl[i];
      if (sr.frame === this.frame && sr.moved) {
        (sr.prev.image.data as Float32Array).set(s.boneMatrices!);
        sr.prev.needsUpdate = true;
      } else if (this.frame - sr.frame > this.retireFrames) {
        sr.prev.dispose();
        this.skeletons.delete(s);
        sl[i] = sl[sl.length - 1];
        sl.pop();
      }
    }
    for (const [im, rec] of this.instDirty) {
      const prev = rec.prevInst;
      if (!prev) continue;
      const src = im.instanceMatrix.array as Float32Array;
      if (prev.array.length !== src.length) {
        // capacity changed: rebuild the proxy next time it moves
        this.disposeProxy(rec);
        continue;
      }
      (prev.array as Float32Array).set(src);
      prev.needsUpdate = true;
    }
    this.instDirty.length = 0;
    this.valid = true;
    return this.target.texture;
  }

  dispose(): void {
    for (const rec of [...this.live]) this.disposeProxy(rec);
    for (const [, sr] of this.skelList) sr.prev.dispose();
    this.skelList.length = 0;
    this.cameraPass.dispose();
    this.target.dispose();
  }
}
