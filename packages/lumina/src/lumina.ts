import {
  AmbientLight,
  Box3,
  Color,
  HalfFloatType,
  FloatType,
  HemisphereLight,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  NearestFilter,
  RedFormat,
  RGBAFormat,
  RGBAIntegerFormat,
  UnsignedByteType,
  UnsignedIntType,
  Vector2,
  Vector3,
  Vector4,
  WebGLRenderTarget,
} from 'three';
import type { CubeTexture, DirectionalLight, IUniform, Light, Material, Mesh, Object3D, Scene, Texture } from 'three';
import { RectAreaLightTexturesLib } from 'three/addons/lights/RectAreaLightTexturesLib.js';
import { FullscreenPass, type Effect, type FrameContext, type NextGenPipeline } from '@threejs-nextgen/core';
import {
  DIFFUSE_COMPOSITE_FRAG,
  OCC_PASS_FRAG,
  FINAL_COMPOSITE_FRAG,
  GB_DOWN_FRAG,
  HIZ_BUILD_FRAG,
  HIZ_MAX_LEVELS,
  REFL_TEMPORAL_FRAG,
  MAX_CASCADES,
  MAX_PROXIES,
  SPATIAL_FRAG,
  TEMPORAL_FRAG,
  lightSampleFrag,
  reflectionFrag,
  shadowMaskFrag,
  ssgiFrag,
  volumeDebugFrag,
} from './glsl';
import { createMaterialUniforms, patchMaterialForLumina, type LuminaMaterialUniforms } from './material-patch';
import { GpuProfiler } from './profiler';
import { extractScene, updateProxies, type DynamicProxy } from './scene-extract';
import { LuminaVolume } from './volume';
import { LuminaLights } from './lights';
import { TILE_CULL_FRAG, TILE_SIZE } from './lights-glsl';
import { LuminaOccluders } from './occluders';
import { OCC_CULL_FRAG, OCC_TILE, OCC_TILE_TARGETS } from './occluders-glsl';

export type QualityTier = 'potato' | 'low' | 'medium' | 'high' | 'ultra';
export type DebugView = 'none' | 'ao' | 'gi' | 'reflections' | 'shadows' | 'df' | 'radiance' | 'reflectionRaw' | 'lights' | 'lightShadows';

interface TierSettings {
  cascades: number;
  resolution: number;
  rays: number;
  interval: number;
  slices: number;
  steps: number;
  shadowSteps: number;
  contactSteps: number;
  reflSteps: number;
  reflHalf: boolean;
  /** local lights: DF shadow steps, deterministic strongest-light ray, contact steps (0 = off) */
  lightSteps: number;
  lightDetMax: boolean;
  lightContact: number;
  /** sun shadow mask at half resolution (bilinear in the material) */
  maskHalf?: boolean;
  /** reflections from the environment probe only (no hi-Z / DF tracing, no temporal pass) */
  reflProbeOnly?: boolean;
  /** stochastic DF shadows for local lights (off: analytic occluder shadows only) */
  lightShadows?: boolean;
  /** GI a-trous passes (default 2) */
  spatial?: number;
  /** max steps of the SSGI world-space ray (default 32) */
  giTraceSteps?: number;
}

export const QUALITY_TIERS: Record<QualityTier, TierSettings> = {
  potato: {
    cascades: 2, resolution: 64, rays: 1, interval: 32, slices: 1, steps: 4, shadowSteps: 16, contactSteps: 4, reflSteps: 0, reflHalf: true,
    lightSteps: 12, lightDetMax: false, lightContact: 0, maskHalf: true, reflProbeOnly: true, lightShadows: false, spatial: 1, giTraceSteps: 14,
  },
  low: { cascades: 2, resolution: 64, rays: 2, interval: 16, slices: 1, steps: 6, shadowSteps: 24, contactSteps: 8, reflSteps: 32, reflHalf: true, lightSteps: 16, lightDetMax: false, lightContact: 6 },
  medium: { cascades: 3, resolution: 64, rays: 3, interval: 8, slices: 2, steps: 8, shadowSteps: 32, contactSteps: 12, reflSteps: 40, reflHalf: true, lightSteps: 20, lightDetMax: true, lightContact: 8 },
  high: { cascades: 3, resolution: 128, rays: 6, interval: 8, slices: 2, steps: 10, shadowSteps: 48, contactSteps: 16, reflSteps: 56, reflHalf: false, lightSteps: 28, lightDetMax: true, lightContact: 12 },
  ultra: { cascades: 4, resolution: 128, rays: 8, interval: 8, slices: 3, steps: 14, shadowSteps: 64, contactSteps: 24, reflSteps: 80, reflHalf: false, lightSteps: 40, lightDetMax: true, lightContact: 16 },
};

const DEBUG_ID: Record<DebugView, number> = { none: 0, ao: 1, gi: 2, reflections: 3, shadows: 4, df: 5, radiance: 6, reflectionRaw: 7, lights: 8, lightShadows: 9 };

export interface LuminaOptions {
  quality?: QualityTier;
  /** Finest cascade voxel size in metres at 128^3 (tiers with 64^3 double it). Default 0.15. */
  voxelSize?: number;
  /** Key light. Falls back to ctx.shared 'sunDirection' / 'sunColor'. */
  sun?: DirectionalLight | Light | null;
  /** Scene to voxelise. Defaults to the first scene the pipeline renders. */
  scene?: Scene;
}

export interface LuminaStats {
  gpu: Record<string, number>;
  volumeReady: boolean;
  cascadesValid: number;
  workerMs: number;
  uploadMs: number;
  queuedJobs: number;
  triangles: number;
  proxies: number;
  /** dynamic occluders in the GPU table this frame */
  occluders: number;
  /** local lights: registered/active, packed into the GPU table, adopted three lights, emitter lights */
  lights: { total: number; packed: number; adopted: number; emitters: number };
}

function rt(w: number, h: number, opts: Partial<{ type: number; format: number; filter: number; mips: boolean; count: number }> = {}): WebGLRenderTarget {
  const t = new WebGLRenderTarget(w, h, {
    type: (opts.type ?? HalfFloatType) as typeof HalfFloatType,
    format: (opts.format ?? RGBAFormat) as typeof RGBAFormat,
    minFilter: (opts.mips ? LinearMipmapLinearFilter : opts.filter ?? NearestFilter) as typeof NearestFilter,
    magFilter: (opts.filter ?? NearestFilter) as typeof NearestFilter,
    depthBuffer: false,
    generateMipmaps: !!opts.mips,
    count: opts.count ?? 1,
  });
  return t;
}

/**
 * Lumina: hybrid screen-space + distance-field global illumination for three.js.
 * One Effect on the NextGenPipeline: prepare() lights the world volume and builds the sun
 * shadow mask (consumed by the main pass), render() does GI/AO + reflections + composite.
 */
export class Lumina implements Effect {
  readonly name = 'lumina';

  // ---- public knobs -------------------------------------------------------------------------
  readonly gi = { enabled: true, intensity: 1, radius: 2.5, thickness: 0.6, aoOnGI: 0.0 };
  readonly ao = { enabled: true, intensity: 1 };
  /**
   * Reflections. `environment`: use `scene.environment` (a cube texture, e.g. Atmos' scene probe)
   * for off-screen hits, re-aimed through the DF hit point and validated against the DF; and for
   * rays leaving the volume. `screenHits`: look DF hit points up in the lit frame when they are on
   * screen. `probePosition`: capture centre of the probe (default: ctx.shared 'envProbePosition',
   * else the camera with y >= 1.2, which is where Atmos captures).
   */
  readonly reflections = {
    enabled: true, intensity: 1, maxRoughness: 1, maxDistance: 40,
    environment: true, envIntensity: 1, screenHits: true, probePosition: null as Vector3 | null,
  };
  /** Many local lights (see lights.ts / README "Local lights"). */
  readonly lights = new LuminaLights();
  /**
   * Analytic dynamic occluders (capsules / spheres / boxes): contact AO + soft sun and local-light
   * shadows for characters, crowds and cars. See occluders.ts / README "Dynamic occluders".
   * `proxyAO`: also give the `luminaDynamic` proxies (already in the DF) analytic contact AO.
   */
  readonly occluders = new LuminaOccluders();
  proxyAO = true;
  /**
   * Temporal filtering. `useVelocity`: reproject moving objects with `ctx.velocityTexture` when the
   * pipeline provides it. `requestVelocity`: ask the pipeline to build it (costs a velocity pass;
   * off by default, Lens usually requests it anyway). `rejection`: variance-guided history restart
   * (stale history after moving shadows / reflections is dropped instead of fading out slowly).
   */
  readonly temporal = { useVelocity: true, requestVelocity: false, rejection: true };
  readonly softShadows = { enabled: true, softness: 1.2, normalBias: 1.0, startBias: 1.5 };
  readonly contactShadows = { enabled: true, length: 0.35 };
  readonly radianceVolume = { enabled: true, bounce: 1, emissive: 1 };
  /** Sky radiance used for rays that leave the volume. `auto` follows ctx.shared 'skyColor'. */
  readonly sky = { auto: true, zenith: new Color(0.35, 0.5, 0.8), horizon: new Color(0.6, 0.65, 0.7), ground: new Color(0.12, 0.11, 0.1), intensity: 1 };
  /**
   * Runtime emission multipliers for the radiance volume, indexed by `userData.luminaEmissiveGroup`
   * (1..15; group 0 is static and stays 1). Scale your material's emissiveIntensity in sync.
   */
  readonly emissiveGroups = new Float32Array(16).fill(1);
  debugView: DebugView = 'none';
  sun: DirectionalLight | Light | null;
  readonly stats: LuminaStats = { gpu: {}, volumeReady: false, cascadesValid: 0, workerMs: 0, uploadMs: 0, queuedJobs: 0, triangles: 0, proxies: 0, occluders: 0, lights: this.lights.stats };

  // ---- internals ----------------------------------------------------------------------------
  private readonly pipeline: NextGenPipeline;
  private _enabled = true;
  private _quality: QualityTier;
  private tier: TierSettings;
  private readonly voxelSize: number;
  private readonly wasmUrl: string;
  private volume: LuminaVolume | null = null;
  private scene: Scene | null = null;
  private dynamics: DynamicProxy[] = [];
  private objectBoxes = new WeakMap<Object3D, Box3>();
  private readonly profiler: GpuProfiler;
  readonly materialUniforms: LuminaMaterialUniforms;
  private readonly viewU: Record<string, IUniform>;
  private readonly worldU: Record<string, IUniform>;
  private passes: Record<string, FullscreenPass> = {};
  private width = 0;
  private height = 0;
  private hw = 0;
  private hh = 0;
  private targets: {
    mask: WebGLRenderTarget; gb: WebGLRenderTarget[]; giRaw: WebGLRenderTarget; giHist: WebGLRenderTarget[];
    giTmp: WebGLRenderTarget; giOut: WebGLRenderTarget; lit: WebGLRenderTarget[]; refl: WebGLRenderTarget;
    reflHist: WebGLRenderTarget[];
    occTiles: WebGLRenderTarget;
    occOut: WebGLRenderTarget;
    tiles: WebGLRenderTarget; visRaw: WebGLRenderTarget; visHist: WebGLRenderTarget[]; visOut: WebGLRenderTarget;
    hizA: WebGLRenderTarget; hizB: WebGLRenderTarget;
  } | null = null;
  private hizLevels = 1;
  private readonly hizOff = Array.from({ length: HIZ_MAX_LEVELS }, () => new Vector4());
  private sceneHooked: Scene | null = null;
  private sceneHookPrev: Scene['onBeforeRender'] | null = null;
  private mainCamera: unknown = null;
  private readonly probePos = new Vector3();
  private cur = 0;
  private resetHistory = true;
  private sunShadowBackup: { light: Light; cast: boolean } | null = null;
  private sunAvailable = false;
  private readonly sunDirW = new Vector3(0, 1, 0);
  private readonly sunCol = new Color(0, 0, 0);
  private readonly ambient = new Color();
  private readonly hemiSky = new Color();
  private readonly hemiGround = new Color();
  private readonly tmpV = new Vector3();
  private readonly tmpV2 = new Vector3();
  private maskActive = false;
  private readonly halfResV = new Vector2();
  /** environment-probe uniforms, shared (same objects) by the reflection and final passes */
  private readonly envU: Record<string, IUniform> = {
    tEnv: { value: null }, uEnvOn: { value: 0 }, uEnvMaxLod: { value: 0 }, uEnvFlip: { value: 1 }, uEnvIntensity: { value: 1 },
    uProbePos: { value: new Vector3() },
  };

  static async create(pipeline: NextGenPipeline, options: LuminaOptions = {}): Promise<Lumina> {
    const l = new Lumina(pipeline, options);
    try {
      await l.volume?.ready();
    } catch (e) {
      console.warn('[lumina] voxeliser unavailable, running screen-space only:', e);
      l.volume?.dispose();
      l.volume = null;
    }
    pipeline.addEffect(l);
    if (options.scene) l.setScene(options.scene);
    return l;
  }

  constructor(pipeline: NextGenPipeline, options: LuminaOptions = {}) {
    this.pipeline = pipeline;
    this._quality = options.quality ?? 'high';
    this.tier = QUALITY_TIERS[this._quality];
    this.voxelSize = options.voxelSize ?? 0.15;
    this.sun = options.sun ?? null;
    this.wasmUrl = new URL('../wasm/lumina.wasm', import.meta.url).href;
    this.profiler = new GpuProfiler(pipeline.renderer.getContext() as WebGL2RenderingContext);
    this.materialUniforms = createMaterialUniforms();

    this.viewU = {
      tDepth: { value: null },
      uProj: { value: new Matrix4() },
      uInvProj: { value: new Matrix4() },
      uView: { value: new Matrix4() },
      uInvView: { value: new Matrix4() },
      uPrevVP: { value: new Matrix4() },
      uRes: { value: new Vector2(1, 1) },
      uInvRes: { value: new Vector2(1, 1) },
      uNear: { value: 0.1 },
      uFar: { value: 1000 },
      uFrame: { value: 0 },
      uCamPos: { value: new Vector3() },
    };
    this.worldU = {
      uCasMin: { value: Array.from({ length: MAX_CASCADES }, () => new Vector4(1e9, 1e9, 1e9, 1)) },
      uCasMax: { value: Array.from({ length: MAX_CASCADES }, () => new Vector4(-1e9, -1e9, -1e9, 1)) },
      uNumProxies: { value: 0 },
      uProxyMat: { value: Array.from({ length: MAX_PROXIES }, () => new Matrix4()) },
      uProxyExt: { value: Array.from({ length: MAX_PROXIES }, () => new Vector4()) },
      uSkyZenith: { value: new Color() },
      uSkyHorizon: { value: new Color() },
      uSkyGround: { value: new Color() },
      uSunDir: { value: new Vector3(0, 1, 0) },
      uSunColor: { value: new Color(0, 0, 0) },
      uSunTan: { value: 0.02 },
      uSunOn: { value: 0 },
      uAmbient: { value: new Color() },
      uHemiSky: { value: new Color() },
      uHemiGround: { value: new Color() },
      uHasSky: { value: 1 },
      uBounce: { value: 1 },
      uEmissive: { value: 1 },
      uEmissiveGroups: { value: null as unknown as Float32Array },
      tLights: { value: this.lights.texture },
      uLightCount: { value: 0 },
      uLightDiffCount: { value: 0 },
      tLTC1: { value: null },
      tLTC2: { value: null },
      uLightsInject: { value: 0 },
      uLightIntensity: { value: 1 },
      tOcc: { value: this.occluders.texture },
      uOccCount: { value: 0 },
      uOccMask: { value: 0 },
      tOccT0: { value: null }, tOccT1: { value: null }, tOccT2: { value: null }, tOccT3: { value: null },
      uOccAODist: { value: 1 },
      uOccAOIntensity: { value: 1 },
      uOccSunLen: { value: 6 },
      uOccLightLen: { value: 3 },
      uOccSoftness: { value: 1 },
    };
    RectAreaLightTexturesLib.init();
    const ltc = RectAreaLightTexturesLib as unknown as { LTC_HALF_1: Texture; LTC_HALF_2: Texture };
    this.worldU.tLTC1.value = ltc.LTC_HALF_1;
    this.worldU.tLTC2.value = ltc.LTC_HALF_2;
    const mu0 = this.materialUniforms;
    mu0.luminaLights.value = this.lights.texture;
    mu0.luminaLTC1.value = ltc.LTC_HALF_1;
    mu0.luminaLTC2.value = ltc.LTC_HALF_2;
    this.worldU.uEmissiveGroups.value = this.emissiveGroups;
    for (let c = 0; c < MAX_CASCADES; c++) {
      this.worldU[`uDF${c}`] = { value: null };
      this.worldU[`uRad${c}`] = { value: null };
    }
    this.createVolume();
  }

  // ---- API ------------------------------------------------------------------------------------

  get enabled(): boolean {
    return this._enabled;
  }
  set enabled(v: boolean) {
    this._enabled = v;
    if (!v) {
      this.restoreMaterials();
      this.lights.restoreAll();
    }
  }

  get quality(): QualityTier {
    return this._quality;
  }
  set quality(q: QualityTier) {
    if (q === this._quality) return;
    this._quality = q;
    this.tier = QUALITY_TIERS[q];
    this.profiler.reset();
    this.disposePasses();
    this.volume?.dispose();
    this.createVolume();
    this.volume?.ready().catch(() => {
      this.volume?.dispose();
      this.volume = null;
    });
    if (this.scene) this.setScene(this.scene);
    this.resetHistory = true;
    if (this.width > 0) this.setSize(this.width, this.height);
  }

  get needsVelocity(): boolean {
    return this._enabled && this.temporal.requestVelocity;
  }

  get needsDepthPrepass(): boolean {
    return this._enabled && (this.softShadows.enabled || this.contactShadows.enabled);
  }

  /** (Re)voxelise a scene. Static meshes are voxelised once; see README for userData flags. */
  setScene(scene: Scene): void {
    this.scene = scene;
    const { scene: ex, dynamics } = extractScene(scene);
    this.dynamics = dynamics;
    this.stats.triangles = ex.triangles;
    this.volume?.setGeometry(ex.positions, ex.triMats, ex.mats);
    this.lights.buildEmitters(scene);
  }

  /**
   * Re-voxelise after edits. With an object, only the region it covers (now and when last seen)
   * is rebuilt; without, everything.
   */
  invalidate(object?: Object3D): void {
    if (!this.scene) return;
    if (!object) {
      // rebuild everything in place: cascades stay valid (stale) until the new data lands
      const { scene: ex, dynamics } = extractScene(this.scene);
      this.dynamics = dynamics;
      this.stats.triangles = ex.triangles;
      this.volume?.setGeometry(ex.positions, ex.triMats, ex.mats, 'all');
      this.lights.buildEmitters(this.scene);
      return;
    }
    const box = new Box3().setFromObject(object);
    const old = this.objectBoxes.get(object);
    this.objectBoxes.set(object, box.clone());
    if (old) box.union(old);
    const { scene: ex, dynamics } = extractScene(this.scene);
    this.dynamics = dynamics;
    if (box.isEmpty()) this.volume?.setGeometry(ex.positions, ex.triMats, ex.mats);
    else this.volume?.setGeometry(ex.positions, ex.triMats, ex.mats, { min: box.min, max: box.max });
  }

  /** Mark an object as dynamic (analytic proxy in the DF instead of voxelised). */
  setDynamic(object: Object3D, dynamic = true): void {
    object.traverse((o) => { o.userData.luminaDynamic = dynamic; });
    this.invalidate(object);
  }

  // ---- Effect ---------------------------------------------------------------------------------

  setSize(width: number, height: number): void {
    this.width = width;
    this.height = height;
    this.hw = Math.max(1, Math.ceil(width / 2));
    this.hh = Math.max(1, Math.ceil(height / 2));
    this.disposeTargets();
    const { hw, hh } = this;
    const giHist = [rt(hw, hh, { count: 2 }), rt(hw, hh, { count: 2 })];
    for (const h of giHist) {
      h.textures[1].format = RedFormat;
    }
    this.targets = {
      mask: this.tier.maskHalf ? rt(hw, hh, { format: RedFormat, type: UnsignedByteType, filter: LinearFilter })
        : rt(width, height, { format: RedFormat, type: UnsignedByteType, filter: LinearFilter }),
      gb: [rt(hw, hh, { type: FloatType }), rt(hw, hh, { type: FloatType })],
      giRaw: rt(hw, hh),
      giHist,
      giTmp: rt(hw, hh),
      giOut: rt(hw, hh),
      lit: [rt(width, height, { mips: true, filter: LinearFilter }), rt(width, height, { mips: true, filter: LinearFilter })],
      refl: this.tier.reflProbeOnly ? rt(1, 1) : this.tier.reflHalf ? rt(hw, hh) : rt(width, height),
      reflHist: this.tier.reflProbeOnly ? [rt(1, 1), rt(1, 1)] : this.tier.reflHalf
        ? [rt(hw, hh, { filter: LinearFilter }), rt(hw, hh, { filter: LinearFilter })]
        : [rt(width, height, { filter: LinearFilter }), rt(width, height, { filter: LinearFilter })],
      tiles: rt(Math.ceil(width / TILE_SIZE), Math.ceil(height / TILE_SIZE), { type: UnsignedIntType, format: RGBAIntegerFormat, count: 2 }),
      occTiles: rt(Math.ceil(width / OCC_TILE), Math.ceil(height / OCC_TILE), { type: UnsignedIntType, format: RGBAIntegerFormat, count: OCC_TILE_TARGETS }),
      occOut: rt(hw, hh, { type: UnsignedByteType }),
      visRaw: rt(hw, hh),
      visHist: [rt(hw, hh, { count: 2 }), rt(hw, hh, { count: 2 })],
      visOut: rt(hw, hh),
      ...this.makeHiZ(width, height),
    };
    for (const h of this.targets.visHist) h.textures[1].format = RedFormat;
    for (const t of [...this.targets.tiles.textures, ...this.targets.occTiles.textures]) (t as unknown as { internalFormat: string }).internalFormat = 'RGBA32UI';
    // allocate now: passes sample these even on frames where the lights path is off
    const r = this.pipeline.renderer;
    for (const t of [this.targets.tiles, this.targets.occTiles, this.targets.visOut, this.targets.hizA, this.targets.hizB]) r.initRenderTarget(t);
    const ot = this.targets.occTiles.textures;
    this.worldU.tOccT0.value = ot[0]; this.worldU.tOccT1.value = ot[1]; this.worldU.tOccT2.value = ot[2]; this.worldU.tOccT3.value = ot[3];
    this.resetHistory = true;
    this.materialUniforms.luminaMaskInvRes.value.set(1 / width, 1 / height);
  }

  prepare(ctx: FrameContext): void {
    const renderer = ctx.renderer;
    this.profiler.poll();
    if (!this.targets || this.width !== ctx.width || this.height !== ctx.height) this.setSize(ctx.width, ctx.height);
    if (!this.scene && ctx.scene) this.setScene(ctx.scene);
    this.syncView(ctx);
    this.lights.beginFrame();
    this.occluders.beginFrame();
    this.gatherSceneLights(ctx.scene);
    this.resolveSun(ctx);
    this.resolveSky(ctx);

    const wu = this.worldU;
    // local lights: resolve, pick, upload the table (before the volume relights)
    const L = this.lights;
    const nl = L.pack(ctx.cameraPosition);
    wu.uLightCount.value = nl;
    wu.uLightDiffCount.value = L.diffuseCount;
    wu.uLightsInject.value = L.enabled && L.bounce && L.diffuseCount > 0 && this.radianceVolume.enabled ? 1 : 0;
    wu.uLightIntensity.value = L.intensity;
    this.mainCamera = ctx.camera;
    this.hookScene(ctx.scene);
    this.emissiveGroups[0] = 1;
    wu.uBounce.value = this.radianceVolume.bounce;
    wu.uEmissive.value = this.radianceVolume.emissive;
    wu.uSunTan.value = Math.tan((Math.max(0.05, this.softShadows.softness) * Math.PI) / 180);

    // world volume
    const volumeOn = !!this.volume && this.radianceVolume.enabled;
    if (this.volume) {
      this.volume.update(renderer, ctx.cameraPosition);
      wu.uNumProxies.value = updateProxies(this.dynamics, wu.uProxyMat.value as Matrix4[], wu.uProxyExt.value as Vector4[], MAX_PROXIES);
      if (this.proxyAO && this.occluders.enabled) {
        const pm = wu.uProxyMat.value as Matrix4[], pe = wu.uProxyExt.value as Vector4[];
        for (let i = 0; i < (wu.uNumProxies.value as number); i++) this.occluders.stageProxy(pm[i], pe[i]);
      }
      if (volumeOn) {
        this.profiler.begin('volume');
        this.volume.updateRadiance(renderer, ctx.frame, {});
        this.profiler.end();
      }
      const vs = this.volume.stats;
      this.stats.volumeReady = vs.ready;
      this.stats.cascadesValid = vs.cascadesValid;
      this.stats.workerMs = vs.workerMs;
      this.stats.uploadMs = vs.uploadMs;
      this.stats.queuedJobs = vs.queued;
    }
    this.stats.proxies = wu.uNumProxies.value as number;

    // dynamic occluders: frustum cull + importance cut + table upload, then tile culling
    const O = this.occluders;
    const nOcc = O.pack(ctx.viewProjection, ctx.cameraPosition, this.sunDirW);
    const occMask = nOcc > 0 ? (O.ao.enabled ? 1 : 0) | (O.shadows.sun && this.sunAvailable ? 2 : 0) | (O.shadows.lights && this.lights.enabled ? 4 : 0) : 0;
    wu.uOccCount.value = occMask ? nOcc : 0;
    wu.uOccMask.value = occMask;
    wu.uOccAODist.value = O.ao.distance;
    wu.uOccAOIntensity.value = O.ao.intensity;
    wu.uOccSunLen.value = O.shadows.sunLength;
    wu.uOccLightLen.value = O.shadows.lightLength;
    wu.uOccSoftness.value = O.shadows.softness;
    this.stats.occluders = occMask ? nOcc : 0;
    if (occMask) {
      const oc = this.getPass('occCull', () => OCC_CULL_FRAG, {});
      this.viewU.tDepth.value = ctx.depthTexture;
      this.profiler.begin('occluders');
      oc.render(renderer, this.targets!.occTiles);
      this.profiler.end();
    }

    // shadow mask
    const dfShadows = this.softShadows.enabled && this.sunAvailable && !!this.volume?.stats.ready;
    const contact = this.contactShadows.enabled && this.sunAvailable;
    this.maskActive = dfShadows || contact || (occMask & 2) !== 0;
    if (this.maskActive && ctx.depthIsCurrent) {
      const pass = this.getPass('shadow', () => shadowMaskFrag(this.volume ? this.tier.cascades : 0, this.tier.shadowSteps, this.tier.contactSteps), {
        uDFOn: { value: 0 }, uContactOn: { value: 0 }, uContactLen: { value: 0.3 }, uNormalBias: { value: 1 }, uStartBias: { value: 1.5 },
      });
      const u = pass.uniforms;
      u.uDFOn.value = dfShadows ? 1 : 0;
      u.uContactOn.value = contact ? 1 : 0;
      u.uContactLen.value = this.contactShadows.length;
      u.uNormalBias.value = this.softShadows.normalBias;
      u.uStartBias.value = this.softShadows.startBias;
      this.viewU.tDepth.value = ctx.depthTexture;
      this.profiler.begin('shadows');
      pass.render(renderer, this.targets!.mask);
      this.profiler.end();
    } else this.maskActive = false;

    // material uniforms for the main pass
    const mu = this.materialUniforms;
    mu.luminaMask.value = this.targets!.mask.texture;
    mu.luminaMaskOn.value = this.maskActive ? 1 : 0;
    mu.luminaSunView.value.copy(this.sunDirW).transformDirection(ctx.view);
    mu.luminaAmbient.value = this.gi.enabled || this.ao.enabled ? 0 : 1;
    mu.luminaSpec.value = this.reflections.enabled ? 0 : 1;
    mu.luminaLightCount.value = nl;
    mu.luminaLightIntensity.value = L.intensity;
    mu.luminaFwdTransparent.value = L.enabled && L.forward && nl > 0 ? 1 : 0;
    this.setSunShadowMap(!dfShadows);
  }

  render(ctx: FrameContext, input: Texture, output: WebGLRenderTarget): void {
    const renderer = ctx.renderer;
    const T = this.targets!;
    this.syncView(ctx);
    this.viewU.tDepth.value = ctx.depthTexture;
    const prev = this.cur;
    const cur = 1 - this.cur;
    this.cur = cur;
    const nCas = this.volume ? this.tier.cascades : 0;
    const worldOn = this.volume?.stats.ready && this.radianceVolume.enabled ? 1 : 0;
    const halfRes = this.halfResV.set(this.hw, this.hh);
    const giOn = this.gi.enabled;
    const aoOn = this.ao.enabled;
    // shared motion vectors (core velocity buffer) when some effect asked for them: object motion
    // reprojects through them; without, temporal passes use camera reprojection + rejection only
    const velCtx = ctx as FrameContext & { velocityTexture?: Texture | null; velocityIsCurrent?: boolean };
    const vel = this.temporal.useVelocity && velCtx.velocityTexture && velCtx.velocityIsCurrent !== false ? velCtx.velocityTexture : null;

    // 1. half-res depth + normals
    const gbPass = this.getPass('gb', () => GB_DOWN_FRAG, { tNormal: { value: null }, uHasNormal: { value: 0 } });
    gbPass.uniforms.tNormal.value = ctx.normalTexture;
    gbPass.uniforms.uHasNormal.value = ctx.normalTexture ? 1 : 0;
    this.profiler.begin('gbuffer');
    gbPass.render(renderer, T.gb[cur]);
    this.profiler.end();

    // 1b. local lights: tile light lists, stochastic DF visibility (half res), temporal + spatial
    const L = this.lights;
    const lightsOn = L.enabled && L.count > 0 && !!ctx.normalTexture;
    const lightShadowOn = lightsOn && L.shadows.enabled && this.tier.lightShadows !== false;
    if (lightsOn) {
      const tc = this.getPass('tileCull', () => TILE_CULL_FRAG, { tGB: { value: null }, uHalfRes: { value: new Vector2() } });
      tc.uniforms.tGB.value = T.gb[cur].texture;
      (tc.uniforms.uHalfRes.value as Vector2).copy(halfRes);
      this.profiler.begin('lights');
      tc.render(renderer, T.tiles);
      if (lightShadowOn) {
        const tier = this.tier;
        const ls = this.getPass('lightSample', () => lightSampleFrag(nCas, tier.lightSteps, tier.lightDetMax, Math.max(tier.lightContact, 1)), {
          tGB: { value: null }, tNormal: { value: null }, tAlbedo: { value: null }, tTiles0: { value: null }, tTiles1: { value: null },
          uShadowOn: { value: 1 }, uWorldOn: { value: 0 }, uContactOn: { value: 0 }, uContactLen: { value: 0.25 }, uSSLen: { value: 1.5 }, uSoftness: { value: 1 },
        });
        const lu = ls.uniforms;
        lu.tGB.value = T.gb[cur].texture;
        lu.tNormal.value = ctx.normalTexture;
        lu.tAlbedo.value = ctx.albedoTexture;
        lu.tTiles0.value = T.tiles.textures[0];
        lu.tTiles1.value = T.tiles.textures[1];
        lu.uWorldOn.value = worldOn;
        lu.uContactOn.value = L.shadows.contact && tier.lightContact > 0 ? 1 : 0;
        lu.uContactLen.value = L.shadows.contactLength;
        lu.uSSLen.value = L.shadows.screenLength;
        lu.uSoftness.value = L.shadows.softness;
        ls.render(renderer, T.visRaw);
        const vt = this.getPass('visTemporal', () => TEMPORAL_FRAG, {
          tCur: { value: null }, tGB: { value: null }, tGBPrev: { value: null }, tHist: { value: null }, tHistAge: { value: null },
          uHalfRes: { value: new Vector2() }, uMaxAge: { value: 16 }, uClamp: { value: 2.0 }, uReset: { value: 0 },
          tVel: { value: null }, uVelOn: { value: 0 }, uReject: { value: 1 },
        });
        const vu = vt.uniforms;
        vu.tVel.value = vel;
        vu.uVelOn.value = vel ? 1 : 0;
        vu.uReject.value = this.temporal.rejection ? 1 : 0;
        vu.tCur.value = T.visRaw.texture;
        vu.tGB.value = T.gb[cur].texture;
        vu.tGBPrev.value = T.gb[prev].texture;
        vu.tHist.value = T.visHist[prev].textures[0];
        vu.tHistAge.value = T.visHist[prev].textures[1];
        (vu.uHalfRes.value as Vector2).copy(halfRes);
        vu.uReset.value = this.resetHistory ? 1 : 0;
        vt.render(renderer, T.visHist[cur]);
        const vs = this.getPass('visSpatial', () => SPATIAL_FRAG, {
          tIn: { value: null }, tGB: { value: null }, tAge: { value: null }, uHalfRes: { value: new Vector2() }, uStep: { value: 1 },
        });
        const su = vs.uniforms;
        su.tIn.value = T.visHist[cur].textures[0];
        su.tGB.value = T.gb[cur].texture;
        su.tAge.value = T.visHist[cur].textures[1];
        (su.uHalfRes.value as Vector2).copy(halfRes);
        vs.render(renderer, T.visOut);
      }
      this.profiler.end();
    }

    // 1c. dynamic occluders: contact AO + local-light occluder shadows (half res, deterministic)
    const occOn = (this.worldU.uOccMask.value as number) !== 0 && (this.worldU.uOccCount.value as number) > 0;
    if (occOn) {
      const op = this.getPass('occ', () => OCC_PASS_FRAG, { tGB: { value: null }, uLightsOn: { value: 0 }, tTiles0: { value: null }, tTiles1: { value: null } });
      op.uniforms.tGB.value = T.gb[cur].texture;
      op.uniforms.tTiles0.value = T.tiles.textures[0];
      op.uniforms.tTiles1.value = T.tiles.textures[1];
      op.uniforms.uLightsOn.value = lightsOn ? 1 : 0;
      this.profiler.begin('occluders');
      op.render(renderer, T.occOut);
      this.profiler.end();
    }

    // 2-4. GI + AO
    if (giOn || aoOn) {
      const ss = this.getPass('ssgi', () => ssgiFrag(nCas, this.tier.slices, this.tier.steps, this.tier.giTraceSteps ?? 32), {
        tGB: { value: null }, tLit: { value: null }, uHalfRes: { value: new Vector2() }, uRadius: { value: 2 }, uMaxRadiusPx: { value: 200 },
        uThickness: { value: 0.5 }, uWorldOn: { value: 0 }, uSkyOn: { value: 1 }, uSSOn: { value: 1 },
      });
      const u = ss.uniforms;
      u.tGB.value = T.gb[cur].texture;
      u.tLit.value = T.lit[prev].texture;
      (u.uHalfRes.value as Vector2).copy(halfRes);
      u.uRadius.value = this.gi.radius;
      u.uMaxRadiusPx.value = 0.25 * this.height;
      u.uThickness.value = this.gi.thickness;
      u.uWorldOn.value = giOn ? worldOn : 0;
      this.profiler.begin('ssgi');
      ss.render(renderer, T.giRaw);
      this.profiler.end();

      const tp = this.getPass('temporal', () => TEMPORAL_FRAG, {
        tCur: { value: null }, tGB: { value: null }, tGBPrev: { value: null }, tHist: { value: null }, tHistAge: { value: null },
        uHalfRes: { value: new Vector2() }, uMaxAge: { value: 24 }, uClamp: { value: 2.5 }, uReset: { value: 0 },
        tVel: { value: null }, uVelOn: { value: 0 }, uReject: { value: 1 },
      });
      const tu = tp.uniforms;
      tu.tVel.value = vel;
      tu.uVelOn.value = vel ? 1 : 0;
      tu.uReject.value = this.temporal.rejection ? 1 : 0;
      tu.tCur.value = T.giRaw.texture;
      tu.tGB.value = T.gb[cur].texture;
      tu.tGBPrev.value = T.gb[prev].texture;
      tu.tHist.value = T.giHist[prev].textures[0];
      tu.tHistAge.value = T.giHist[prev].textures[1];
      (tu.uHalfRes.value as Vector2).copy(halfRes);
      tu.uReset.value = this.resetHistory ? 1 : 0;
      this.profiler.begin('gi-temporal');
      tp.render(renderer, T.giHist[cur]);
      const sp = this.getPass('spatial', () => SPATIAL_FRAG, {
        tIn: { value: null }, tGB: { value: null }, tAge: { value: null }, uHalfRes: { value: new Vector2() }, uStep: { value: 1 },
      });
      const su = sp.uniforms;
      su.tGB.value = T.gb[cur].texture;
      su.tAge.value = T.giHist[cur].textures[1];
      (su.uHalfRes.value as Vector2).copy(halfRes);
      su.tIn.value = T.giHist[cur].textures[0];
      su.uStep.value = 1;
      if ((this.tier.spatial ?? 2) >= 2) {
        sp.render(renderer, T.giTmp);
        su.tIn.value = T.giTmp.texture;
        su.uStep.value = 2;
      }
      sp.render(renderer, T.giOut);
      this.profiler.end();
    }

    // 5. diffuse composite -> lit[cur] (mipmapped: SSR cone source + next frame's GI source)
    const dc = this.getPass('diffuse', () => DIFFUSE_COMPOSITE_FRAG, {
      tInput: { value: null }, tNormal: { value: null }, tAlbedo: { value: null }, tGI: { value: null }, tGB: { value: null },
      uHalfRes: { value: new Vector2() }, uGIOn: { value: 1 }, uAOOn: { value: 1 }, uGIIntensity: { value: 1 }, uAOIntensity: { value: 1 },
      uAOOnGI: { value: 0 }, uIndirectOn: { value: 1 },
      tVis: { value: null }, tTiles0: { value: null }, tTiles1: { value: null }, uLightsOn: { value: 0 }, uLightShadowOn: { value: 0 }, uLightDebug: { value: 0 },
      tOccOut: { value: null }, uOccOn: { value: 0 },
    });
    const du = dc.uniforms;
    du.tOccOut.value = T.occOut.texture;
    du.uOccOn.value = occOn ? 1 : 0;
    du.tInput.value = input;
    du.tNormal.value = ctx.normalTexture;
    du.tAlbedo.value = ctx.albedoTexture;
    du.tGI.value = T.giOut.texture;
    du.tGB.value = T.gb[cur].texture;
    (du.uHalfRes.value as Vector2).copy(halfRes);
    du.uGIOn.value = giOn ? 1 : 0;
    du.uAOOn.value = aoOn ? 1 : 0;
    du.uGIIntensity.value = this.gi.intensity;
    du.uAOIntensity.value = this.ao.intensity;
    du.uAOOnGI.value = this.gi.aoOnGI;
    du.uIndirectOn.value = (giOn || aoOn) && ctx.normalTexture ? 1 : 0;
    du.tVis.value = T.visOut.texture;
    du.tTiles0.value = T.tiles.textures[0];
    du.tTiles1.value = T.tiles.textures[1];
    du.uLightsOn.value = lightsOn ? 1 : 0;
    du.uLightShadowOn.value = lightShadowOn ? 1 : 0;
    du.uLightDebug.value = DEBUG_ID[this.debugView] === 8 ? 1 : 0;
    this.profiler.begin('composite');
    dc.render(renderer, T.lit[cur]);
    this.profiler.end();

    // 6. reflections
    const reflOn = this.reflections.enabled && !!ctx.normalTexture;
    const probeOnly = !!this.tier.reflProbeOnly;
    // environment probe (scene.environment cube): off-screen fallback of the tracer, or the whole
    // reflection on probe-only tiers
    const env = ctx.scene.environment as (CubeTexture & { isRenderTargetTexture?: boolean }) | null;
    const envOn = this.reflections.environment && !!env && !!env.isCubeTexture;
    const eu = this.envU;
    eu.uEnvOn.value = envOn ? 1 : 0;
    eu.tEnv.value = envOn ? env : null;
    if (envOn) {
      const img = env.image as Array<{ width?: number }> | { width?: number } | undefined;
      const size = (Array.isArray(img) ? img[0]?.width : img?.width) ?? 128;
      eu.uEnvMaxLod.value = env.mipmaps && env.mipmaps.length > 1 ? env.mipmaps.length - 1 : Math.max(0, Math.log2(size) - 2);
      eu.uEnvFlip.value = env.isRenderTargetTexture ? 1 : -1;
      eu.uEnvIntensity.value = this.reflections.envIntensity;
      const pp = this.reflections.probePosition ?? (ctx.shared.get('envProbePosition') as Vector3 | undefined);
      if (pp) this.probePos.copy(pp);
      else { this.probePos.copy(ctx.cameraPosition); this.probePos.y = Math.max(this.probePos.y, 1.2); }
      (eu.uProbePos.value as Vector3).copy(this.probePos);
    }
    if (reflOn && !probeOnly) {
      // hi-Z pyramid of 1/depth
      this.profiler.begin('reflections');
      const hb = this.getPass('hiz', () => HIZ_BUILD_FRAG, {
        tSrc: { value: null }, uSrcOff: { value: new Vector4() }, uDstOff: { value: new Vector4() }, uFromDepth: { value: 1 },
      });
      for (let k = 1; k < this.hizLevels; k++) {
        const dst = k & 1 ? T.hizA : T.hizB;
        const sl = k - 1;
        hb.uniforms.tSrc.value = sl === 0 ? ctx.depthTexture : sl & 1 ? T.hizA.texture : T.hizB.texture;
        (hb.uniforms.uSrcOff.value as Vector4).copy(this.hizOff[sl]);
        (hb.uniforms.uDstOff.value as Vector4).copy(this.hizOff[k]);
        hb.uniforms.uFromDepth.value = sl === 0 ? 1 : 0;
        const o = this.hizOff[k];
        dst.viewport.set(o.x, o.y, o.z, o.w);
        hb.render(renderer, dst);
      }
      T.hizA.viewport.set(0, 0, T.hizA.width, T.hizA.height);
      T.hizB.viewport.set(0, 0, T.hizB.width, T.hizB.height);

      const rp = this.getPass('refl', () => reflectionFrag(nCas, this.tier.reflSteps, this.tier.reflHalf), {
        tNormal: { value: null }, tLit: { value: null }, uMaxRough: { value: 1 }, uMaxDist: { value: 40 }, uWorldOn: { value: 0 },
        uSkyOn: { value: 1 }, uLitSize: { value: new Vector2() },
        tHizA: { value: null }, tHizB: { value: null }, uHizOff: { value: this.hizOff }, uHizLevels: { value: 1 },
        ...this.envU, uScreenHitOn: { value: 1 },
      });
      const ru = rp.uniforms;
      ru.tHizA.value = T.hizA.texture;
      ru.tHizB.value = T.hizB.texture;
      ru.uHizLevels.value = this.hizLevels;
      ru.uScreenHitOn.value = this.reflections.screenHits ? 1 : 0;
      ru.tNormal.value = ctx.normalTexture;
      ru.tLit.value = T.lit[cur].texture;
      ru.uMaxRough.value = this.reflections.maxRoughness;
      ru.uMaxDist.value = this.reflections.maxDistance;
      ru.uWorldOn.value = worldOn;
      (ru.uLitSize.value as Vector2).set(this.width, this.height);
      rp.render(renderer, T.refl);
      const rtp = this.getPass('reflTemporal', () => REFL_TEMPORAL_FRAG, {
        tCur: { value: null }, tHist: { value: null }, tNormal: { value: null }, uReflRes: { value: new Vector2() },
        uHalf: { value: 0 }, uReset: { value: 0 }, uBlend: { value: 0.25 }, tVel: { value: null }, uVelOn: { value: 0 }, uReject: { value: 1 },
      });
      const tu = rtp.uniforms;
      tu.tVel.value = vel;
      tu.uVelOn.value = vel ? 1 : 0;
      tu.uReject.value = this.temporal.rejection ? 1 : 0;
      tu.tCur.value = T.refl.texture;
      tu.tHist.value = T.reflHist[prev].texture;
      tu.tNormal.value = ctx.normalTexture;
      (tu.uReflRes.value as Vector2).set(T.refl.width, T.refl.height);
      tu.uHalf.value = this.tier.reflHalf ? 1 : 0;
      tu.uReset.value = this.resetHistory ? 1 : 0;
      rtp.render(renderer, T.reflHist[cur]);
      this.profiler.end();
    }

    // 7. final composite / debug
    const dbg = DEBUG_ID[this.debugView];
    if ((dbg === 5 || dbg === 6) && this.volume) {
      const vp = this.getPass('volDebug', () => volumeDebugFrag(this.tier.cascades), { uMode: { value: 0 } });
      vp.uniforms.uMode.value = dbg === 5 ? 0 : 1;
      vp.render(renderer, output);
    } else {
      const fp = this.getPass('final', () => FINAL_COMPOSITE_FRAG, {
        tLit: { value: null }, tNormal: { value: null }, tAlbedo: { value: null }, tRefl: { value: null }, tGI: { value: null },
        tGB: { value: null }, tMask: { value: null }, tVis: { value: null }, uHalfRes: { value: new Vector2() }, uReflOn: { value: 0 }, uReflHalf: { value: 0 },
        uReflIntensity: { value: 1 }, uMaxRough: { value: 1 }, uAOOn: { value: 1 }, uGIOn: { value: 1 }, uDebug: { value: 0 },
        uReflProbe: { value: 0 }, ...this.envU,
      });
      const fu = fp.uniforms;
      fu.tLit.value = T.lit[cur].texture;
      fu.tNormal.value = ctx.normalTexture;
      fu.tAlbedo.value = ctx.albedoTexture;
      fu.tRefl.value = T.reflHist[cur].texture;
      fu.tGI.value = T.giOut.texture;
      fu.tGB.value = T.gb[cur].texture;
      fu.tMask.value = T.mask.texture;
      fu.tVis.value = T.visOut.texture;
      (fu.uHalfRes.value as Vector2).copy(halfRes);
      fu.uReflOn.value = reflOn ? 1 : 0;
      fu.uReflHalf.value = this.tier.reflHalf ? 1 : 0;
      fu.uReflProbe.value = probeOnly ? 1 : 0;
      fu.uReflIntensity.value = this.reflections.intensity;
      fu.uMaxRough.value = this.reflections.maxRoughness;
      fu.uAOOn.value = aoOn ? 1 : 0;
      fu.uGIOn.value = giOn ? 1 : 0;
      fu.uDebug.value = dbg === 4 && !this.maskActive ? 0 : dbg === 9 && !lightShadowOn ? 0 : dbg;
      this.profiler.begin('final');
      fp.render(renderer, output);
      this.profiler.end();
    }
    this.resetHistory = false;
    this.stats.gpu = this.profiler.results;
  }

  dispose(): void {
    this.unhookScene();
    this.lights.dispose();
    this.occluders.dispose();
    this.restoreMaterials();
    this.disposePasses();
    this.disposeTargets();
    this.volume?.dispose();
    this.volume = null;
    this.profiler.dispose();
  }

  // ---- internals ------------------------------------------------------------------------------

  private createVolume(): void {
    const t = this.tier;
    this.volume = new LuminaVolume(
      {
        cascades: t.cascades,
        resolution: t.resolution,
        voxelSize: this.voxelSize * (128 / t.resolution),
        rays: t.rays,
        interval: t.interval,
      },
      this.wasmUrl,
      this.worldU,
    );
  }

  private getPass(key: string, frag: () => string, own: Record<string, IUniform>): FullscreenPass {
    let p = this.passes[key];
    if (!p) {
      p = new FullscreenPass({ fragmentShader: frag(), uniforms: { ...this.viewU, ...this.worldU, ...own } });
      this.passes[key] = p;
    }
    return p;
  }

  private disposePasses(): void {
    for (const k in this.passes) this.passes[k].dispose();
    this.passes = {};
  }

  private disposeTargets(): void {
    if (!this.targets) return;
    const T = this.targets;
    [T.mask, ...T.gb, T.giRaw, ...T.giHist, T.giTmp, T.giOut, ...T.lit, T.refl, ...T.reflHist, T.tiles, T.occTiles, T.occOut, T.visRaw, ...T.visHist, T.visOut, T.hizA, T.hizB].forEach((t) => t.dispose());
    this.targets = null;
  }

  private syncView(ctx: FrameContext): void {
    const v = this.viewU;
    (v.uProj.value as Matrix4).copy(ctx.projection);
    (v.uInvProj.value as Matrix4).copy(ctx.invProjection);
    (v.uView.value as Matrix4).copy(ctx.view);
    (v.uInvView.value as Matrix4).copy(ctx.invView);
    (v.uPrevVP.value as Matrix4).copy(ctx.prevViewProjection);
    (v.uRes.value as Vector2).set(ctx.width, ctx.height);
    (v.uInvRes.value as Vector2).set(1 / ctx.width, 1 / ctx.height);
    v.uNear.value = ctx.near;
    v.uFar.value = ctx.far;
    v.uFrame.value = ctx.frame % 1024;
    (v.uCamPos.value as Vector3).copy(ctx.cameraPosition);
  }

  /** traverseVisible visitor (allocated once): patches materials, sums ambient / hemisphere lights. */
  private readonly visitSceneObject = (o: Object3D): void => {
    const mu = this.materialUniforms;
    const mesh = o as Mesh;
    if ((mesh as unknown as { isMesh?: boolean }).isMesh) {
      const m = mesh.material as Material | Material[];
      if (Array.isArray(m)) for (const x of m) patchMaterialForLumina(x, mu);
      else if (m) patchMaterialForLumina(m, mu);
    } else if ((o as AmbientLight).isAmbientLight) {
      const a = o as AmbientLight;
      this.ambient.r += a.color.r * a.intensity; this.ambient.g += a.color.g * a.intensity; this.ambient.b += a.color.b * a.intensity;
    } else if ((o as HemisphereLight).isHemisphereLight) {
      const h = o as HemisphereLight;
      this.hemiSky.r += h.color.r * h.intensity; this.hemiSky.g += h.color.g * h.intensity; this.hemiSky.b += h.color.b * h.intensity;
      this.hemiGround.r += h.groundColor.r * h.intensity; this.hemiGround.g += h.groundColor.g * h.intensity; this.hemiGround.b += h.groundColor.b * h.intensity;
    } else if ((o as Light).isLight) {
      this.lights.visitThreeLight(o as Light);
    }
    const ud = o.userData;
    if (ud.luminaOccluder !== undefined || ud.luminaOccluders !== undefined) this.occluders.visit(o);
  };

  /**
   * Opaque materials evaluate Lumina's lights forward only in renders from other cameras (probe
   * captures): the main pass gets them deferred. A chained scene.onBeforeRender flips the uniform.
   */
  private readonly onSceneRender = (renderer: unknown, scene: Scene, camera: unknown, target: unknown): void => {
    const prev = this.sceneHookPrev as unknown as ((...a: unknown[]) => void) | null;
    prev?.call(scene, renderer, scene, camera, target);
    const L = this.lights;
    this.materialUniforms.luminaFwdOpaque.value = this._enabled && L.enabled && L.forward && L.count > 0 && camera !== this.mainCamera ? 1 : 0;
  };

  private hookScene(scene: Scene): void {
    if (this.sceneHooked === scene) return;
    this.unhookScene();
    this.sceneHooked = scene;
    this.sceneHookPrev = scene.onBeforeRender;
    scene.onBeforeRender = this.onSceneRender as unknown as Scene['onBeforeRender'];
  }

  private unhookScene(): void {
    const sc = this.sceneHooked;
    if (!sc) return;
    if (sc.onBeforeRender === (this.onSceneRender as unknown)) sc.onBeforeRender = this.sceneHookPrev!;
    this.sceneHooked = null;
    this.sceneHookPrev = null;
    this.materialUniforms.luminaFwdOpaque.value = 0;
  }

  /** Hi-Z atlases: odd levels in A (width W/2), even levels >= 2 in B (width W/4), stacked in y. */
  private makeHiZ(width: number, height: number): { hizA: WebGLRenderTarget; hizB: WebGLRenderTarget } {
    let yA = 0, yB = 0, levels = 1;
    this.hizOff[0].set(0, 0, width, height);
    for (let k = 1; k < HIZ_MAX_LEVELS; k++) {
      const w = Math.max(1, Math.ceil(width / 2 ** k)), h = Math.max(1, Math.ceil(height / 2 ** k));
      if (k & 1) { this.hizOff[k].set(0, yA, w, h); yA += h; } else { this.hizOff[k].set(0, yB, w, h); yB += h; }
      levels = k + 1;
      if (w <= 2 && h <= 2) break;
    }
    this.hizLevels = levels;
    const a = rt(Math.max(1, Math.ceil(width / 2)), Math.max(1, yA), { type: FloatType, format: RedFormat });
    const b = rt(Math.max(1, Math.ceil(width / 4)), Math.max(1, yB), { type: FloatType, format: RedFormat });
    return { hizA: a, hizB: b };
  }

  private gatherSceneLights(scene: Scene): void {
    this.ambient.setRGB(0, 0, 0);
    this.hemiSky.setRGB(0, 0, 0);
    this.hemiGround.setRGB(0, 0, 0);
    scene.traverseVisible(this.visitSceneObject);
    // three's ambient "colour" is irradiance; Lumina works in mean radiance (= E / pi)
    const s = 1 / Math.PI;
    (this.worldU.uAmbient.value as Color).copy(this.ambient).multiplyScalar(s);
    (this.worldU.uHemiSky.value as Color).copy(this.hemiSky).multiplyScalar(s);
    (this.worldU.uHemiGround.value as Color).copy(this.hemiGround).multiplyScalar(s);
  }

  private resolveSun(ctx: FrameContext): void {
    const sun = this.sun as (Light & { target?: Object3D; isDirectionalLight?: boolean; isSunLight?: boolean }) | null;
    let ok = false;
    if (sun && sun.visible !== false && sun.intensity > 0) {
      sun.updateWorldMatrix(true, false);
      this.tmpV.setFromMatrixPosition(sun.matrixWorld);
      if (sun.target && !sun.isSunLight) {
        sun.target.updateWorldMatrix(true, false);
        this.tmpV.sub(this.tmpV2.setFromMatrixPosition(sun.target.matrixWorld));
      }
      if (this.tmpV.lengthSq() > 1e-8) {
        this.sunDirW.copy(this.tmpV).normalize();
        this.sunCol.copy(sun.color).multiplyScalar(sun.intensity);
        ok = true;
      }
    } else if (!sun) {
      const d = ctx.shared.get('sunDirection') as Vector3 | undefined;
      const c = ctx.shared.get('sunColor') as Color | undefined;
      if (d && c) {
        this.sunDirW.copy(d).normalize();
        this.sunCol.copy(c);
        ok = Math.max(c.r, c.g, c.b) > 0;
      }
    }
    this.sunAvailable = ok;
    (this.worldU.uSunDir.value as Vector3).copy(this.sunDirW);
    (this.worldU.uSunColor.value as Color).copy(ok ? this.sunCol : this.tmpColorBlack());
    this.worldU.uSunOn.value = ok ? 1 : 0;
  }

  private readonly black = new Color(0, 0, 0);
  private tmpColorBlack(): Color {
    return this.black;
  }

  private resolveSky(ctx: FrameContext): void {
    const s = this.sky;
    const z = this.worldU.uSkyZenith.value as Color;
    const h = this.worldU.uSkyHorizon.value as Color;
    const g = this.worldU.uSkyGround.value as Color;
    const shared = s.auto ? (ctx.shared.get('skyColor') as Color | undefined) : undefined;
    if (shared) {
      z.copy(shared).multiplyScalar(s.intensity);
      h.copy(shared).multiplyScalar(s.intensity * 1.15);
      g.copy(shared).multiplyScalar(s.intensity * 0.3);
    } else {
      z.copy(s.zenith).multiplyScalar(s.intensity);
      h.copy(s.horizon).multiplyScalar(s.intensity);
      g.copy(s.ground).multiplyScalar(s.intensity);
    }
  }

  /** While Lumina's DF shadows are active the key light's shadow map is redundant: switch it off. */
  private setSunShadowMap(useThree: boolean): void {
    const sun = this.sun;
    if (!sun) return;
    if (this.sunShadowBackup && this.sunShadowBackup.light !== sun) this.restoreSunShadow();
    if (!useThree) {
      if (!this.sunShadowBackup) this.sunShadowBackup = { light: sun, cast: sun.castShadow };
      sun.castShadow = false;
    } else this.restoreSunShadow();
  }

  private restoreSunShadow(): void {
    if (!this.sunShadowBackup) return;
    this.sunShadowBackup.light.castShadow = this.sunShadowBackup.cast;
    this.sunShadowBackup = null;
  }

  private restoreMaterials(): void {
    const mu = this.materialUniforms;
    mu.luminaMaskOn.value = 0;
    mu.luminaAmbient.value = 1;
    mu.luminaSpec.value = 1;
    this.restoreSunShadow();
  }
}
