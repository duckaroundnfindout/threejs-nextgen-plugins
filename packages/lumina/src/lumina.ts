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
  UnsignedByteType,
  Vector2,
  Vector3,
  Vector4,
  WebGLRenderTarget,
} from 'three';
import type { DirectionalLight, IUniform, Light, Material, Mesh, Object3D, Scene, Texture } from 'three';
import { FullscreenPass, type Effect, type FrameContext, type NextGenPipeline } from '@threejs-nextgen/core';
import {
  DIFFUSE_COMPOSITE_FRAG,
  FINAL_COMPOSITE_FRAG,
  GB_DOWN_FRAG,
  REFL_TEMPORAL_FRAG,
  MAX_CASCADES,
  MAX_PROXIES,
  SPATIAL_FRAG,
  TEMPORAL_FRAG,
  reflectionFrag,
  shadowMaskFrag,
  ssgiFrag,
  volumeDebugFrag,
} from './glsl';
import { createMaterialUniforms, patchMaterialForLumina, type LuminaMaterialUniforms } from './material-patch';
import { GpuProfiler } from './profiler';
import { extractScene, updateProxies, type DynamicProxy } from './scene-extract';
import { LuminaVolume } from './volume';

export type QualityTier = 'low' | 'medium' | 'high' | 'ultra';
export type DebugView = 'none' | 'ao' | 'gi' | 'reflections' | 'shadows' | 'df' | 'radiance' | 'reflectionRaw';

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
}

export const QUALITY_TIERS: Record<QualityTier, TierSettings> = {
  low: { cascades: 2, resolution: 64, rays: 2, interval: 16, slices: 1, steps: 6, shadowSteps: 24, contactSteps: 8, reflSteps: 16, reflHalf: true },
  medium: { cascades: 3, resolution: 64, rays: 3, interval: 8, slices: 2, steps: 8, shadowSteps: 32, contactSteps: 12, reflSteps: 24, reflHalf: true },
  high: { cascades: 3, resolution: 128, rays: 6, interval: 8, slices: 2, steps: 10, shadowSteps: 48, contactSteps: 16, reflSteps: 40, reflHalf: false },
  ultra: { cascades: 4, resolution: 128, rays: 8, interval: 8, slices: 3, steps: 14, shadowSteps: 64, contactSteps: 24, reflSteps: 64, reflHalf: false },
};

const DEBUG_ID: Record<DebugView, number> = { none: 0, ao: 1, gi: 2, reflections: 3, shadows: 4, df: 5, radiance: 6, reflectionRaw: 7 };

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
  readonly reflections = { enabled: true, intensity: 1, maxRoughness: 1, maxDistance: 40 };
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
  readonly stats: LuminaStats = { gpu: {}, volumeReady: false, cascadesValid: 0, workerMs: 0, uploadMs: 0, queuedJobs: 0, triangles: 0, proxies: 0 };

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
  } | null = null;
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
    };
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
    if (!v) this.restoreMaterials();
  }

  get quality(): QualityTier {
    return this._quality;
  }
  set quality(q: QualityTier) {
    if (q === this._quality) return;
    this._quality = q;
    this.tier = QUALITY_TIERS[q];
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
      mask: rt(width, height, { format: RedFormat, type: UnsignedByteType, filter: LinearFilter }),
      gb: [rt(hw, hh, { type: FloatType }), rt(hw, hh, { type: FloatType })],
      giRaw: rt(hw, hh),
      giHist,
      giTmp: rt(hw, hh),
      giOut: rt(hw, hh),
      lit: [rt(width, height, { mips: true, filter: LinearFilter }), rt(width, height, { mips: true, filter: LinearFilter })],
      refl: this.tier.reflHalf ? rt(hw, hh) : rt(width, height),
      reflHist: this.tier.reflHalf
        ? [rt(hw, hh, { filter: LinearFilter }), rt(hw, hh, { filter: LinearFilter })]
        : [rt(width, height, { filter: LinearFilter }), rt(width, height, { filter: LinearFilter })],
    };
    this.resetHistory = true;
    this.materialUniforms.luminaMaskInvRes.value.set(1 / width, 1 / height);
  }

  prepare(ctx: FrameContext): void {
    const renderer = ctx.renderer;
    this.profiler.poll();
    if (!this.targets || this.width !== ctx.width || this.height !== ctx.height) this.setSize(ctx.width, ctx.height);
    if (!this.scene && ctx.scene) this.setScene(ctx.scene);
    this.syncView(ctx);
    this.gatherSceneLights(ctx.scene);
    this.resolveSun(ctx);
    this.resolveSky(ctx);

    const wu = this.worldU;
    this.emissiveGroups[0] = 1;
    wu.uBounce.value = this.radianceVolume.bounce;
    wu.uEmissive.value = this.radianceVolume.emissive;
    wu.uSunTan.value = Math.tan((Math.max(0.05, this.softShadows.softness) * Math.PI) / 180);

    // world volume
    const volumeOn = !!this.volume && this.radianceVolume.enabled;
    if (this.volume) {
      this.volume.update(renderer, ctx.cameraPosition);
      wu.uNumProxies.value = updateProxies(this.dynamics, wu.uProxyMat.value as Matrix4[], wu.uProxyExt.value as Vector4[], MAX_PROXIES);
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

    // shadow mask
    const dfShadows = this.softShadows.enabled && this.sunAvailable && !!this.volume?.stats.ready;
    const contact = this.contactShadows.enabled && this.sunAvailable;
    this.maskActive = dfShadows || contact;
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
    const halfRes = new Vector2(this.hw, this.hh);
    const giOn = this.gi.enabled;
    const aoOn = this.ao.enabled;

    // 1. half-res depth + normals
    const gbPass = this.getPass('gb', () => GB_DOWN_FRAG, { tNormal: { value: null }, uHasNormal: { value: 0 } });
    gbPass.uniforms.tNormal.value = ctx.normalTexture;
    gbPass.uniforms.uHasNormal.value = ctx.normalTexture ? 1 : 0;
    this.profiler.begin('gbuffer');
    gbPass.render(renderer, T.gb[cur]);
    this.profiler.end();

    // 2-4. GI + AO
    if (giOn || aoOn) {
      const ss = this.getPass('ssgi', () => ssgiFrag(nCas, this.tier.slices, this.tier.steps), {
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
      });
      const tu = tp.uniforms;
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
      sp.render(renderer, T.giTmp);
      su.tIn.value = T.giTmp.texture;
      su.uStep.value = 2;
      sp.render(renderer, T.giOut);
      this.profiler.end();
    }

    // 5. diffuse composite -> lit[cur] (mipmapped: SSR cone source + next frame's GI source)
    const dc = this.getPass('diffuse', () => DIFFUSE_COMPOSITE_FRAG, {
      tInput: { value: null }, tNormal: { value: null }, tAlbedo: { value: null }, tGI: { value: null }, tGB: { value: null },
      uHalfRes: { value: new Vector2() }, uGIOn: { value: 1 }, uAOOn: { value: 1 }, uGIIntensity: { value: 1 }, uAOIntensity: { value: 1 },
      uAOOnGI: { value: 0 }, uIndirectOn: { value: 1 },
    });
    const du = dc.uniforms;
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
    this.profiler.begin('composite');
    dc.render(renderer, T.lit[cur]);
    this.profiler.end();

    // 6. reflections
    const reflOn = this.reflections.enabled && !!ctx.normalTexture;
    if (reflOn) {
      const rp = this.getPass('refl', () => reflectionFrag(nCas, this.tier.reflSteps, this.tier.reflHalf), {
        tNormal: { value: null }, tLit: { value: null }, uMaxRough: { value: 1 }, uMaxDist: { value: 40 }, uWorldOn: { value: 0 },
        uSkyOn: { value: 1 }, uLitSize: { value: new Vector2() },
      });
      const ru = rp.uniforms;
      ru.tNormal.value = ctx.normalTexture;
      ru.tLit.value = T.lit[cur].texture;
      ru.uMaxRough.value = this.reflections.maxRoughness;
      ru.uMaxDist.value = this.reflections.maxDistance;
      ru.uWorldOn.value = worldOn;
      (ru.uLitSize.value as Vector2).set(this.width, this.height);
      this.profiler.begin('reflections');
      rp.render(renderer, T.refl);
      const rtp = this.getPass('reflTemporal', () => REFL_TEMPORAL_FRAG, {
        tCur: { value: null }, tHist: { value: null }, tNormal: { value: null }, uReflRes: { value: new Vector2() },
        uHalf: { value: 0 }, uReset: { value: 0 }, uBlend: { value: 0.25 },
      });
      const tu = rtp.uniforms;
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
        tGB: { value: null }, tMask: { value: null }, uHalfRes: { value: new Vector2() }, uReflOn: { value: 0 }, uReflHalf: { value: 0 },
        uReflIntensity: { value: 1 }, uMaxRough: { value: 1 }, uAOOn: { value: 1 }, uGIOn: { value: 1 }, uDebug: { value: 0 },
      });
      const fu = fp.uniforms;
      fu.tLit.value = T.lit[cur].texture;
      fu.tNormal.value = ctx.normalTexture;
      fu.tAlbedo.value = ctx.albedoTexture;
      fu.tRefl.value = T.reflHist[cur].texture;
      fu.tGI.value = T.giOut.texture;
      fu.tGB.value = T.gb[cur].texture;
      fu.tMask.value = T.mask.texture;
      (fu.uHalfRes.value as Vector2).copy(halfRes);
      fu.uReflOn.value = reflOn ? 1 : 0;
      fu.uReflHalf.value = this.tier.reflHalf ? 1 : 0;
      fu.uReflIntensity.value = this.reflections.intensity;
      fu.uMaxRough.value = this.reflections.maxRoughness;
      fu.uAOOn.value = aoOn ? 1 : 0;
      fu.uGIOn.value = giOn ? 1 : 0;
      fu.uDebug.value = dbg === 4 && !this.maskActive ? 0 : dbg;
      this.profiler.begin('final');
      fp.render(renderer, output);
      this.profiler.end();
    }
    this.resetHistory = false;
    this.stats.gpu = this.profiler.results;
  }

  dispose(): void {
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
    [T.mask, ...T.gb, T.giRaw, ...T.giHist, T.giTmp, T.giOut, ...T.lit, T.refl, ...T.reflHist].forEach((t) => t.dispose());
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
    }
  };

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
