/**
 * @threejs-nextgen/atmos — physically based sky & atmosphere (Hillaire 2020), volumetric clouds
 * (Nubis-style, WASM-baked noise), height fog + light shafts, rain with occlusion, wet surfaces
 * with puddles & ripples, fog-aware HDR bloom, day/night cycle with sun, moon and stars.
 *
 * ```ts
 * const atmos = await Atmos.create(pipeline, scene, { quality: 'high' });
 * atmos.timeOfDay = 22.5; atmos.clouds.coverage = 0.7; atmos.weather.rain = 0.5;
 * atmos.applyPreset('rainyNight', 3);
 * // per frame (optional: the pipeline calls it for you if you don't)
 * atmos.update(dt);
 * ```
 */
import {
  Color,
  DirectionalLight,
  Matrix3,
  Vector2,
  Vector3,
  Vector4,
  type IUniform,
  type Material,
  type Object3D,
  type Scene,
  type Texture,
} from 'three';
import type { Effect, FrameContext, NextGenPipeline } from '@threejs-nextgen/core';
import { computeAstro, cpuTransmittance, createAstroState, moonPhaseForDate, type AtmosphereParams } from './astro';
import { AtmosBloom } from './bloom';
import { AtmosComposite } from './composite';
import { GpuTimer } from './gputimer';
import { bakeNoise, type NoiseSet } from './noise';
import {
  DEFAULT_WEATHER,
  PRESETS,
  QUALITY,
  lerpWeather,
  type AtmosPresetName,
  type AtmosQuality,
  type QualitySettings,
  type WeatherState,
} from './params';
import { RainSystem } from './rain';
import { SkySystem } from './sky';
import { patchTree } from './wetness';

export { AtmosBloom } from './bloom';
export { AtmosComposite } from './composite';
export { PRESETS, QUALITY, DEFAULT_WEATHER } from './params';
export type { AtmosPresetName, AtmosQuality, QualitySettings, WeatherState } from './params';
export { moonPhaseForDate } from './astro';
/** GLSL with `atmosRainExposure(worldPos)` / `atmosOccHeightAt(uv)`; needs uniforms tOcc, uOccRect, uOccTop, uRainSlant (see `atmos.rainOcclusion.uniforms`). */
export { OCCLUSION_GLSL } from './rain';
export type { AtmosLocalLight } from './rain';

/**
 * `ctx.shared.get('atmos.rainOcclusion')`: top-down depth map of everything that blocks rain.
 * texture: DepthTexture (orthographic, camera looking straight down from `top.x` metres).
 * rect: (minX, minZ, 1/extent, enabled) in world metres; uv = ((x - minX), 1 - (z - minZ)) * rect.z.
 * top: (camera height, near, far - near) -> occluder height = top.x - (near + depth * (far - near)).
 */
export interface AtmosRainOcclusionInfo {
  texture: Texture | null;
  rect: Vector4;
  top: Vector3;
}
/** `ctx.shared.get('atmos.cloudShadow')`: R8-ish transmittance map; rect = (minX, minZ, 1/extent, enabled). */
export interface AtmosCloudShadowInfo {
  texture: Texture | null;
  rect: Vector4;
}

export interface AtmosOptions {
  quality?: AtmosQuality;
  /** Assign the captured sky PMREM to `scene.environment` (default true). */
  environment?: boolean;
  /**
   * 'scene' (default): the env probe renders the real scene + sky around the camera, one cube
   * face per frame (amortised), so wet ground / car paint reflect neon, windows and lamps even
   * without screen-space reflections. 'sky': sky + clouds only (cheapest; use for very heavy
   * scenes or when another plugin provides reflections of the scene).
   */
  environmentMode?: 'scene' | 'sky';
  /** Auto-patch every MeshStandard/Physical material in the scene for wetness + cloud shadows (default true). */
  autoPatchMaterials?: boolean;
  /** Add the AtmosBloom effect (default true). */
  bloom?: boolean;
  /** Use your own DirectionalLight instead of the one Atmos creates and adds to the scene. */
  sunLight?: DirectionalLight;
  /** Initial preset. */
  preset?: AtmosPresetName;
  /** Drive `pipeline.exposure` from the key-light / sky brightness (default true). */
  autoExposure?: boolean;
  seed?: number;
}

const tmp3: [number, number, number] = [0, 0, 0];
const ATMOSPHERE: AtmosphereParams = {
  rayleigh: [5.802e-3, 13.558e-3, 33.1e-3],
  mieScattering: 3.996e-3,
  mieExtinction: 4.4e-3,
  mieScaleHeight: 1.2,
  ozone: [0.65e-3, 1.881e-3, 0.085e-3],
};

class AtmosSkyEffect implements Effect {
  readonly name = 'atmos.sky';
  enabled = true;
  constructor(private readonly atmos: Atmos) {}
  prepare(ctx: FrameContext): void { this.atmos._prepare(ctx); }
  dispose(): void {}
}

/** Composite wrapper that brackets GPU timing around the post pass. */
class TimedComposite extends AtmosComposite {
  timer: GpuTimer | null = null;
  override render(ctx: FrameContext, input: import('three').Texture, output: import('three').WebGLRenderTarget): void {
    this.timer?.begin('composite');
    super.render(ctx, input, output);
    this.timer?.end();
  }
}
class TimedBloom extends AtmosBloom {
  timer: GpuTimer | null = null;
  override render(ctx: FrameContext, input: import('three').Texture, output: import('three').WebGLRenderTarget): void {
    this.timer?.begin('bloom');
    super.render(ctx, input, output);
    this.timer?.end();
  }
}

export class Atmos {
  readonly pipeline: NextGenPipeline;
  readonly scene: Scene;
  /** The DirectionalLight Atmos drives (sun by day, moon by night). */
  readonly sunLight: DirectionalLight;
  readonly sky: SkySystem;
  readonly composite: AtmosComposite;
  readonly bloom: AtmosBloom | null;
  readonly rainSystem: RainSystem;
  readonly skyEffect: Effect;
  readonly noise: NoiseSet;
  readonly gpuTimer: GpuTimer;

  /** Current (possibly tweening) weather state. Prefer the typed accessors below. */
  readonly state: WeatherState = { ...DEFAULT_WEATHER };

  // --- sky / time ---
  latitude = 40;
  dayOfYear = 200;
  /** 0 = new moon, 0.5 = full. Default: a bright waxing gibbous. */
  moonPhase = 0.36;
  /** Degrees; rotates sun/moon/stars around +Y (scene north is -Z at 0). */
  northOffset = -25;
  /** Auto-advance in hours per real second (0 = frozen). */
  timeSpeed = 0;
  /**
   * Illuminance of the sun at the top of the atmosphere, in scene units. The default puts a
   * moonlit night at an auto-exposure of ~2-3, so ordinary three.js light values (emissive 1-5,
   * lamps of tens of candela) read correctly at night; noon lands at exposure ~0.12.
   */
  sunIntensity = 30;
  /** Artistic multiplier on moonlight / night sky so nights are readable (physical = 1). */
  nightBoost = 4000;
  /** Sun / moon apparent angular radii (radians); real values are ~0.00465. */
  sunAngularRadius = 0.0068;
  moonAngularRadius = 0.0078;
  /** Altitude of the scene's ground above sea level (km). */
  groundAltitude = 0.05;
  /** distance the DirectionalLight is placed from its target */
  lightDistance = 100;

  autoExposure: boolean;
  /** Exposure compensation in EV for autoExposure. */
  exposureBias = 0;
  /** Upper clamp for auto exposure (darkest nights). */
  maxExposure = 6;
  /** read-only: current auto exposure */
  exposure = 1;

  readonly features = {
    sky: true,
    clouds: true,
    cirrus: true,
    cloudShadows: true,
    aerial: true,
    fog: true,
    shafts: true,
    rain: true,
    splashes: true,
    rainOcclusion: true,
    wetness: true,
    environment: true,
    stars: true,
    moon: true,
    lightning: true,
    nightShift: true,
    lensDroplets: false,
  };

  private qualityName: AtmosQuality;
  private q: QualitySettings;
  private readonly U: Record<string, IUniform>;
  private readonly W: Record<string, IUniform>;
  private readonly astro = createAstroState();
  private tween: { from: WeatherState; to: Partial<WeatherState>; t: number; dur: number } | null = null;
  private lastUpdateFrame = -1;
  private frameCounter = 0;
  private envFrames = 1e9;
  private envForce = true;
  private readonly lastEnvKey = new Vector4(9, 9, 9, 9);
  private lastEnvWeather = -1;
  private readonly lastViewLutKey = new Vector4(9, 9, 9, 9);
  private lastHaze = -1;
  private patchFrame = -1e9;
  private time = 0;
  private flash = { next: 4, t: -1, strength: 0, dir: new Vector3(0, 1, 0), pos: new Vector3() };
  private readonly keyDir = new Vector3(0, 1, 0);
  private readonly keyGround = new Color();
  private readonly sharedSunColor = new Color();
  private readonly sharedSkyColor = new Color();
  private readonly sharedSunDir = new Vector3(0, 1, 0);
  private readonly environmentEnabled: boolean;
  /** see AtmosOptions.environmentMode */
  environmentMode: 'scene' | 'sky';
  /** scene-probe refresh period in frames (a full refresh takes 6 frames, one face each) */
  sceneProbeInterval = 90;
  /** objects hidden from the scene probe (e.g. the player's own car) */
  readonly probeHidden: Object3D[] = [];
  private probeFace = -1;
  private readonly probePos = new Vector3(1e9, 0, 0);
  private readonly autoPatch: boolean;
  private disposed = false;

  static async create(pipeline: NextGenPipeline, scene: Scene, options: AtmosOptions = {}): Promise<Atmos> {
    const a = new Atmos(pipeline, scene, options);
    return a;
  }

  private constructor(pipeline: NextGenPipeline, scene: Scene, options: AtmosOptions) {
    this.pipeline = pipeline;
    this.scene = scene;
    this.qualityName = options.quality ?? 'high';
    this.q = QUALITY[this.qualityName];
    this.autoExposure = options.autoExposure ?? true;
    this.environmentEnabled = options.environment ?? true;
    this.environmentMode = options.environmentMode ?? 'scene';
    this.autoPatch = options.autoPatchMaterials ?? true;
    this.gpuTimer = new GpuTimer(pipeline.renderer);
    this.noise = bakeNoise({ seed: options.seed });

    const v3 = (x = 0, y = 0, z = 0) => ({ value: new Vector3(x, y, z) });
    this.U = {
      uRayleighS: { value: new Vector3(...ATMOSPHERE.rayleigh) },
      uMieS: { value: ATMOSPHERE.mieScattering },
      uMieE: { value: ATMOSPHERE.mieExtinction },
      uMieH: { value: ATMOSPHERE.mieScaleHeight },
      uMieG: { value: 0.8 },
      uOzoneA: { value: new Vector3(...ATMOSPHERE.ozone) },
      uGroundAlbedo: v3(0.12, 0.12, 0.12),
      uCamAltKm: { value: 0.05 },
      uSunDir: v3(0, 1, 0),
      uSunE: v3(30, 30, 30),
      uMoonDir: v3(0, -1, 0),
      uMoonE: v3(),
      tShape: { value: this.noise.shape },
      tDetail: { value: this.noise.detail },
      tWeather: { value: this.noise.weather },
      uCoverage: { value: 0.5 },
      uCloudDensity: { value: 1 },
      uCloudBase: { value: 1.5 },
      uCloudThick: { value: 2.2 },
      uCloudType: { value: 0.6 },
      uCamXZ: { value: new Vector2() },
      uWind: v3(),
      uWindDir: { value: new Vector2(1, 0) },
      uCloudsReady: { value: 0 },
      uCirrus: { value: 0 },
      uCirrusAlt: { value: 8.5 },
      uSunCos: { value: Math.cos(this.sunAngularRadius) },
      uSunRadiance: { value: 1 },
      uMoonRadius: { value: this.moonAngularRadius },
      uMoonDisc: { value: 0.1 },
      uWorldToCel: { value: new Matrix3() },
      uStars: { value: 1 },
      uMilkyWay: { value: 0.25 },
      uTime: { value: 0 },
      uPixelAngle: { value: 0.001 },
      uCityGlow: v3(),
      uAirglow: v3(),
      uStarFade: { value: 0.02 },
      uFlash: { value: 0 },
      uFlashPos: v3(0, 1, 0),
      uFogDensity: { value: 0.002 },
      uFogHeight: { value: 0 },
      uFogFalloff: { value: 0.06 },
      uFogSkyDist: { value: 4000 },
      uKeyDir: v3(0, 1, 0),
      uKeyE: v3(),
      uKeyGround: v3(),
      uExposure: { value: 1 },
    };
    this.sky = new SkySystem(this.U, this.q.envSize);
    this.rainSystem = new RainSystem(this.U, QUALITY.ultra.rainDrops, QUALITY.ultra.splashes, this.q.occlusionRes);
    const composite = new TimedComposite(this.U, this.rainSystem);
    composite.timer = this.gpuTimer;
    this.composite = composite;
    if (options.bloom ?? true) {
      const b = new TimedBloom(this.q.bloomLevels, this.U);
      b.timer = this.gpuTimer;
      this.bloom = b;
    } else this.bloom = null;

    this.W = {
      atmosWetness: { value: 0 },
      atmosPuddles: { value: 0.6 },
      atmosRipple: { value: 0 },
      atmosWetTime: { value: 0 },
      atmosPuddleScale: { value: 1 / 9 },
      atmosPuddleTex: { value: this.noise.puddle },
      atmosRippleTex: { value: this.noise.ripple },
      atmosCloudShadowTex: { value: this.composite.cloudShadow.texture },
      atmosCloudShadowRect: { value: new Vector4(0, 0, 1, 0) },
      tOcc: this.U.tOcc,
      uOccRect: this.U.uOccRect,
      uOccTop: this.U.uOccTop,
      uRainSlant: this.U.uRainSlant,
    };

    this.sunLight = options.sunLight ?? new DirectionalLight(0xffffff, 3);
    if (!options.sunLight) {
      this.sunLight.name = 'AtmosSunMoon';
      scene.add(this.sunLight);
      scene.add(this.sunLight.target);
    }
    scene.add(this.sky.mesh);
    scene.background = null;

    this.skyEffect = new AtmosSkyEffect(this);
    pipeline.addEffect(this.skyEffect);
    pipeline.addEffect(this.composite);
    if (this.bloom) pipeline.addEffect(this.bloom);

    this.setQuality(this.qualityName);
    if (options.preset) this.applyPreset(options.preset, 0);
    this.noise.ready.then(() => {
      this.pickClearStart();
      this.U.uCloudsReady.value = 1;
      this.envForce = true;
      this.composite.invalidateHistory();
    });
    if (this.autoPatch) patchTree(scene, this.W);
  }

  // -------------------------------------------------------------------------------------------
  // public API
  // -------------------------------------------------------------------------------------------

  get quality(): AtmosQuality { return this.qualityName; }
  set quality(q: AtmosQuality) { this.setQuality(q); }

  setQuality(q: AtmosQuality): void {
    this.qualityName = q;
    const s = (this.q = QUALITY[q]);
    this.composite.setDownscale(s.cloudDownscale);
    this.composite.steps = s.cloudSteps;
    this.composite.lightSteps = s.cloudLightSteps;
    this.composite.setDetail(s.cloudDetail);
    this.composite.shaftSamples = s.shaftSamples;
    this.rainSystem.setCounts(s.rainDrops, s.splashes);
    this.rainSystem.occlusion.setResolution(s.occlusionRes);
    this.bloom?.setLevels(s.bloomLevels);
    this.sky.setEnvSize(s.envSize);
    this.envForce = true;
  }

  get timeOfDay(): number { return this.state.timeOfDay; }
  set timeOfDay(h: number) { this.state.timeOfDay = ((h % 24) + 24) % 24; }

  /** Cloud knobs (live views onto `state`). */
  readonly clouds = (() => {
    const s = this.state;
    const self = this; // this.U is assigned in the constructor, after field initialisers run
    return {
      get coverage() { return s.cloudCoverage; }, set coverage(v: number) { s.cloudCoverage = v; },
      get density() { return s.cloudDensity; }, set density(v: number) { s.cloudDensity = v; },
      /** metres */
      get base() { return s.cloudBase; }, set base(v: number) { s.cloudBase = v; },
      get thickness() { return s.cloudThickness; }, set thickness(v: number) { s.cloudThickness = v; },
      /** 0 stratus .. 1 cumulus */
      get type() { return s.cloudType; }, set type(v: number) { s.cloudType = v; },
      /** high cirrus layer coverage 0..1 (0 = none) */
      get cirrus() { return s.cirrus; }, set cirrus(v: number) { s.cirrus = v; },
      /** cirrus altitude (km) */
      get cirrusAltitude() { return self.U.uCirrusAlt.value as number; }, set cirrusAltitude(v: number) { self.U.uCirrusAlt.value = v; },
      /** m/s */
      get windSpeed() { return s.windSpeed; }, set windSpeed(v: number) { s.windSpeed = v; },
      /** degrees, direction the wind blows towards (0 = +X) */
      get windDirection() { return s.windDirection; }, set windDirection(v: number) { s.windDirection = v; },
    };
  })();

  /** Weather knobs (live views onto `state`). */
  readonly weather = (() => {
    const s = this.state;
    return {
      get rain() { return s.rain; }, set rain(v: number) { s.rain = v; },
      get wetness() { return s.wetness; }, set wetness(v: number) { s.wetness = v; },
      get puddles() { return s.puddles; }, set puddles(v: number) { s.puddles = v; },
      get ripples() { return s.ripples; }, set ripples(v: number) { s.ripples = v; },
      get lightning() { return s.lightning; }, set lightning(v: number) { s.lightning = v; },
    };
  })();

  /** Fog knobs (live views onto `state`). */
  readonly fog = (() => {
    const s = this.state;
    return {
      /** extinction per metre at fog height */
      get density() { return s.fogDensity; }, set density(v: number) { s.fogDensity = v; },
      get height() { return s.fogHeight; }, set height(v: number) { s.fogHeight = v; },
      /** 1/m exponential falloff with altitude */
      get falloff() { return s.fogFalloff; }, set falloff(v: number) { s.fogFalloff = v; },
      get haze() { return s.haze; }, set haze(v: number) { s.haze = v; },
    };
  })();

  /** Night knobs. */
  readonly night = (() => {
    const s = this.state;
    return {
      get cityGlow() { return s.cityGlow; }, set cityGlow(v: number) { s.cityGlow = v; },
      get stars() { return s.starBrightness; }, set stars(v: number) { s.starBrightness = v; },
    };
  })();

  /** Blend to a preset over `seconds` (0 = snap). */
  applyPreset(name: AtmosPresetName, seconds = 0, includeTime = true): void {
    const to: Partial<WeatherState> = { ...PRESETS[name] };
    if (!includeTime) delete to.timeOfDay;
    if (seconds <= 0) {
      lerpWeather(this.state, { ...this.state }, to, 1);
      this.tween = null;
      this.envForce = true;
      this.composite.invalidateHistory();
    } else {
      this.tween = { from: { ...this.state }, to, t: 0, dur: seconds };
    }
  }

  /** Patch a material or every standard material under an object for wetness + cloud shadows. */
  applyWetness(target: Material | Object3D): number {
    return patchTree(target, this.W);
  }

  /** Direction towards the sun / moon (world, unit). Read-only views. */
  get sunDirection(): Vector3 { return this.astro.sunDir; }
  get moonDirection(): Vector3 { return this.astro.moonDir; }
  /** Current key-light direction (sun by day, moon by night). */
  get keyLightDirection(): Vector3 { return this.keyDir; }
  /** 0 by day .. 1 when the sun is well below the horizon (handy for switching practical lights). */
  get nightFactor(): number { return 1 - smoothstep(-0.1, 0.06, this.astro.sunDir.y); }

  /** Force an environment re-capture next frame (e.g. after big scene changes). */
  refreshEnvironment(): void { this.envForce = true; }

  /** The rain-occlusion map (also published as `shared.get('atmos.rainOcclusion')`). */
  get rainOcclusion() { return this.rainSystem.occlusion; }

  /** GPU milliseconds per Atmos stage (if EXT_disjoint_timer_query_webgl2 is available). */
  get gpuTimings(): ReadonlyMap<string, number> { return this.gpuTimer.ms; }

  /** Per-frame CPU update (time of day, presets, lights, uniforms). Call with your frame dt. */
  update(dt: number): void {
    this.lastUpdateFrame = this.frameCounter;
    this.step(dt);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.pipeline.removeEffect(this.skyEffect);
    this.pipeline.removeEffect(this.composite);
    if (this.bloom) this.pipeline.removeEffect(this.bloom);
    this.composite.dispose();
    this.bloom?.dispose();
    this.sky.dispose();
    this.rainSystem.dispose();
    this.scene.remove(this.sky.mesh);
    if (this.scene.environment === this.sky.envTexture) this.scene.environment = null;
  }

  // -------------------------------------------------------------------------------------------
  // internals
  // -------------------------------------------------------------------------------------------

  private step(dt: number): void {
    const s = this.state;
    const U = this.U;
    this.time += dt;
    if (this.tween) {
      const tw = this.tween;
      tw.t += dt;
      const k = Math.min(1, tw.t / tw.dur);
      const e = k * k * (3 - 2 * k);
      lerpWeather(s, tw.from, tw.to, e);
      if (k >= 1) this.tween = null;
    }
    if (this.timeSpeed !== 0) this.timeOfDay = s.timeOfDay + this.timeSpeed * dt;

    // --- astronomy & lights ---
    computeAstro(this.astro, s.timeOfDay, this.latitude, this.dayOfYear, this.moonPhase, this.northOffset);
    const sun = this.astro.sunDir, moon = this.astro.moonDir;
    (U.uSunDir.value as Vector3).copy(sun);
    (U.uMoonDir.value as Vector3).copy(moon);
    (U.uWorldToCel.value as Matrix3).copy(this.astro.celestialToWorld).transpose();
    const sunE = this.sunIntensity;
    (U.uSunE.value as Vector3).set(sunE, sunE, sunE);
    const moonE = sunE * 2.5e-6 * this.nightBoost * this.astro.moonIllum * (this.features.moon ? 1 : 0);
    (U.uMoonE.value as Vector3).set(moonE * 0.92, moonE * 0.96, moonE);

    const hazeK = s.haze;
    U.uMieS.value = ATMOSPHERE.mieScattering * hazeK;
    U.uMieE.value = ATMOSPHERE.mieExtinction * hazeK;
    const atmo = this.atmoScratch;
    atmo.mieExtinction = ATMOSPHERE.mieExtinction * hazeK;
    const alt = this.groundAltitude;
    cpuTransmittance(atmo, alt, sun.y, tmp3);
    const sunW = smoothstep(-0.035, 0.012, sun.y);
    const sr = sunE * tmp3[0] * sunW, sg = sunE * tmp3[1] * sunW, sb = sunE * tmp3[2] * sunW;
    cpuTransmittance(atmo, alt, moon.y, tmp3);
    const moonW = (1 - smoothstep(-0.1, -0.06, sun.y)) * smoothstep(-0.02, 0.06, moon.y);
    const mr = moonE * 0.92 * tmp3[0] * moonW, mg = moonE * 0.96 * tmp3[1] * moonW, mb = moonE * tmp3[2] * moonW;
    const sunIsKey = sun.y > -0.06;
    this.keyDir.copy(sunIsKey ? sun : moon);
    this.keyGround.setRGB(sunIsKey ? sr : mr, sunIsKey ? sg : mg, sunIsKey ? sb : mb);
    (U.uKeyE.value as Vector3).copy(sunIsKey ? (U.uSunE.value as Vector3) : (U.uMoonE.value as Vector3));

    // lightning: brief key-light + cloud glow
    let flash = 0;
    if (this.features.lightning && s.lightning > 0.01) {
      const f = this.flash;
      f.next -= dt * s.lightning;
      if (f.next <= 0 && f.t < 0) {
        f.t = 0;
        f.strength = 0.6 + Math.random() * 0.8;
        const a = Math.random() * Math.PI * 2, d = 1.5 + Math.random() * 6;
        f.pos.set(Math.cos(a) * d, s.cloudBase / 1000 + (s.cloudThickness / 1000) * 0.35, Math.sin(a) * d);
        f.dir.copy(f.pos).normalize();
        f.next = 3 + Math.random() * 9;
      }
      if (f.t >= 0) {
        f.t += dt;
        // 2-3 return strokes
        const t = f.t;
        flash = (Math.exp(-((t - 0.02) ** 2) / 0.0012) + 0.7 * Math.exp(-((t - 0.16) ** 2) / 0.0015) + 0.5 * Math.exp(-((t - 0.34) ** 2) / 0.002)) * f.strength;
        if (t > 0.6) f.t = -1;
      }
    }
    U.uFlash.value = flash * 0.08;
    (U.uFlashPos.value as Vector3).set(this.flash.pos.x, 6360 + this.groundAltitude + this.flash.pos.y, this.flash.pos.z);
    if (flash > 0.02) {
      const fi = flash * 2.5;
      this.keyDir.copy(this.flash.dir);
      this.keyGround.setRGB(fi * 0.8, fi * 0.85, fi);
    }

    (U.uKeyDir.value as Vector3).copy(this.keyDir);
    (U.uKeyGround.value as Vector3).set(this.keyGround.r, this.keyGround.g, this.keyGround.b);
    const light = this.sunLight;
    const kmax = Math.max(this.keyGround.r, this.keyGround.g, this.keyGround.b);
    light.intensity = kmax;
    if (kmax > 0) light.color.setRGB(this.keyGround.r / kmax, this.keyGround.g / kmax, this.keyGround.b / kmax);
    light.visible = kmax > 1e-5;
    light.position.copy(light.target.position).addScaledVector(this.keyDir, this.lightDistance);

    // --- clouds ---
    const cloudsOn = this.features.clouds;
    U.uCoverage.value = cloudsOn ? s.cloudCoverage : 0;
    U.uCloudDensity.value = s.cloudDensity;
    U.uCloudBase.value = s.cloudBase / 1000;
    U.uCloudThick.value = s.cloudThickness / 1000;
    U.uCloudType.value = s.cloudType;
    U.uCirrus.value = this.features.cirrus ? s.cirrus : 0;
    const wa = (s.windDirection * Math.PI) / 180;
    const wx = Math.cos(wa), wz = Math.sin(wa);
    (U.uWindDir.value as Vector2).set(wx, wz);
    const wind = U.uWind.value as Vector3;
    wind.x += (wx * s.windSpeed * dt) / 1000;
    wind.z += (wz * s.windSpeed * dt) / 1000;
    wind.y += dt * 0.012 * (1 + s.windSpeed * 0.05);
    this.composite.settings.clouds = cloudsOn;

    // --- sky extras ---
    const night = 1 - smoothstep(-0.2, -0.02, sun.y);
    U.uSunCos.value = Math.cos(this.sunAngularRadius);
    U.uSunRadiance.value = 1 / (Math.PI * this.sunAngularRadius * this.sunAngularRadius);
    U.uMoonRadius.value = this.moonAngularRadius;
    U.uMoonDisc.value = this.features.moon ? (0.05 + 0.25 * night) * (0.25 + 0.75 * this.astro.moonIllum) : 0;
    U.uStars.value = this.features.stars ? s.starBrightness : 0;
    U.uTime.value = this.time;
    const unit = this.sunIntensity / 30;
    const cg = s.cityGlow * 0.02 * unit;
    (U.uCityGlow.value as Vector3).set(cg, cg * 0.72, cg * 0.52);
    (U.uAirglow.value as Vector3).set(1.6e-4 * unit, 2.4e-4 * unit, 4.2e-4 * unit);

    // --- fog (rain thickens it) ---
    const fogOn = this.features.fog;
    this.composite.settings.fog = fogOn;
    U.uFogDensity.value = fogOn ? s.fogDensity + s.rain * 0.0015 : 0;
    U.uFogHeight.value = s.fogHeight;
    U.uFogFalloff.value = Math.max(1e-4, s.fogFalloff);
    U.uFogSkyDist.value = 1500 + 6000 / (1 + s.fogDensity * 400);
    this.composite.settings.aerial = this.features.aerial;
    this.composite.settings.shafts = this.features.shafts;
    this.composite.settings.rain = this.features.rain;
    this.composite.settings.nightShift = this.features.nightShift ? 0.7 : 0;

    // --- rain & wetness ---
    const rainAmt = this.features.rain ? s.rain : 0;
    this.rainSystem.splashesEnabled = this.features.splashes;
    this.rainSystem.setWeather(rainAmt, wx * s.windSpeed * 0.3, wz * s.windSpeed * 0.3, this.time);
    const W = this.W;
    W.atmosWetness.value = this.features.wetness ? s.wetness : 0;
    W.atmosPuddles.value = s.puddles;
    W.atmosRipple.value = rainAmt * s.ripples;
    W.atmosWetTime.value = this.time;
    if (this.bloom) this.bloom.droplets = this.features.lensDroplets ? Math.min(1, rainAmt * 1.2) * 0.8 : 0;

    // --- exposure (analytic: key light + ambient, partially adapted so night stays darker) ---
    const amb = this.sky.ambientUpper;
    const ambL = 0.2126 * amb[0] + 0.7152 * amb[1] + 0.0722 * amb[2];
    const keyL = (0.2126 * this.keyGround.r + 0.7152 * this.keyGround.g + 0.0722 * this.keyGround.b) * Math.max(this.keyDir.y, 0);
    const overcast = 1 - 0.85 * smoothstep(0.55, 0.95, cloudsOn ? s.cloudCoverage : 0);
    const E = (keyL * overcast * (flash > 0.02 ? 0 : 1) + Math.PI * ambL) * (30 / this.sunIntensity) + 0.004;
    // 0.71 * E^-0.434: ~0.17 at clear noon, ~2.2 on a rainy city night (calibrated by eye on the demo)
    const target = Math.min(this.maxExposure, 0.71 * Math.pow(E, -0.434)) * Math.pow(2, this.exposureBias);
    const k = 1 - Math.exp(-dt * 1.5);
    this.exposure = this.exposure + (target - this.exposure) * (this.frameCounter < 3 ? 1 : k);
    if (this.autoExposure) this.pipeline.exposure = this.exposure;
    U.uExposure.value = this.pipeline.exposure;

    // shared blackboard
    this.sharedSunDir.copy(this.keyDir);
    this.sharedSunColor.copy(this.keyGround).multiplyScalar(overcast);
    this.sharedSkyColor.setRGB(amb[0], amb[1], amb[2]);
  }

  /** Called from the sky effect's prepare(): GPU-side work. */
  _prepare(ctx: FrameContext): void {
    this.frameCounter++;
    if (this.lastUpdateFrame !== this.frameCounter - 1 && this.lastUpdateFrame !== this.frameCounter) this.step(ctx.delta);
    const t = this.gpuTimer;
    t.poll();
    const U = this.U;
    const { renderer } = ctx;
    const cam = ctx.cameraPosition;
    U.uCamAltKm.value = Math.max(0.002, this.groundAltitude + cam.y / 1000);
    (U.uCamXZ.value as Vector2).set(cam.x / 1000, cam.z / 1000);
    const fovY = 2 * Math.atan(1 / ctx.projection.elements[5]);
    U.uPixelAngle.value = fovY / ctx.height;
    this.sky.mesh.visible = this.features.sky;

    t.begin('luts');
    // transmittance + multi-scattering: only when the atmosphere changes
    if (this.lastHaze !== this.state.haze) {
      this.lastHaze = this.state.haze;
      this.sky.updateBaseLuts(renderer);
      this.lastViewLutKey.set(9, 9, 9, 9);
    }
    // sky-view + aerial perspective: when sun/moon/camera altitude move
    const sun = U.uSunDir.value as Vector3, moon = U.uMoonDir.value as Vector3;
    const alt = U.uCamAltKm.value as number;
    const vk = this.lastViewLutKey;
    if (Math.abs(vk.x - sun.x) + Math.abs(vk.y - sun.y) + Math.abs(vk.z - sun.z) > 2e-4 || Math.abs(vk.w - alt) > 0.005 || this.moonMoved(moon)) {
      vk.set(sun.x, sun.y, sun.z, alt);
      this.lastMoon.copy(moon);
      this.sky.updateViewLuts(renderer);
    }
    t.end();

    // environment: amortised, only when the sky changed meaningfully
    this.envFrames++;
    const s = this.state;
    const wkey = this.envWeatherKey();
    const ek = this.lastEnvKey;
    const sunMoved = Math.abs(ek.x - sun.x) + Math.abs(ek.y - sun.y) + Math.abs(ek.z - sun.z) > 0.004;
    const flashing = (U.uFlash.value as number) > 0.01;
    const useEnv = this.features.environment && this.environmentEnabled;
    if (this.environmentMode === 'scene' && useEnv && this.sky.envTexture) {
      // rolling scene probe: start a 6-frame cycle when the sky/weather changed, the camera
      // moved, or periodically (moving lights); one cube face per frame
      if (this.probeFace < 0 && !flashing) {
        const moved = this.probePos.distanceToSquared(cam) > 4;
        if (this.envForce || moved || this.envFrames >= this.sceneProbeInterval || ((sunMoved || wkey !== this.lastEnvWeather) && this.envFrames >= this.q.envInterval)) {
          this.probeFace = 0;
          this.probePos.copy(cam);
          this.probePos.y = Math.max(this.probePos.y, 1.2);
          this.envForce = false;
          this.envFrames = 0;
          ek.set(sun.x, sun.y, sun.z, 0);
          this.lastEnvWeather = wkey;
        }
      }
      if (this.probeFace >= 0) {
        t.begin('envCube');
        this.sky.captureSceneFace(renderer, this.scene, this.probeFace, this.probePos, this.probeHidden);
        t.end();
        if (++this.probeFace === 6) {
          this.probeFace = -1;
          this.sky.finalizeEnvironment(renderer, true, t);
        }
      }
    } else {
      const changed = sunMoved || wkey !== this.lastEnvWeather || this.envFrames > 600;
      if ((this.envForce || (changed && this.envFrames >= this.q.envInterval)) && !flashing) {
        this.envForce = false;
        this.envFrames = 0;
        ek.set(sun.x, sun.y, sun.z, 0);
        this.lastEnvWeather = wkey;
        // first frame of 'scene' mode also lands here: sky-only capture so IBL exists immediately
        this.sky.captureEnvironment(renderer, useEnv, t);
        if (this.environmentMode === 'scene') this.envForce = true;
      }
    }
    if (useEnv && this.sky.envTexture) this.scene.environment = this.sky.envTexture;
    if (!useEnv && this.scene.environment === this.sky.envTexture) this.scene.environment = null;
    void s;

    // cloud shadow map (cheap, every frame so it follows camera + wind smoothly)
    const csr = this.W.atmosCloudShadowRect.value as Vector4;
    const ext = this.composite.cloudShadowExtentKm * 1000;
    if (this.features.cloudShadows && this.features.clouds && this.noise.isReady) {
      t.begin('cloudShadow');
      this.composite.renderCloudShadow(ctx);
      t.end();
      csr.set(cam.x - ext / 2, cam.z - ext / 2, 1 / ext, 1);
    } else {
      csr.w = 0;
      if (this.frameCounter % 30 === 1) {
        renderer.setRenderTarget(this.composite.cloudShadow);
        renderer.setClearColor(0xffffff, 1);
        renderer.clear(true, false, false);
        renderer.setClearColor(0x000000, 0);
      }
    }

    // rain occlusion (amortised top-down depth)
    const occ = this.rainSystem.occlusion;
    occ.enabled = this.features.rainOcclusion;
    const needOcc = this.features.rainOcclusion && (this.state.rain > 0.001 || this.state.wetness > 0.001);
    if (needOcc) {
      t.begin('occlusion');
      if (occ.update(ctx, [this.sky.mesh, this.sunLight])) { /* re-rendered */ }
      t.end();
    }
    (U.uOccRect.value as Vector4).w = needOcc ? 1 : 0;

    // keep newly added materials patched
    if (this.autoPatch && this.frameCounter - this.patchFrame > 30) {
      this.patchFrame = this.frameCounter;
      patchTree(this.scene, this.W);
    }

    // shared blackboard
    const sh = ctx.shared;
    sh.set('sunDirection', this.sharedSunDir);
    sh.set('sunColor', this.sharedSunColor);
    sh.set('skyColor', this.sharedSkyColor);
    sh.set('wetness', this.W.atmosWetness.value as number);
    sh.set('rain', this.features.rain ? this.state.rain : 0);
    const so = this.sharedOcc, sc = this.sharedCloudShadow, sf = this.sharedFog;
    so.texture = occ.rt.depthTexture; so.rect = U.uOccRect.value as Vector4; so.top = U.uOccTop.value as Vector3;
    sc.texture = this.composite.cloudShadow.texture; sc.rect = csr;
    sf.density = U.uFogDensity.value as number; sf.height = U.uFogHeight.value as number; sf.falloff = U.uFogFalloff.value as number;
    sh.set('atmos.rainOcclusion', so);
    sh.set('atmos.cloudShadow', sc);
    sh.set('atmos.fog', sf);
  }

  /**
   * Start the wind phase where the weather map's coverage signal around the world origin is lowest,
   * so scenes built around (0,0) open in sunshine rather than under a random cloud. Clouds then drift
   * over with the wind as usual. ~1 ms, once, when the noise is ready.
   */
  private pickClearStart(): void {
    const img = this.noise.weather.image as { data: Uint8Array; width: number };
    const d = img.data, N = img.width;
    const at = (u: number, v: number, c: number) => {
      const x = ((Math.floor(u * N) % N) + N) % N, y = ((Math.floor(v * N) % N) + N) % N;
      return d[(y * N + x) * 4 + c] / 255;
    };
    const sig = (x: number, z: number) => at(x / 61, z / 61, 0) * 0.6 + at(x / 17 + 0.37, z / 17 + 0.37, 1) * 0.55;
    let best = Infinity, bx = 0, bz = 0;
    for (let i = -40; i <= 40; i++) {
      for (let j = -40; j <= 40; j++) {
        const x = i * 0.5, z = j * 0.5;
        let acc = 0;
        for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) acc += sig(x + a * 0.6, z + b * 0.6);
        if (acc < best) { best = acc; bx = x; bz = z; }
      }
    }
    const wind = this.U.uWind.value as Vector3;
    wind.x = bx;
    wind.z = bz;
  }

  private readonly envKeyNums = [0, 0, 0, 0, 0, 0, 0];
  private readonly envKeyCur = [0, 0, 0, 0, 0, 0, 0];
  private readonly atmoScratch: AtmosphereParams = { ...ATMOSPHERE };
  private readonly sharedOcc: AtmosRainOcclusionInfo = { texture: null, rect: new Vector4(), top: new Vector3() };
  private readonly sharedCloudShadow: AtmosCloudShadowInfo = { texture: null, rect: new Vector4() };
  private readonly sharedFog = { density: 0, height: 0, falloff: 0 };
  private envKeyId = 0;
  /** cheap change detector for weather values that affect the environment (no string allocs) */
  private envWeatherKey(): number {
    const s = this.state;
    const v = this.envKeyCur;
    v[0] = s.cloudCoverage; v[1] = s.cloudDensity; v[2] = s.haze; v[3] = s.cityGlow; v[4] = s.cloudBase / 1000;
    v[5] = this.features.clouds ? 1 : 0; v[6] = this.features.moon ? 1 : 0;
    let diff = false;
    for (let i = 0; i < v.length; i++) if (Math.abs(v[i] - this.envKeyNums[i]) > 0.01) { diff = true; this.envKeyNums[i] = v[i]; }
    if (diff) this.envKeyId++;
    return this.envKeyId;
  }

  private readonly lastMoon = new Vector3(9, 9, 9);
  private moonMoved(m: Vector3): boolean {
    return Math.abs(this.lastMoon.x - m.x) + Math.abs(this.lastMoon.y - m.y) + Math.abs(this.lastMoon.z - m.z) > 1e-3;
  }

  /** Trigger a lightning strike now (needs `weather.lightning > 0` and the lightning feature). */
  strikeLightning(): void {
    if (this.flash.t < 0) this.flash.next = 0;
  }

  private readonly infoObj: Record<string, string | number> = {};
  private readonly gpuMs = (k: string): string | number => {
    const v = this.gpuTimer.ms.get(k);
    return v === undefined ? '-' : Math.round(v * 100) / 100;
  };
  /** Stats for HUDs (one object, refreshed in place: cheap enough to read every frame). */
  get info(): Record<string, string | number> {
    const o = this.infoObj;
    const f = this.gpuMs;
    const h = Math.floor(this.state.timeOfDay), m = Math.floor((this.state.timeOfDay % 1) * 60);
    o.quality = this.qualityName;
    o.time = (h < 10 ? '0' : '') + h + ':' + (m < 10 ? '0' : '') + m;
    o.exposure = Math.round(this.exposure * 100) / 100;
    o.noise = this.noise.isReady ? Math.round(this.noise.bakeMs) + 'ms' : 'baking';
    o.cloudRes = this.composite.stats.lowRes;
    o['gpu.composite'] = f('composite');
    o['gpu.bloom'] = f('bloom');
    o['gpu.luts'] = f('luts');
    o['gpu.envCube'] = f('envCube');
    o['gpu.pmrem'] = f('pmrem');
    o['gpu.occl'] = f('occlusion');
    o['gpu.cshadow'] = f('cloudShadow');
    return o;
  }
}

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

