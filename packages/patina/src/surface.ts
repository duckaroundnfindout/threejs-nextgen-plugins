/**
 * Surface patch: turns a MeshStandardMaterial / MeshPhysicalMaterial into a Patina surface.
 * Chains onBeforeCompile and customProgramCacheKey, so the core G-buffer patch, Atmos wetness and
 * Lumina's patch compose with it in any order.
 */
import { Color, DataTexture, MeshStandardMaterial, RGBAFormat, SRGBColorSpace, UnsignedByteType, Vector2, Vector3, Vector4 } from 'three';
import type { IUniform, Material, WebGLProgramParametersWithUniforms } from 'three';
import { SURFACE_AO, SURFACE_FRAG_MAIN, SURFACE_FRAG_PARS, SURFACE_VERT_MAIN, SURFACE_VERT_PARS } from './glsl';
import { KINDS, type BakedMaterial, type SurfaceKind, type Tiling } from './library';

export type Uniforms = Record<string, IUniform>;

export interface SurfaceOptions {
  /** Live colour of the primary layer (paint, brick, glaze...). sRGB hex or Color. */
  color?: string | Color;
  /** Live colour of the secondary layer (mortar, grout, joints). */
  color2?: string | Color;
  /** 0 = factory new .. 1 = neglected. Drives intrinsic features AND geometric weathering. */
  wear?: number;
  /** Texture scale multiplier (2 = features twice as big). */
  scale?: number;
  /** Rotation of the mapping in degrees (planks / bricks direction on floors). */
  rotation?: number;
  /** 0..2 macro (large scale) variation strength. Default 1. */
  macro?: number;
  normalStrength?: number;
  /** Multiplies the baked roughness. */
  roughness?: number;
  /** 'world' (default) for static geometry, 'object' for things that move. */
  space?: 'world' | 'object';
  /** 'triplanar' (default) or 'top' (ground planes: one projection, cheapest). */
  projection?: 'triplanar' | 'top';
  /** Anti-repetition. false = plain repeat (for A/B comparisons). */
  stochastic?: boolean;
  /** Evaluate decals on this surface (default true). */
  decals?: boolean;
  /** Geometric weathering response (dirt, streaks, moss, dust), each 0..2. */
  weather?: Partial<{ dirt: number; streaks: number; moss: number; dust: number }>;
  /** Edge wear: how much convex edges advance the wear (0..2). */
  edgeWear?: number;
  /** Fallback ground height (m) for "low on the wall" effects outside the weathering volume. */
  groundY?: number;
  /** Random offset seed so two materials of the same kind do not line up. */
  offsetSeed?: number;
  /**
   * Parallax occlusion strength for kinds that have it (ground kinds: grass, gravel, sand, dirt,
   * mud, snow, rock). 1 = default depth, 0 = off (switches the shader variant).
   */
  parallax?: number;
  /** Per-surface wetness 0..1 (max with the global `patina.wetness`), e.g. a permanently wet bank. */
  wet?: number;
}

const PLACEHOLDER: { a?: DataTexture; b?: DataTexture; c?: DataTexture } = {};
function placeholder(which: 'a' | 'b' | 'c'): DataTexture {
  if (!PLACEHOLDER[which]) {
    const v = which === 'a' ? [128, 128, 128, 128] : which === 'b' ? [128, 128, 220, 255] : [255, 0, 0, 255];
    const t = new DataTexture(new Uint8Array(v), 1, 1, RGBAFormat, UnsignedByteType);
    if (which === 'a') t.colorSpace = SRGBColorSpace;
    t.needsUpdate = true;
    PLACEHOLDER[which] = t;
  }
  return PLACEHOLDER[which]!;
}

function toLinear(c: string | Color | undefined, fallback: Color): Color {
  if (c === undefined) return fallback.clone();
  return c instanceof Color ? c.clone() : new Color(c);
}

let offsetCounter = 0;

/**
 * Live handle on a Patina surface: change options at runtime (uniform writes, no recompiles,
 * except `stochastic`, `space`, `projection`, which switch shader variants).
 */
export class Surface {
  readonly kind: SurfaceKind;
  readonly material: MeshStandardMaterial;
  readonly uniforms: Uniforms;
  baked: BakedMaterial | null = null;
  readonly ready: Promise<Surface>;
  private opts: SurfaceOptions;
  private tiling: Tiling;
  /** shader variant switches */
  variant = { space: 0, proj: 0, stochastic: true, decals: true, pom: false };

  constructor(kind: SurfaceKind, material: MeshStandardMaterial, globals: Uniforms, baked: Promise<BakedMaterial>, opts: SurfaceOptions, flags: { grime: () => boolean }) {
    this.kind = kind;
    this.material = material;
    this.opts = { ...opts };
    const def = KINDS[kind];
    this.tiling = def.tiling;
    const seed = opts.offsetSeed ?? ++offsetCounter;
    const off = new Vector3(Math.sin(seed * 12.9898) * 43758.5453 % 1, Math.sin(seed * 78.233) * 12345.678 % 1, Math.sin(seed * 39.425) * 9876.54 % 1);
    this.uniforms = {
      ...globals,
      ptTexA: { value: placeholder('a') },
      ptTexB: { value: placeholder('b') },
      ptTexC: { value: placeholder('c') },
      ptMeanA: { value: new Vector4(0.2, 0.2, 0.2, 0.5) },
      ptMeanB: { value: new Vector4(0.5, 0.5, 0.86, 1) },
      ptMeanC: { value: new Vector4(1, 0, 0, 1) },
      ptIntact: { value: new Vector4(0.2, 0.2, 0.2, 0.8) },
      ptIntact2: { value: new Vector4(0, 1, 1, 1) },
      ptMap: { value: new Vector4(1 / def.tile, def.hexScale, 6, 1) },
      ptLayout: { value: new Vector4(1, 1, 0, def.cellJitter) },
      ptRot: { value: new Vector2(1, 0) },
      ptOffset: { value: off },
      ptTint: { value: new Color(1, 1, 1) },
      ptTint2: { value: new Color(1, 1, 1) },
      ptTintRef: { value: new Color(1, 1, 1) },
      ptTintRef2: { value: new Color(1, 1, 1) },
      ptGround: { value: new Vector4(0, def.graze ?? 0, 0, 0) },
      ptWetP: { value: new Vector4(0, def.porosity ?? 1, def.pooling ?? 1, 0) },
      ptWearP: { value: new Vector4(0.5, 0, def.hideNormal, 1) },
      ptFade0: { value: new Vector4(...def.fade0) },
      ptFade1: { value: new Vector4(...def.fade1) },
      ptWeather: { value: new Vector4(...def.weather) },
      ptEdge: { value: new Vector4(def.edge[0], def.edge[1], 1, 1) },
      ptMisc: { value: new Vector4(0, 0, 0, 0) },
    };
    this.variant.space = opts.space === 'object' ? 1 : 0;
    this.variant.proj = opts.projection === 'top' ? 1 : 0;
    this.variant.stochastic = opts.stochastic ?? true;
    this.variant.decals = opts.decals ?? true;
    this.variant.pom = (def.parallax ?? 0) > 0 && (opts.parallax ?? 1) > 0;
    patchSurfaceMaterial(material, this, flags);
    this.ready = baked.then((b) => {
      this.baked = b;
      const u = this.uniforms;
      u.ptTexA.value = b.texA;
      u.ptTexB.value = b.texB;
      u.ptTexC.value = b.texC;
      (u.ptMeanA.value as Vector4).copy(b.meanA);
      (u.ptMeanB.value as Vector4).copy(b.meanB);
      (u.ptMeanC.value as Vector4).copy(b.meanC);
      (u.ptIntact.value as Vector4).copy(b.intact);
      (u.ptIntact2.value as Vector4).copy(b.intact2);
      (u.ptLayout.value as Vector4).set(b.layout[0], b.layout[1], b.layout[2], def.cellJitter);
      (u.ptWearP.value as Vector4).y = b.featMode;
      if (this.opts.wear === undefined) this.opts.wear = b.defaultWear;
      this.set(this.opts);
      return this;
    });
    this.set(this.opts);
  }

  get options(): Readonly<SurfaceOptions> {
    return this.opts;
  }

  get wear(): number {
    return (this.uniforms.ptWearP.value as Vector4).x;
  }
  set wear(v: number) {
    this.opts.wear = v;
    (this.uniforms.ptWearP.value as Vector4).x = v;
  }

  /** Update any live option. Variant switches trigger one recompile of this material. */
  set(o: SurfaceOptions): this {
    Object.assign(this.opts, o);
    const op = this.opts;
    const u = this.uniforms;
    const def = KINDS[this.kind];
    const tile = (this.baked?.tile ?? def.tile) * (op.scale ?? 1);
    (u.ptMap.value as Vector4).set(1 / tile, def.hexScale, 6, op.normalStrength ?? 1);
    const rot = ((op.rotation ?? 0) * Math.PI) / 180;
    (u.ptRot.value as Vector2).set(Math.cos(rot), Math.sin(rot));
    const wp = u.ptWearP.value as Vector4;
    if (op.wear !== undefined) wp.x = op.wear;
    wp.w = op.macro ?? 1;
    // live colours replace the layer reference colours (see the tint block in glsl.ts). The
    // reference is the authored bake colour, or the measured layer mean when the recipe has none.
    if (this.baked) {
      const ra = this.baked.refA, rb = this.baked.refB;
      (u.ptTintRef.value as Color).copy(ra);
      (u.ptTintRef2.value as Color).copy(rb);
      (u.ptTint.value as Color).copy(toLinear(op.color, ra));
      (u.ptTint2.value as Color).copy(toLinear(op.color2, rb));
      (u.ptMisc.value as Vector4).w = this.baked.intactTint;
      (u.ptGround.value as Vector4).x = (this.baked.heightRange / this.baked.tile) * (def.parallax ?? 0) * (op.parallax ?? 1);
    }
    const wet = u.ptWetP.value as Vector4;
    wet.x = op.wet ?? 0;
    const w = op.weather ?? {};
    (u.ptWeather.value as Vector4).set(w.dirt ?? def.weather[0], w.streaks ?? def.weather[1], w.moss ?? def.weather[2], w.dust ?? def.weather[3]);
    const e = u.ptEdge.value as Vector4;
    e.x = (op.edgeWear ?? 1) * def.edge[0];
    e.w = op.roughness ?? 1;
    (u.ptMisc.value as Vector4).x = op.groundY ?? 0;
    const space = op.space === 'object' ? 1 : 0;
    const proj = op.projection === 'top' ? 1 : 0;
    const stoch = op.stochastic ?? true;
    const decals = op.decals ?? true;
    const pom = (def.parallax ?? 0) > 0 && (op.parallax ?? 1) > 0;
    const v = this.variant;
    if (v.space !== space || v.proj !== proj || v.stochastic !== stoch || v.decals !== decals || v.pom !== pom) {
      v.space = space;
      v.proj = proj;
      v.stochastic = stoch;
      v.decals = decals;
      v.pom = pom;
      this.material.needsUpdate = true;
    }
    return this;
  }

  /** `#define` block for the current variant. */
  defines(grime: boolean, decalsAvailable: boolean): string {
    const v = this.variant;
    const t = !v.stochastic ? 3 : this.tiling === 'cells' ? 1 : this.tiling === 'hexq' ? 2 : this.tiling === 'hexu' ? 4 : 0;
    const rot = KINDS[this.kind].rotate ? 1 : 0;
    return [
      `#define PT_TILING ${t}`,
      `#define PT_ROTATE ${rot}`,
      `#define PT_SPACE ${v.space}`,
      `#define PT_PROJ ${v.proj}`,
      `#define PT_GRIME ${grime ? 1 : 0}`,
      `#define PT_DECALS ${v.decals && decalsAvailable ? 1 : 0}`,
      `#define PT_POM ${v.pom ? 1 : 0}`,
      '#define PT_CURV',
      '',
    ].join('\n');
  }

  cacheKey(grime: boolean, decalsAvailable: boolean): string {
    const v = this.variant;
    return `pt:${v.stochastic ? this.tiling : 'plain'}${KINDS[this.kind].rotate ? 'r' : ''}${v.space}${v.proj}${grime ? 'g' : ''}${v.decals && decalsAvailable ? 'd' : ''}${v.pom ? 'p' : ''}`;
  }

  dispose(): void {
    this.baked?.texA.dispose();
    this.baked?.texB.dispose();
    this.baked?.texC.dispose();
  }
}

/** Flags read at compile time (whether a grime volume / decal set exists). */
export interface PatchFlags {
  grime: () => boolean;
  decals?: () => boolean;
}

const patched = new WeakSet<Material>();

function patchSurfaceMaterial(material: MeshStandardMaterial, surface: Surface, flags: { grime: () => boolean; decals?: () => boolean }): void {
  if (patched.has(material)) throw new Error('Patina: material already has a Patina surface');
  patched.add(material);
  const prevCompile = material.onBeforeCompile;
  const prevKey = material.customProgramCacheKey;
  material.onBeforeCompile = function (shader: WebGLProgramParametersWithUniforms, renderer) {
    prevCompile.call(this, shader, renderer);
    const grime = flags.grime();
    const decals = flags.decals ? flags.decals() : true;
    const defs = surface.defines(grime, decals);
    Object.assign(shader.uniforms, surface.uniforms);
    let vs = shader.vertexShader;
    if (!vs.includes('vPtPos')) {
      vs = vs.replace('void main() {', defs + SURFACE_VERT_PARS + '\nvoid main() {');
      vs = vs.replace('#include <project_vertex>', '#include <project_vertex>\n' + SURFACE_VERT_MAIN);
      shader.vertexShader = vs;
    }
    let fs = shader.fragmentShader;
    if (!fs.includes('ptTexA')) {
      fs = fs.replace('void main() {', defs + SURFACE_FRAG_PARS + '\nvoid main() {');
      fs = fs.replace('#include <normal_fragment_maps>', SURFACE_FRAG_MAIN + '\n#include <normal_fragment_maps>');
      fs = fs.replace('#include <aomap_fragment>', SURFACE_AO + '\n#include <aomap_fragment>');
      shader.fragmentShader = fs;
    }
  };
  material.customProgramCacheKey = function () {
    const grime = flags.grime();
    const decals = flags.decals ? flags.decals() : true;
    return prevKey.call(this) + '|' + surface.cacheKey(grime, decals);
  };
  // the surface replaces whatever texture mapping the material had
  material.normalMap = null;
  material.bumpMap = null;
  material.needsUpdate = true;
}
