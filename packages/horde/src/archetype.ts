import {
  DataTexture,
  DataUtils,
  FloatType,
  HalfFloatType,
  LinearFilter,
  RGBAFormat,
  type BufferGeometry,
  type IUniform,
  type Material,
  type MeshDepthMaterial,
  type MeshDistanceMaterial,
  type MeshStandardMaterial,
  type Object3D,
  type AnimationClip,
} from 'three';
import { bakeCharacter, halfFloatError, type BakeOptions, type BakedClip } from './bake';
import { DEFAULT_LODS, simplifyGeometry, type LodLevel } from './lod';
import { makePrepassDepthMaterial, makeShadowMaterials, patchHordeMaterial } from './material';
import type { HordeWasm } from './wasm';

export interface ActionOptions {
  clip: string;
  /** Loop the clip (for `min..max` seconds) instead of playing it once. */
  loop?: boolean;
  min?: number;
  max?: number;
  /** Relative probability when an agent spontaneously performs an action at a POI. */
  weight?: number;
}

export interface LocomotionOptions {
  /** Idle clip(s); agents pick one at random. */
  idle?: string | string[];
  walk?: string;
  run?: string;
  /** Override the auto-estimated ground speeds (m/s at scale 1). */
  walkSpeed?: number;
  runSpeed?: number;
}

export interface ArchetypeOptions extends BakeOptions {
  /** Number of LOD levels (1..4) generated automatically. Default 3. */
  lods?: number;
  /** Override LOD generation (ratio / error / normal tolerance per level). */
  lodLevels?: LodLevel[];
  /** Far edge of each LOD except the last (metres, before `lodScale`). Default [14, 40, 110]. */
  lodDistances?: number[];
  /** Which LODs cast shadows. Default: all but the coarsest of 3+. */
  castShadow?: boolean | boolean[];
  locomotion?: LocomotionOptions;
  actions?: ActionOptions[];
  /** Collision radius in metres at scale 1 (default: from the rest-pose footprint). */
  radius?: number;
  /** Bone texture precision. 'auto' = float32 when linear float filtering is available. */
  precision?: 'auto' | 'float' | 'half';
  /** Hook to tweak each part material (a clone) before Horde patches it. */
  material?: (m: Material, part: string) => Material | void;
  name?: string;
}

export interface ArchetypePart {
  name: string;
  material: Material;
  prepassMaterial: MeshDepthMaterial;
  depthMaterial: MeshDepthMaterial;
  distanceMaterial: MeshDistanceMaterial;
  /** One geometry per LOD (shared attributes, non-instanced). */
  lods: BufferGeometry[];
}

export interface ArchetypeStats {
  joints: number;
  frames: number;
  textureBytes: number;
  precision: 'float' | 'half';
  /** Worst vertex error a half-float bone texture would introduce (model units). */
  halfFloatError: number;
  bakeMs: number;
  simplifyMs: number;
  /** Triangles per LOD (all parts). */
  triangles: number[];
  /** Simplifier error per LOD (model units). */
  lodError: number[];
}

/** A baked, LOD'ed, GPU-ready character type. Created with `horde.createArchetype()`. */
export class HordeArchetype {
  readonly name: string;
  readonly clips: BakedClip[];
  readonly boneTexture: DataTexture;
  readonly uniforms: Record<string, IUniform>;
  readonly parts: ArchetypePart[];
  readonly lodCount: number;
  lodDistances: number[];
  readonly castShadow: boolean[];
  /** Standing height (m) at scale 1. */
  readonly height: number;
  readonly radius: number;
  readonly boundCenterY: number;
  readonly boundRadius: number;
  readonly locomotion: { idle: number[]; walk: number; walkSpeed: number; run: number; runSpeed: number };
  readonly actions: Array<{ clip: number; loop: boolean; min: number; max: number; weight: number }>;
  readonly stats: ArchetypeStats;

  constructor(wasm: HordeWasm, source: { scene: Object3D; animations: AnimationClip[] }, options: ArchetypeOptions, debug: IUniform<number>, floatLinear: boolean) {
    const t0 = performance.now();
    const baked = bakeCharacter(source.scene, source.animations, options);
    const t1 = performance.now();
    this.name = options.name ?? source.scene.name ?? 'archetype';
    this.clips = baked.clips;
    this.height = baked.characterHeight;
    this.boundCenterY = baked.boundCenterY;
    this.boundRadius = baked.boundRadius;
    this.radius = options.radius ?? Math.max(0.15, Math.min(baked.footprint * 0.75, this.height * 0.3));

    // ---- bone texture
    const precision = options.precision === 'half' || (options.precision !== 'float' && !floatLinear) ? 'half' : 'float';
    let tex: DataTexture;
    if (precision === 'half') {
      const h = new Uint16Array(baked.data.length);
      for (let i = 0; i < h.length; i++) h[i] = DataUtils.toHalfFloat(baked.data[i]);
      tex = new DataTexture(h, baked.width, baked.height, RGBAFormat, HalfFloatType);
    } else {
      tex = new DataTexture(baked.data, baked.width, baked.height, RGBAFormat, FloatType);
    }
    tex.minFilter = tex.magFilter = LinearFilter;
    tex.generateMipmaps = false;
    tex.flipY = false;
    tex.needsUpdate = true;
    tex.name = `horde.bones.${this.name}`;
    this.boneTexture = tex;
    this.uniforms = {
      hordeBones: { value: tex },
      hordeBoneTexel: { value: { x: 1 / baked.width, y: 1 / baked.height } },
      hordeDebug: debug,
    };

    // ---- LODs
    const nl = Math.min(Math.max(options.lods ?? 3, 1), 4);
    const levels = (options.lodLevels ?? DEFAULT_LODS).slice(0, nl);
    this.lodCount = levels.length;
    this.lodDistances = (options.lodDistances ?? [14, 40, 110]).slice();
    const cs = options.castShadow;
    this.castShadow = Array.from({ length: this.lodCount }, (_, l) =>
      Array.isArray(cs) ? cs[l] ?? false : cs === undefined ? l < Math.max(1, this.lodCount - 1) || this.lodCount === 1 : cs,
    );
    const triangles = new Array(this.lodCount).fill(0);
    const lodError = new Array(this.lodCount).fill(0);
    const t2 = performance.now();
    this.parts = baked.parts.map((p) => {
      const lods: BufferGeometry[] = [];
      for (let l = 0; l < this.lodCount; l++) {
        if (l === 0 || levels[l].ratio >= 1) {
          lods.push(p.geometry);
          triangles[l] += (p.geometry.getIndex()?.count ?? 0) / 3;
          continue;
        }
        const r = simplifyGeometry(wasm, p.geometry, levels[l], this.height, p.restPosition);
        lods.push(r.geometry);
        triangles[l] += r.triangles;
        lodError[l] = Math.max(lodError[l], r.error);
      }
      // part material: a clone with the base colour moved into the vertex attribute
      let mat = p.material.clone();
      const std = mat as MeshStandardMaterial;
      if (std.color) std.color.setRGB(1, 1, 1);
      (mat as { vertexColors?: boolean }).vertexColors = false;
      if ((mat as { skinning?: boolean }).skinning) (mat as { skinning?: boolean }).skinning = false;
      mat = options.material?.(mat, p.name) ?? mat;
      patchHordeMaterial(mat, { kind: 'skin', uniforms: this.uniforms, color: true });
      const shadow = makeShadowMaterials('skin', this.uniforms);
      return {
        name: p.name,
        material: mat,
        prepassMaterial: makePrepassDepthMaterial('skin', this.uniforms),
        depthMaterial: shadow.depth,
        distanceMaterial: shadow.distance,
        lods,
      };
    });
    const t3 = performance.now();

    // ---- locomotion + actions
    const idx = (n?: string) => (n === undefined ? -1 : this.clipIndex(n));
    const loco = options.locomotion ?? {};
    const find = (re: RegExp) => this.clips.findIndex((c) => re.test(c.name));
    const idleNames = loco.idle === undefined ? [] : Array.isArray(loco.idle) ? loco.idle : [loco.idle];
    const idle = idleNames.length ? idleNames.map((n) => idx(n)).filter((i) => i >= 0) : [Math.max(0, find(/idle|survey|stand/i))];
    const walk = loco.walk !== undefined ? idx(loco.walk) : find(/walk/i);
    const run = loco.run !== undefined ? idx(loco.run) : find(/run/i);
    const est = (i: number, fallback: number) => (i >= 0 && this.clips[i].speed > 0.05 ? this.clips[i].speed : fallback);
    const walkSpeed = loco.walkSpeed ?? est(walk, 1.3 * (this.height / 1.75));
    let runSpeed = loco.runSpeed ?? est(run, walkSpeed * 2.4);
    if (runSpeed < walkSpeed * 1.3) runSpeed = walkSpeed * 2.2;
    this.locomotion = { idle, walk, walkSpeed, run, runSpeed };
    this.actions = (options.actions ?? []).map((a) => ({
      clip: idx(a.clip),
      loop: a.loop ?? false,
      min: a.min ?? 3,
      max: a.max ?? 8,
      weight: a.weight ?? 1,
    })).filter((a) => a.clip >= 0);

    this.stats = {
      joints: baked.jointCount,
      frames: baked.height,
      textureBytes: baked.width * baked.height * 4 * (precision === 'half' ? 2 : 4),
      precision,
      halfFloatError: halfFloatError(baked.data, this.boundRadius),
      bakeMs: t1 - t0,
      simplifyMs: t3 - t2,
      triangles,
      lodError,
    };
  }

  clipIndex(name: string): number {
    const i = this.clips.findIndex((c) => c.name === name);
    if (i < 0) throw new Error(`Horde: archetype "${this.name}" has no clip "${name}"`);
    return i;
  }

  hasClip(name: string): boolean {
    return this.clips.some((c) => c.name === name);
  }

  dispose(): void {
    this.boneTexture.dispose();
    for (const p of this.parts) {
      p.material.dispose();
      p.prepassMaterial.dispose();
      p.depthMaterial.dispose();
      p.distanceMaterial.dispose();
      for (const g of new Set(p.lods)) g.dispose();
    }
  }
}
