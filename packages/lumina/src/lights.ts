/**
 * Lumina's many-lights registry.
 *
 * Three sources feed one GPU light table (see lights-glsl.ts for the layout):
 *   1. user lights        `lumina.lights.add({ type: 'spot', ... })`
 *   2. adopted three lights  Point / Spot / RectArea lights found in the scene. While Lumina is
 *      enabled they are removed from three's forward pass (their `layers.mask` is set to 0 and
 *      restored on disable) so nothing is lit twice; Lumina shades them deferred, with physical
 *      size, DF soft shadows and bounce. `light.userData.luminaLight = false` opts a light out.
 *   3. emitter lights     derived from emissive meshes (tube / rect / sphere fitted to the
 *      geometry). They only add the glossy specular lobe: their diffuse light already reaches
 *      the scene through the radiance volume and screen-space GI.
 *
 * Every frame `pack()` resolves world transforms, picks at most MAX_LIGHTS by importance and
 * writes the table. Nothing is allocated per frame.
 */
import {
  Box3,
  Color,
  DataTexture,
  DoubleSide,
  BackSide,
  FloatType,
  NearestFilter,
  RGBAFormat,
  Vector3,
} from 'three';
import type { BufferGeometry, Curve, Light, Material, Mesh, Object3D, PointLight, RectAreaLight, SpotLight, Texture } from 'three';
import { LIGHT_TEXELS, MAX_LIGHTS } from './lights-glsl';
import { textureAverage } from './scene-extract';

export type LuminaLightType = 'sphere' | 'spot' | 'tube' | 'rect';
export type LightSource = 'user' | 'three' | 'emissive';

export interface LuminaLightParams {
  type?: LuminaLightType;
  /** World position, or local to `parent`. */
  position?: Vector3 | [number, number, number];
  /** Spot direction / tube axis / rect emission normal (world, or local to `parent`). */
  direction?: Vector3 | [number, number, number];
  /** Rect only: the height axis (orthogonalised against `direction`). Default +Y. */
  up?: Vector3 | [number, number, number];
  color?: Color | string | number;
  /** Candela for sphere/spot/tube (same unit as three's Point/SpotLight), nits for rect (as RectAreaLight). */
  intensity?: number;
  /** Physical radius in metres (sphere, spot, tube). Default 0.05. */
  radius?: number;
  /** Tube length in metres. */
  length?: number;
  /** Rect size in metres. */
  width?: number;
  height?: number;
  /** Influence radius in metres (windowed falloff). 0 = automatic from intensity. */
  range?: number;
  /** Spot cone half-angle (radians) and penumbra (0..1), as three's SpotLight. */
  angle?: number;
  penumbra?: number;
  decay?: number;
  castShadow?: boolean;
  twoSided?: boolean;
  /** Multipliers for the diffuse / specular contribution. */
  diffuse?: number;
  specular?: number;
  /** Follow this object (position/direction are then in its local space). */
  parent?: Object3D | null;
}

const _v = new Vector3();
const _v2 = new Vector3();

export class LuminaLight {
  type: LuminaLightType;
  readonly position = new Vector3();
  readonly direction = new Vector3(0, -1, 0);
  readonly up = new Vector3(0, 1, 0);
  readonly color = new Color(1, 1, 1);
  intensity = 10;
  radius = 0.05;
  length = 1;
  width = 1;
  height = 1;
  range = 0;
  angle = Math.PI / 4;
  penumbra = 0.2;
  decay = 2;
  castShadow = true;
  twoSided = false;
  diffuse = 1;
  specular = 1;
  visible = true;
  parent: Object3D | null = null;
  readonly source: LightSource;

  /** @internal world-space cache, filled by pack() */
  readonly _wp = new Vector3();
  /** @internal */
  readonly _wd = new Vector3();
  /** @internal */
  readonly _wt = new Vector3();
  /** @internal */
  _score = 0;
  /** @internal */
  _seen = 0;

  constructor(params: LuminaLightParams = {}, source: LightSource = 'user') {
    this.source = source;
    this.type = params.type ?? 'sphere';
    this.set(params);
  }

  set(p: LuminaLightParams): this {
    if (p.type) this.type = p.type;
    if (p.position) Array.isArray(p.position) ? this.position.fromArray(p.position) : this.position.copy(p.position);
    if (p.direction) Array.isArray(p.direction) ? this.direction.fromArray(p.direction) : this.direction.copy(p.direction);
    if (p.up) Array.isArray(p.up) ? this.up.fromArray(p.up) : this.up.copy(p.up);
    if (p.color !== undefined) this.color.set(p.color);
    if (p.intensity !== undefined) this.intensity = p.intensity;
    if (p.radius !== undefined) this.radius = p.radius;
    if (p.length !== undefined) this.length = p.length;
    if (p.width !== undefined) this.width = p.width;
    if (p.height !== undefined) this.height = p.height;
    if (p.range !== undefined) this.range = p.range;
    if (p.angle !== undefined) this.angle = p.angle;
    if (p.penumbra !== undefined) this.penumbra = p.penumbra;
    if (p.decay !== undefined) this.decay = p.decay;
    if (p.castShadow !== undefined) this.castShadow = p.castShadow;
    if (p.twoSided !== undefined) this.twoSided = p.twoSided;
    if (p.diffuse !== undefined) this.diffuse = p.diffuse;
    if (p.specular !== undefined) this.specular = p.specular;
    if (p.parent !== undefined) this.parent = p.parent;
    return this;
  }
}

interface Adopted {
  light: LuminaLight;
  mask: number;
}

/** An emissive mesh turned into one or more specular-only area lights. */
interface Emitter {
  mesh: Mesh;
  material: Material & { emissive?: Color; emissiveIntensity?: number; emissiveMap?: Texture | null };
  avg: Color | null;
  override: Color | null;
  lights: LuminaLight[];
  /** local-space shape: for rect/sphere/tube(box fit): centre + 3 half-extent axes; for tube paths: points */
  center: Vector3;
  axes: Vector3[];
  points: Vector3[] | null;
  tubeRadius: number;
  /** index of the axis used as normal (rect) / length (tube) */
  main: number;
  /** projected emitting area factor (m^2 per unit radiance -> candela) for sphere/tube */
  kind: LuminaLightType;
}

function isVisibleChain(o: Object3D | null): boolean {
  for (let p = o; p; p = p.parent) if (!p.visible) return false;
  return true;
}

export interface LightStats {
  total: number;
  packed: number;
  adopted: number;
  emitters: number;
}

export class LuminaLights {
  /** Master switch for the many-lights path (deferred shading, shadows, bounce, forward). */
  enabled = true;
  /** Global multiplier. */
  intensity = 1;
  /**
   * Local-light shadows. `contact`: screen-space shadow march from the receiver towards the light
   * (thin geometry the voxels miss: bodywork shells, poles, railings). `contactLength`: minimum march
   * length (m); `screenLength`: march length used when the light is farther (m, capped by the light
   * distance).
   */
  readonly shadows = { enabled: true, softness: 1, contact: true, contactLength: 0.25, screenLength: 1.5 };
  /** Inject local lights into the radiance volume (they bounce). */
  bounce = true;
  /** Emissive meshes as specular area lights. Rebuilt on setScene()/invalidate(). */
  /**
   * `shadows`: DF shadows for emitter lights (off: emitters mounted on walls self-shadow in the DF).
   * `screenShadows`: screen-space-only shadows for them (stops lamp speculars leaking through
   * visible thin shells such as car bodywork around a head lamp).
   */
  readonly emissive = { enabled: true, specular: 1, minRadiance: 0.4, shadows: false, screenShadows: true };
  /**
   * Which three.js lights Lumina takes over: 'all' Point/Spot/RectArea lights (default), only
   * 'flagged' ones (`userData.luminaLight = true`), or 'none'. `userData.luminaLight = false`
   * always keeps a light in three's forward pass.
   */
  adopt: 'all' | 'flagged' | 'none' = 'all';
  /** Lumina lights on transparent materials and in non-main renders (env probe captures). */
  forward = true;
  /** Default physical radius (m) for adopted three lights without `userData.luminaRadius`. */
  defaultRadius = 0.06;
  /** Illuminance at which an automatic range ends (scene units). */
  cutoff = 0.05;
  readonly stats: LightStats = { total: 0, packed: 0, adopted: 0, emitters: 0 };

  readonly texture: DataTexture;
  /** Number of lights in the table this frame. */
  count = 0;
  /** Lights with a diffuse term; they occupy the first `diffuseCount` table rows. */
  diffuseCount = 0;

  private readonly data: Float32Array;
  private readonly user: LuminaLight[] = [];
  private readonly adopted = new Map<Light, Adopted>();
  private emitters: Emitter[] = [];
  private readonly active: LuminaLight[] = [];
  private frame = 1;
  private readonly cam = new Vector3();
  private readonly byScore = (a: LuminaLight, b: LuminaLight) => b._score - a._score;

  constructor() {
    const w = LIGHT_TEXELS + 1;
    this.data = new Float32Array(w * 4 * MAX_LIGHTS);
    this.texture = new DataTexture(this.data, w, MAX_LIGHTS, RGBAFormat, FloatType);
    this.texture.minFilter = this.texture.magFilter = NearestFilter;
    this.texture.generateMipmaps = false;
    this.texture.needsUpdate = true;
  }

  // ---- public API ---------------------------------------------------------------------------

  /** Add a Lumina light. Returns the handle; mutate its fields at any time. */
  add(params: LuminaLightParams = {}): LuminaLight {
    const l = new LuminaLight(params, 'user');
    this.user.push(l);
    return l;
  }

  remove(light: LuminaLight): void {
    const i = this.user.indexOf(light);
    if (i >= 0) this.user.splice(i, 1);
  }

  /** Lights added with `add()`. */
  get userLights(): readonly LuminaLight[] {
    return this.user;
  }

  /** Give a three light back to three's forward pass (until it is adopted again). */
  release(light: Light): void {
    const a = this.adopted.get(light);
    if (!a) return;
    light.layers.mask = a.mask;
    this.adopted.delete(light);
  }

  /** The Lumina handle of an adopted three light (to tweak radius etc. beyond userData). */
  handleOf(light: Light): LuminaLight | undefined {
    return this.adopted.get(light)?.light;
  }

  // ---- internals (called by Lumina) -----------------------------------------------------------

  /** @internal */
  beginFrame(): void {
    this.frame++;
  }

  /** @internal traverseVisible visitor for three lights. */
  visitThreeLight(o: Light): void {
    const l = o as Light & { isPointLight?: boolean; isSpotLight?: boolean; isRectAreaLight?: boolean };
    if (!l.isPointLight && !l.isSpotLight && !l.isRectAreaLight) return;
    const flag = l.userData.luminaLight as boolean | undefined;
    if (!this.enabled || flag === false || this.adopt === 'none' || (this.adopt === 'flagged' && flag !== true)) {
      if (this.adopted.has(l)) this.release(l);
      return;
    }
    let a = this.adopted.get(l);
    if (!a) {
      a = { light: new LuminaLight({}, 'three'), mask: l.layers.mask };
      this.adopted.set(l, a);
    }
    l.layers.mask = 0; // out of three's forward pass (and its shadow maps)
    const h = a.light;
    h._seen = this.frame;
    l.updateWorldMatrix(true, false);
    const e = l.matrixWorld.elements;
    h.position.set(e[12], e[13], e[14]);
    h.color.copy(l.color);
    h.intensity = l.intensity;
    h.castShadow = l.userData.luminaShadow !== false;
    const ud = l.userData;
    if (l.isRectAreaLight) {
      const r = l as unknown as RectAreaLight;
      h.type = 'rect';
      h.width = r.width;
      h.height = r.height;
      h.range = (ud.luminaRange as number | undefined) ?? 0;
      // three's rect light emits along local -Z; X = width, Y = height
      h.direction.set(-e[8], -e[9], -e[10]).normalize();
      h.up.set(e[4], e[5], e[6]).normalize();
      h.twoSided = !!ud.luminaTwoSided;
      h.decay = 2;
      return;
    }
    const pl = l as unknown as PointLight;
    h.range = pl.distance;
    h.decay = pl.decay;
    h.radius = (ud.luminaRadius as number | undefined) ?? this.defaultRadius;
    if (l.isSpotLight) {
      const s = l as unknown as SpotLight;
      h.type = 'spot';
      s.target.updateWorldMatrix(true, false);
      const te = s.target.matrixWorld.elements;
      h.direction.set(te[12] - e[12], te[13] - e[13], te[14] - e[14]);
      if (h.direction.lengthSq() < 1e-10) h.direction.set(0, -1, 0);
      h.direction.normalize();
      h.angle = s.angle;
      h.penumbra = s.penumbra;
    } else {
      const len = (ud.luminaLength as number | undefined) ?? 0;
      if (len > 0) {
        h.type = 'tube';
        h.length = len;
        h.direction.set(e[4], e[5], e[6]).normalize(); // local Y
      } else h.type = 'sphere';
    }
  }

  /** @internal Restore every adopted light to three's forward pass. */
  restoreAll(): void {
    for (const [l, a] of this.adopted) l.layers.mask = a.mask;
    this.adopted.clear();
  }

  /** @internal Fit emissive meshes. Called on setScene / full invalidate. */
  buildEmitters(root: Object3D): void {
    const list: Emitter[] = [];
    const box = new Box3();
    root.updateMatrixWorld(true);
    root.traverse((o) => {
      const mesh = o as Mesh;
      if (!(mesh as unknown as { isMesh?: boolean }).isMesh) return;
      if ((mesh as unknown as { isInstancedMesh?: boolean }).isInstancedMesh) return;
      if (mesh.userData.luminaLight === false || mesh.userData.luminaLightShape === 'none') return;
      for (let p: Object3D | null = mesh; p; p = p.parent) if (p.userData.luminaIgnore) return;
      const mat = (Array.isArray(mesh.material) ? mesh.material[0] : mesh.material) as Emitter['material'];
      if (!mat || !mat.emissive) return;
      const override = mesh.userData.luminaEmissive !== undefined ? new Color(mesh.userData.luminaEmissive) : null;
      if (!override && mat.emissive.getHex() === 0) return;
      const geom = mesh.geometry as BufferGeometry & { parameters?: Record<string, unknown> };
      if (!geom.boundingBox) geom.computeBoundingBox();
      box.copy(geom.boundingBox!);
      const em: Emitter = {
        mesh, material: mat, avg: textureAverage(mat.emissiveMap), override, lights: [],
        center: box.getCenter(new Vector3()), axes: [], points: null, tubeRadius: 0, main: 0, kind: 'sphere',
      };
      const size = box.getSize(new Vector3()).multiplyScalar(0.5);
      em.axes = [new Vector3(size.x, 0, 0), new Vector3(0, size.y, 0), new Vector3(0, 0, size.z)];
      // world-space extents decide the shape
      const wl = em.axes.map((a) => worldLen(a, mesh));
      const order = [0, 1, 2].sort((i, j) => wl[j] - wl[i]);
      const forced = mesh.userData.luminaLightShape as LuminaLightType | undefined;
      const path = geom.type === 'TubeGeometry' ? (geom.parameters?.path as Curve<Vector3> | undefined) : undefined;
      if (path && !forced) {
        em.kind = 'tube';
        em.tubeRadius = (geom.parameters?.radius as number | undefined) ?? 0.05;
        const len = path.getLength() * Math.cbrt(Math.abs(mesh.matrixWorld.determinant()) || 1);
        const segs = Math.max(1, Math.min(8, Math.ceil(len / 1.2)));
        em.points = [];
        for (let i = 0; i <= segs; i++) em.points.push(path.getPointAt(i / segs, new Vector3()));
        for (let i = 0; i < segs; i++) em.lights.push(new LuminaLight({ type: 'tube' }, 'emissive'));
      } else {
        const [a0, a1, a2] = order;
        let kind: LuminaLightType = forced ?? (wl[a0] > 3 * wl[a1] ? 'tube' : wl[a2] < 0.3 * wl[a1] ? 'rect' : 'sphere');
        if (kind === 'spot') kind = 'sphere';
        if (!forced && kind === 'sphere' && wl[a0] > 1.5) return;
        em.kind = kind;
        em.main = kind === 'tube' ? a0 : a2;
        const l = new LuminaLight({ type: kind }, 'emissive');
        if (kind === 'rect') {
          const plane = geom.type === 'PlaneGeometry';
          l.twoSided = !plane || mat.side === DoubleSide;
          if (plane && mat.side === BackSide) em.axes[2].negate();
        }
        em.lights.push(l);
      }
      list.push(em);
    });
    this.emitters = list;
  }

  /** @internal Resolve transforms, select and upload. Returns the number of packed lights. */
  pack(camPos: Vector3): number {
    const act = this.active;
    act.length = 0;
    this.cam.copy(camPos);
    let emitterCount = 0;
    if (this.enabled) {
      for (const l of this.user) {
        if (!l.visible || l.intensity <= 0 || (l.parent && !isVisibleChain(l.parent))) continue;
        this.resolve(l);
        act.push(l);
      }
      for (const [, a] of this.adopted) {
        const l = a.light;
        if (l._seen !== this.frame || l.intensity <= 0) continue;
        this.resolve(l);
        act.push(l);
      }
      if (this.emissive.enabled && this.emissive.specular > 0) {
        for (const em of this.emitters) {
          if (!isVisibleChain(em.mesh)) continue;
          emitterCount += this.resolveEmitter(em, act);
        }
      }
      // forget lights that left the scene long ago (gives their layers back)
      for (const [tl, a] of this.adopted) if (this.frame - a.light._seen > 120) this.release(tl);
    }
    this.stats.total = act.length;
    this.stats.adopted = this.adopted.size;
    this.stats.emitters = emitterCount;
    if (act.length > MAX_LIGHTS) act.sort(this.byScore);
    const n = Math.min(act.length, MAX_LIGHTS);
    const d = this.data;
    const W = (LIGHT_TEXELS + 1) * 4;
    // lights with a diffuse term first: the volume injection loops only over those
    let k = 0;
    for (let i = 0; i < n; i++) if (act[i].diffuse > 0) this.write(act[i], d, k++ * W);
    this.diffuseCount = k;
    for (let i = 0; i < n; i++) if (!(act[i].diffuse > 0)) this.write(act[i], d, k++ * W);
    this.count = n;
    this.stats.packed = n;
    if (n > 0 || this.texture.userData.lastCount !== 0) this.texture.needsUpdate = true;
    this.texture.userData.lastCount = n;
    return n;
  }

  // ---- packing --------------------------------------------------------------------------------

  private resolve(l: LuminaLight): void {
    const p = l.parent;
    if (p) {
      l._wp.copy(l.position).applyMatrix4(p.matrixWorld);
      l._wd.copy(l.direction).transformDirection(p.matrixWorld);
      l._wt.copy(l.up).transformDirection(p.matrixWorld);
    } else {
      l._wp.copy(l.position);
      l._wd.copy(l.direction).normalize();
      l._wt.copy(l.up).normalize();
    }
    if (l._wd.lengthSq() < 1e-10) l._wd.set(0, -1, 0);
    l._score = this.score(l);
  }

  private score(l: LuminaLight): number {
    const c = l.color;
    const lum = (0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b) * l.intensity * (l.type === 'rect' ? l.width * l.height : 1);
    const d = Math.max(l._wp.distanceTo(this.cam) - 0.5 * this.rangeOf(l), 1);
    return (lum / (d * d)) * (l.source === 'emissive' ? 0.5 : 1);
  }

  private rangeOf(l: LuminaLight): number {
    if (l.range > 0) return l.range;
    const c = l.color;
    const peak = Math.max(c.r, c.g, c.b) * l.intensity * (l.type === 'rect' ? l.width * l.height : 1);
    return Math.min(Math.max(Math.sqrt(Math.max(peak, 0) / Math.max(this.cutoff, 1e-4)), 1), 120);
  }

  private resolveEmitter(em: Emitter, out: LuminaLight[]): number {
    const m = em.material;
    const mw = em.mesh.matrixWorld;
    // live radiance: follows emissiveIntensity / colour changes (flicker, blinkers)
    const L = _col;
    if (em.override) L.copy(em.override);
    else {
      L.copy(m.emissive!).multiplyScalar(m.emissiveIntensity ?? 1);
      if (em.avg) L.multiply(em.avg);
    }
    const lum = 0.2126 * L.r + 0.7152 * L.g + 0.0722 * L.b;
    if (lum < this.emissive.minRadiance) return 0;
    const spec = this.emissive.specular;
    let n = 0;
    if (em.points) {
      const r = em.tubeRadius * Math.cbrt(Math.abs(mw.determinant()) || 1);
      for (let i = 0; i < em.lights.length; i++) {
        const l = em.lights[i];
        const a = _v.copy(em.points[i]).applyMatrix4(mw);
        const b = _v2.copy(em.points[i + 1]).applyMatrix4(mw);
        l._wp.addVectors(a, b).multiplyScalar(0.5);
        l._wd.subVectors(b, a);
        const len = l._wd.length();
        if (len < 1e-5) continue;
        l._wd.divideScalar(len);
        l.length = len;
        l.radius = r;
        this.setEmitterLight(l, L, 2 * r * (len + 2 * r), spec);
        out.push(l);
        n++;
      }
      return n;
    }
    const l = em.lights[0];
    l._wp.copy(em.center).applyMatrix4(mw);
    const ax = em.axes;
    if (em.kind === 'rect') {
      // normal = thinnest axis; width = largest of the remaining two
      const i0 = em.main;
      const i1 = (i0 + 1) % 3, i2 = (i0 + 2) % 3;
      l._wd.copy(ax[i0]).transformDirection(mw);
      const w1 = worldLen(ax[i1], em.mesh), w2 = worldLen(ax[i2], em.mesh);
      const [iw, ih] = w1 >= w2 ? [i1, i2] : [i2, i1];
      l._wt.copy(ax[ih]).transformDirection(mw); // height axis
      l.width = 2 * Math.max(w1, w2);
      l.height = 2 * Math.min(w1, w2);
      void iw;
      this.setEmitterLight(l, L, 1, spec);
    } else if (em.kind === 'tube') {
      const len = 2 * worldLen(ax[em.main], em.mesh);
      const i1 = (em.main + 1) % 3, i2 = (em.main + 2) % 3;
      const r = 0.5 * (worldLen(ax[i1], em.mesh) + worldLen(ax[i2], em.mesh));
      l._wd.copy(ax[em.main]).transformDirection(mw);
      l.radius = r;
      l.length = Math.max(len - 2 * r, 0.01);
      this.setEmitterLight(l, L, 2 * r * len, spec);
    } else {
      const r = (worldLen(ax[0], em.mesh) + worldLen(ax[1], em.mesh) + worldLen(ax[2], em.mesh)) / 3;
      l.radius = r;
      this.setEmitterLight(l, L, Math.PI * r * r, spec);
    }
    out.push(l);
    return 1;
  }

  /** radiance L over a projected area A (m^2): candela = L * A (rect lights take radiance directly). */
  private setEmitterLight(l: LuminaLight, L: Color, area: number, spec: number): void {
    l.color.copy(L);
    l.intensity = l.type === 'rect' ? 1 : area;
    l.diffuse = 0;
    l.specular = spec;
    // emitters usually sit within a voxel or two of the surface they are mounted on; DF shadows
    // would make them self-shadow that surface, so they are unshadowed unless asked otherwise
    l.castShadow = this.emissive.shadows;
    l.range = 0;
    l._score = this.score(l);
  }

  private write(l: LuminaLight, d: Float32Array, o: number): void {
    const p = l._wp, dir = l._wd;
    const range = this.rangeOf(l);
    const k = l.intensity;
    const c = l.color;
    const type = l.type === 'sphere' ? 0 : l.type === 'spot' ? 1 : l.type === 'tube' ? 2 : 3;
    const ssOnly = l.source === 'emissive' && !l.castShadow && this.emissive.screenShadows && this.shadows.enabled;
    const flags = (l.castShadow && this.shadows.enabled ? 1 : 0) | (l.twoSided ? 2 : 0) | (l.source === 'emissive' ? 4 : 0) | (ssOnly ? 8 : 0);
    // T0
    d[o] = p.x; d[o + 1] = p.y; d[o + 2] = p.z; d[o + 3] = range;
    // T1
    d[o + 4] = c.r * k; d[o + 5] = c.g * k; d[o + 6] = c.b * k; d[o + 7] = l.decay;
    // T2
    d[o + 8] = dir.x; d[o + 9] = dir.y; d[o + 10] = dir.z;
    d[o + 11] = l.type === 'rect' ? 0.5 * l.height : Math.max(l.radius, 1e-3);
    // T3
    let bx = p.x, by = p.y, bz = p.z, br = range + Math.max(l.radius, 0);
    if (l.type === 'spot') {
      const cosO = Math.cos(l.angle);
      d[o + 12] = cosO; d[o + 13] = Math.cos(l.angle * (1 - l.penumbra)); d[o + 14] = 0; d[o + 15] = 0;
      // tight bounding sphere of the cone (Wronski)
      const a = Math.min(l.angle, Math.PI / 2 - 1e-3);
      if (a > Math.PI / 4) {
        bx += dir.x * range * cosO; by += dir.y * range * cosO; bz += dir.z * range * cosO;
        br = Math.sin(a) * range + l.radius;
      } else {
        const h = range / (2 * Math.cos(a));
        bx += dir.x * h; by += dir.y * h; bz += dir.z * h;
        br = h + l.radius;
      }
    } else if (l.type === 'tube') {
      d[o + 12] = 0.5 * l.length; d[o + 13] = 0; d[o + 14] = 0; d[o + 15] = 0;
      br = range + 0.5 * l.length + l.radius;
    } else if (l.type === 'rect') {
      // tangent = width axis: orthonormal to the normal and the height axis
      const up = _v.copy(l._wt).sub(_v2.copy(dir).multiplyScalar(l._wt.dot(dir)));
      if (up.lengthSq() < 1e-8) up.set(Math.abs(dir.y) < 0.9 ? 0 : 1, Math.abs(dir.y) < 0.9 ? 1 : 0, 0);
      up.normalize();
      // shader: bit = cross(normal, tangent) is the height axis -> tangent = cross(up, normal)
      const tx = up.y * dir.z - up.z * dir.y, ty = up.z * dir.x - up.x * dir.z, tz = up.x * dir.y - up.y * dir.x;
      d[o + 12] = tx; d[o + 13] = ty; d[o + 14] = tz; d[o + 15] = 0.5 * l.width;
      br = range + 0.5 * Math.hypot(l.width, l.height);
    } else {
      d[o + 12] = 0; d[o + 13] = 0; d[o + 14] = 0; d[o + 15] = 0;
    }
    // T4
    d[o + 16] = type; d[o + 17] = flags; d[o + 18] = l.diffuse; d[o + 19] = l.specular;
    // T5: bounding sphere
    d[o + 20] = bx; d[o + 21] = by; d[o + 22] = bz; d[o + 23] = br;
  }

  dispose(): void {
    this.restoreAll();
    this.texture.dispose();
  }
}

const _col = new Color();

/** World-space length of a local vector under the mesh's world matrix (scale-aware). */
function worldLen(v: Vector3, mesh: Object3D): number {
  const e = mesh.matrixWorld.elements;
  const x = e[0] * v.x + e[4] * v.y + e[8] * v.z;
  const y = e[1] * v.x + e[5] * v.y + e[9] * v.z;
  const z = e[2] * v.x + e[6] * v.y + e[10] * v.z;
  return Math.sqrt(x * x + y * y + z * z);
}
