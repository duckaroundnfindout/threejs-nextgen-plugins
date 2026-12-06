/**
 * Scattered vegetation and rocks: per-species instance data (placed in WASM, sorted by 64 m
 * cells), per-frame cell culling + distance LOD into InstancedMeshes (LOD0, LOD1) and a single
 * impostor draw, plus a separate caster set for the vegetation shadow map.
 */
import {
  Color,
  DoubleSide,
  DynamicDrawUsage,
  Frustum,
  Group,
  InstancedBufferGeometry,
  InstancedInterleavedBuffer,
  InstancedMesh,
  InterleavedBufferAttribute,
  BufferAttribute,
  Matrix4,
  Mesh,
  MeshDepthMaterial,
  MeshStandardMaterial,
  Scene,
  Sphere,
  Vector3,
  Vector4,
  type BufferGeometry,
  type Camera,
  type IUniform,
  type Texture,
  type WebGLRenderer,
} from 'three';
import { patchMaterial, type QualitySettings, type SharedUniforms } from './shared';
import { branchTexture, buildConifer, buildRock, buildShrub, finish, type BuiltSpecies, type ConiferShape } from './species';
import { ImpostorAtlas } from './impostor';
import type { TerrainMesh } from './terrain';

export interface SpeciesOptions {
  name: string;
  kind: 'conifer' | 'shrub' | 'rock';
  /** conifer shape overrides */
  shape?: Partial<ConiferShape>;
  /** foliage colours (linear) */
  needles?: Color | string;
  tips?: Color | string;
  /** instances per hectare where all rules pass */
  density: number;
  /** [min, max] altitude in metres, faded over `altitudeFade` */
  altitude?: [number, number];
  altitudeFade?: number;
  /** max slope as 1 - normal.y (0.3 ≈ 45°) */
  maxSlope?: number;
  /** minimum grass+dirt weight of the ground (0..1) */
  ground?: number;
  /** 0: grows on soil, 1: prefers rock and scree */
  rockAffinity?: number;
  /** patchiness: noise feature size (m), fraction covered, edge sharpness */
  cluster?: { scale: number; coverage: number; sharpness?: number };
  scale?: [number, number];
  /** exclusion radius in metres (also blocks later species) */
  spacing?: number;
  /** metres above the water level */
  waterMargin?: number;
  /** max snow weight */
  snowMax?: number;
  /** max erosion flow (avoid channels) */
  flowMax?: number;
  /** min slope as 1 - normal.y (keeps forests off flat valley floors) */
  minSlope?: number;
  /** max sediment (0..1): flat alluvial ground stays open meadow */
  sedimentMax?: number;
  /** tilt towards the terrain normal (0..1); rocks default 1 */
  align?: number;
  seed?: number;
  /** draw impostors beyond the mesh range (default true for trees) */
  impostor?: boolean;
  /** hide beyond this distance in metres */
  cullDistance?: number;
}

const DEFAULT_SHAPE: ConiferShape = {
  height: 18, crownBase: 0.12, crownRatio: 0.24, tier: 0.55, branches: 7, droop: 0.35, profile: 0.95,
  trunk: new Color(0.11, 0.075, 0.05), needles: new Color(0.035, 0.075, 0.035), tips: new Color(0.11, 0.19, 0.06), fullness: 0.75, seed: 1,
};

const TREE_VERT_PARS = /* glsl */ `
uniform vec4 vdTree;   // height, sway, flutter, 0
varying vec3 vdWp;
varying float vdAbove;
`;
const TREE_VERT = /* glsl */ `
vec3 transformed = vec3(position);
{
  vec3 ip = instanceMatrix[3].xyz;
  float hk = clamp(position.y / vdTree.x, 0.0, 1.5);
  vec2 w = vdWindAt(ip.xz, fract(ip.x * 0.137 + ip.z * 0.071));
  vec2 sway = w * hk * hk * vdTree.x * 0.035 * vdTree.y;
#ifdef VD_FLUTTER
  float fl = sin(vdTime * 5.5 + dot(position, vec3(3.1, 2.3, 1.7)) + ip.x * 0.7) * uv.x * 0.07 * vdTree.z * (0.2 + vdWind.z);
#else
  float fl = 0.0;
#endif
  vec3 wd = vec3(sway.x + fl * 0.3, -0.2 * length(sway) * hk + fl, sway.y + fl * 0.3);
  float s2 = dot(instanceMatrix[0].xyz, instanceMatrix[0].xyz);
  transformed += transpose(mat3(instanceMatrix)) * wd / s2;
}
`;
const TREE_WP = /* glsl */ `
vdWp = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;
vdAbove = vdWp.y - instanceMatrix[3].y;
`;
const TREE_FRAG_PARS = /* glsl */ `
varying vec3 vdWp;
varying float vdAbove;
uniform vec4 vdTree;
`;

const ROCK_FRAG_PARS = /* glsl */ `
uniform highp sampler2DArray vdAlbedoArr;
uniform highp sampler2DArray vdLayerNrmArr;
uniform vec4 vdLook;
varying vec3 vdWp;
varying float vdAbove;
varying vec3 vdWn;
vec3 vdRockN;
vec4 vdTri(int layer, vec3 p, vec3 tw, out vec4 nrm) {
  vec4 a = texture(vdAlbedoArr, vec3(p.zy, float(layer))) * tw.x + texture(vdAlbedoArr, vec3(p.xz, float(layer))) * tw.y + texture(vdAlbedoArr, vec3(p.xy, float(layer))) * tw.z;
  nrm = texture(vdLayerNrmArr, vec3(p.zy, float(layer))) * tw.x + texture(vdLayerNrmArr, vec3(p.xz, float(layer))) * tw.y + texture(vdLayerNrmArr, vec3(p.xy, float(layer))) * tw.z;
  return a;
}
`;
const ROCK_FRAG = /* glsl */ `
{
  vec3 wn = normalize(vdWn);
  vec3 tw = pow(abs(wn), vec3(4.0)); tw /= tw.x + tw.y + tw.z;
  vec4 rn, mn;
  vec4 ra = vdTri(2, vdWp / 2.2, tw, rn);
  vec4 nzv = vdNoise(vdWp.xz);
  float moss = smoothstep(0.55, 0.85, wn.y + (nzv.a - 0.5) * 0.6 + (ra.a - 0.5) * 0.4) * (1.0 - smoothstep(vdRulesB.x, vdRulesB.x + vdRulesB.y * 1.5, vdWp.y));
  vec4 ma = vdTri(0, vdWp / 1.3, tw, mn);
  float sl = vdRulesA.y + (nzv.x - 0.5) * 140.0;
  float snow = smoothstep(sl - vdRulesA.z, sl + vdRulesA.z, vdWp.y) * smoothstep(0.35, 0.7, wn.y + (ra.a - 0.5) * 0.3);
  vec3 alb = mix(ra.rgb * 1.1, ma.rgb * vec3(0.9, 1.05, 0.7), moss * 0.85);
  vec4 sn; vec4 sa = vdTri(4, vdWp / 3.0, tw, sn);
  alb = mix(alb, sa.rgb, snow);
  if (vdLook.w < 0.5) alb = mix(vec3(0.2), vec3(0.85), snow);
  diffuseColor.rgb *= alb * mix(1.0, rn.w, 0.7);
  vec2 t = (rn.xy * 2.0 - 1.0) * (1.0 - snow * 0.7);
  vdRockN = normalize(wn + vec3(t.x, 0.0, t.y) * tw.y + vec3(0.0, t.y, t.x) * tw.x + vec3(t.x, t.y, 0.0) * tw.z);
}
`;

interface SpeciesRuntime {
  opts: SpeciesOptions;
  built: BuiltSpecies;
  material: MeshStandardMaterial;
  depth: MeshDepthMaterial;
  lod0: InstancedMesh;
  lod1: InstancedMesh;
  shadow: InstancedMesh;
  data: Float32Array;     // 8 floats: x, y, z, rotY, scale, nx, nz, rand
  imp: Float32Array;      // 8 floats: x, y, z, scale, rotY, layer, tint, 0
  starts: Uint32Array;
  cells: number;
  count: number;
  layer: number;
  maxScale: number;
  uniforms: Record<string, IUniform>;
  tints: Color[];
}

const _m = new Matrix4();
const _c = new Color();

export class Forest {
  readonly group = new Group();
  readonly shadowScene = new Scene();
  readonly species: SpeciesRuntime[] = [];
  atlas: ImpostorAtlas | null = null;
  impostorMesh: Mesh | null = null;
  impostorShadow: Mesh | null = null;
  private impBuf: Float32Array;
  private impShadowBuf: Float32Array;
  private impAttr: InstancedInterleavedBuffer | null = null;
  private impShadowAttr: InstancedInterleavedBuffer | null = null;
  private readonly frustum = new Frustum();
  private readonly pm = new Matrix4();
  private readonly cam = new Vector3();
  private readonly lastCam = new Vector3(1e9, 0, 0);
  private readonly lastDir = new Vector3();
  private readonly dir = new Vector3();
  private cellMin: Float32Array;
  private cellMax: Float32Array;
  readonly cellSize = 64;
  private cellsN: number;
  readonly uniforms: Record<string, IUniform>;
  enabled = true;
  impostors = true;
  /** distance multiplier driven by the budget controller */
  distanceScale = 1;
  stats = { lod0: 0, lod1: 0, impostors: 0, triangles: 0, shadowCasters: 0, instances: 0, updateMs: 0 };

  constructor(private shared: SharedUniforms, private q: QualitySettings, private terrain: TerrainMesh) {
    this.impBuf = new Float32Array(q.maxInstances * 8);
    this.impShadowBuf = new Float32Array(Math.min(q.maxInstances, 40000) * 8);
    this.cellsN = Math.ceil(terrain.size / this.cellSize);
    this.cellMin = new Float32Array(this.cellsN * this.cellsN);
    this.cellMax = new Float32Array(this.cellsN * this.cellsN);
    for (let j = 0; j < this.cellsN; j++) for (let i = 0; i < this.cellsN; i++) {
      let mn = Infinity, mx = -Infinity;
      const x0 = -terrain.size / 2 + i * this.cellSize, z0 = -terrain.size / 2 + j * this.cellSize;
      for (let b = 0; b <= 4; b++) for (let a = 0; a <= 4; a++) {
        const [l, h] = terrain.leafRange(Math.min(x0 + a * 16, terrain.size / 2 - 1), Math.min(z0 + b * 16, terrain.size / 2 - 1));
        mn = Math.min(mn, l); mx = Math.max(mx, h);
      }
      this.cellMin[j * this.cellsN + i] = mn;
      this.cellMax[j * this.cellsN + i] = mx;
    }
    this.uniforms = terrain.uniforms;
    this.group.name = 'verdant:forest';
  }

  /** Build meshes for a species from scatter output (see crate scatter layout). */
  addSpecies(opts: SpeciesOptions, buf: ArrayBuffer, index: number): void {
    const head = new Uint32Array(buf, 0, 2);
    const count = head[0], cells = head[1];
    const starts = new Uint32Array(buf, 8, cells * cells + 1);
    const data = new Float32Array(buf, 8 + (cells * cells + 1) * 4, count * 8);
    const built = this.build(opts, index);
    const isRock = opts.kind === 'rock';
    const tex = built.texture;
    const uniforms: Record<string, IUniform> = { vdTree: { value: new Vector4(built.height, isRock ? 0 : opts.kind === 'shrub' ? 0.3 : 1, isRock ? 0 : 1, 0) } };
    const material = new MeshStandardMaterial({
      color: 0xffffff, roughness: isRock ? 0.85 : 0.8, metalness: 0, map: tex, alphaTest: tex ? 0.5 : 0,
      side: tex ? DoubleSide : undefined, vertexColors: true,
    });
    material.name = `verdant:${opts.name}`;
    const defines: Record<string, string | number> = {};
    if (tex) defines.VD_FLUTTER = 1;
    const vertex: Array<[string, string]> = [['#include <begin_vertex>', TREE_VERT], ['#include <project_vertex>', '#include <project_vertex>\n' + TREE_WP]];
    const fragment: Array<[string, string]> = [];
    let shadow = { pos: 'vdWp', normal: 'normalize((vec4(normal, 0.0) * viewMatrix).xyz)', above: 'vdAbove' };
    if (tex) {
      // foliage: keep the outward-bent normals on both faces; back-lit translucency
      fragment.push(['#include <normal_fragment_maps>', 'normal = normalize(vNormal);\n#include <normal_fragment_maps>']);
      fragment.push(['#include <lights_fragment_end>', `
  {
    vec3 Vw = normalize(vdWp - cameraPosition);
    float back = pow(clamp(dot(Vw, vdSunDir), 0.0, 1.0), 6.0) * 1.3 + 0.05;
    totalEmissiveRadiance += vdSunColor * vdSunVis * diffuseColor.rgb * back * 0.25 * step(0.0, vdSunDir.y);
  }
#include <lights_fragment_end>`]);
    }
    if (isRock) {
      Object.assign(uniforms, this.terrain.uniforms);
      vertex.push(['#include <worldpos_vertex>', '#include <worldpos_vertex>\nvdWn = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * objectNormal);']);
      fragment.push(['#include <map_fragment>', '#include <map_fragment>\n' + ROCK_FRAG]);
      fragment.push(['#include <normal_fragment_maps>', 'normal = normalize((viewMatrix * vec4(vdRockN, 0.0)).xyz);\n#include <normal_fragment_maps>']);
      shadow = { pos: 'vdWp', normal: 'vdRockN', above: 'vdAbove' };
    }
    patchMaterial(material, this.shared, {
      key: 'tree' + (tex ? 'f' : '') + (isRock ? 'r' : ''),
      uniforms,
      defines,
      vertexPars: TREE_VERT_PARS + (isRock ? 'varying vec3 vdWn;' : ''),
      fragmentPars: isRock ? ROCK_FRAG_PARS : TREE_FRAG_PARS,
      vertex,
      fragment,
      shadow,
    });
    const depth = new MeshDepthMaterial({ map: tex, alphaTest: tex ? 0.5 : 0, side: tex ? DoubleSide : undefined });
    patchMaterial(depth, this.shared, {
      key: 'treeDepth' + (tex ? 'f' : ''),
      uniforms,
      defines,
      vertexPars: TREE_VERT_PARS,
      vertex: [['#include <begin_vertex>', TREE_VERT], ['#include <project_vertex>', '#include <project_vertex>\n' + TREE_WP]],
      fragmentPars: TREE_FRAG_PARS,
    });
    const mk = (g: BufferGeometry, cap: number, mat: MeshStandardMaterial | MeshDepthMaterial, name: string) => {
      const m = new InstancedMesh(g, mat, cap);
      m.name = name;
      m.count = 0;
      m.frustumCulled = false;
      m.instanceMatrix.setUsage(DynamicDrawUsage);
      m.castShadow = false;
      m.receiveShadow = true;
      m.userData.luminaIgnore = true;
      m.customDepthMaterial = depth;
      m.userData.nextgenDepthMaterial = depth;
      m.matrixAutoUpdate = false;
      return m;
    };
    const lod0 = mk(built.lod0, 6000, material, `verdant:${opts.name}:lod0`);
    const lod1 = mk(built.lod1, 24000, material, `verdant:${opts.name}:lod1`);
    const sh = mk(built.lod1, 20000, depth, `verdant:${opts.name}:shadow`);
    lod0.setColorAt(0, _c.setRGB(1, 1, 1));
    lod1.setColorAt(0, _c.setRGB(1, 1, 1));
    lod0.instanceColor!.setUsage(DynamicDrawUsage);
    lod1.instanceColor!.setUsage(DynamicDrawUsage);
    this.group.add(lod0, lod1);
    this.shadowScene.add(sh);
    let maxScale = 0;
    const layer = opts.impostor ?? opts.kind !== 'rock' ? this.species.filter((s) => s.layer >= 0).length : -1;
    const imp = new Float32Array(count * 8);
    for (let i = 0; i < count; i++) {
      const o = i * 8;
      maxScale = Math.max(maxScale, data[o + 4]);
      imp[o] = data[o]; imp[o + 1] = data[o + 1]; imp[o + 2] = data[o + 2]; imp[o + 3] = data[o + 4];
      imp[o + 4] = data[o + 3]; imp[o + 5] = layer; imp[o + 6] = data[o + 7]; imp[o + 7] = 0;
    }
    const tints = [new Color(0.82, 0.95, 0.8), new Color(1.12, 1.04, 0.88)];
    this.species.push({ opts, built, material, depth, lod0, lod1, shadow: sh, data, imp, starts, cells, count, layer, maxScale, uniforms, tints });
  }

  private build(o: SpeciesOptions, index: number): BuiltSpecies {
    const seed = (o.seed ?? index * 7 + 3) | 0;
    if (o.kind === 'rock') return finish('rock', buildRock(seed, 0), buildRock(seed, 1), null);
    const col = (c: Color | string | undefined, d: Color) => (c instanceof Color ? c : c ? new Color(c) : d);
    const shape: ConiferShape = { ...DEFAULT_SHAPE, ...o.shape, seed };
    shape.needles = col(o.needles, shape.needles);
    shape.tips = col(o.tips, shape.tips);
    const tex = branchTexture(shape.needles, shape.tips, shape.fullness, seed);
    if (o.kind === 'shrub') return finish('shrub', buildShrub(seed, 0), buildShrub(seed, 1), tex);
    return finish('conifer', buildConifer(shape, 0), buildConifer(shape, 1), tex);
  }

  /** Bake impostors for every species that wants them (call once after all species are added). */
  bakeImpostors(renderer: WebGLRenderer): void {
    const withImp = this.species.filter((s) => s.layer >= 0);
    if (withImp.length === 0) return;
    const atlas = new ImpostorAtlas(this.q.impostorRes, this.q.impostorFrames, withImp.length, this.q.impostorBlend);
    for (const s of withImp) {
      const map = s.material.map as Texture | null;
      if (map) renderer.initTexture(map);
      const avg = s.opts.needles instanceof Color ? s.opts.needles : new Color(s.opts.needles ?? DEFAULT_SHAPE.needles);
      atlas.bake(renderer, s.layer, s.built, map, new Color(1, 1, 1), avg.clone().multiplyScalar(0.8));
    }
    this.atlas = atlas;
    const quad = new InstancedBufferGeometry();
    quad.setAttribute('position', new BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
    quad.setIndex([0, 1, 2, 0, 2, 3]);
    quad.boundingSphere = new Sphere(new Vector3(), 1e5);
    const mkImp = (buf: Float32Array, mat: MeshStandardMaterial | MeshDepthMaterial) => {
      const g = quad.clone();
      const ib = new InstancedInterleavedBuffer(buf, 8);
      ib.setUsage(DynamicDrawUsage);
      g.setAttribute('vdI0', new InterleavedBufferAttribute(ib, 4, 0));
      g.setAttribute('vdI1', new InterleavedBufferAttribute(ib, 4, 4));
      g.instanceCount = 0;
      const m = new Mesh(g, mat);
      m.frustumCulled = false;
      m.matrixAutoUpdate = false;
      m.userData.luminaIgnore = true;
      return { m, ib };
    };
    const depth = atlas.depthMaterial(this.shared);
    const main = mkImp(this.impBuf, atlas.material(this.shared));
    main.m.name = 'verdant:impostors';
    main.m.customDepthMaterial = depth;
    main.m.userData.nextgenDepthMaterial = depth;
    main.m.receiveShadow = true;
    this.impostorMesh = main.m;
    this.impAttr = main.ib;
    this.group.add(main.m);
    const sh = mkImp(this.impShadowBuf, depth);
    sh.m.name = 'verdant:impostors:shadow';
    this.impostorShadow = sh.m;
    this.impShadowAttr = sh.ib;
    this.shadowScene.add(sh.m);
  }

  private writeInstance(s: SpeciesRuntime, mesh: InstancedMesh, slot: number, i: number, colors: boolean): void {
    const d = s.data, o = i * 8;
    const x = d[o], y = d[o + 1], z = d[o + 2], rot = d[o + 3], sc = d[o + 4];
    const e = mesh.instanceMatrix.array as Float32Array;
    const k = slot * 16;
    const align = s.opts.align ?? (s.opts.kind === 'rock' ? 1 : 0);
    const c = Math.cos(rot), sn = Math.sin(rot);
    if (align > 0) {
      let ux = d[o + 5] * align, uz = d[o + 6] * align;
      let uy = Math.sqrt(Math.max(0, 1 - ux * ux - uz * uz));
      const ul = Math.hypot(ux, uy, uz); ux /= ul; uy /= ul; uz /= ul;
      // forward = rotation direction projected onto the plane orthogonal to up
      let fx = c, fy = 0, fz = -sn;
      const dp = fx * ux + fy * uy + fz * uz;
      fx -= ux * dp; fy -= uy * dp; fz -= uz * dp;
      const fl = Math.hypot(fx, fy, fz) || 1; fx /= fl; fy /= fl; fz /= fl;
      const zx = fy * uz - fz * uy, zy = fz * ux - fx * uz, zz = fx * uy - fy * ux;
      e[k] = fx * sc; e[k + 1] = fy * sc; e[k + 2] = fz * sc; e[k + 3] = 0;
      e[k + 4] = ux * sc; e[k + 5] = uy * sc; e[k + 6] = uz * sc; e[k + 7] = 0;
      e[k + 8] = zx * sc; e[k + 9] = zy * sc; e[k + 10] = zz * sc; e[k + 11] = 0;
      e[k + 12] = x; e[k + 13] = y - 0.18 * sc; e[k + 14] = z; e[k + 15] = 1;
    } else {
      e[k] = c * sc; e[k + 1] = 0; e[k + 2] = -sn * sc; e[k + 3] = 0;
      e[k + 4] = 0; e[k + 5] = sc; e[k + 6] = 0; e[k + 7] = 0;
      e[k + 8] = sn * sc; e[k + 9] = 0; e[k + 10] = c * sc; e[k + 11] = 0;
      e[k + 12] = x; e[k + 13] = y - 0.05 * sc; e[k + 14] = z; e[k + 15] = 1;
    }
    if (colors && mesh.instanceColor) {
      const t = d[o + 7];
      const a = s.tints[0], b = s.tints[1];
      const ca = mesh.instanceColor.array as Float32Array;
      ca[slot * 3] = a.r + (b.r - a.r) * t; ca[slot * 3 + 1] = a.g + (b.g - a.g) * t; ca[slot * 3 + 2] = a.b + (b.b - a.b) * t;
    }
  }

  private inFrustum(x: number, y: number, z: number, r: number): boolean {
    const p = this.frustum.planes;
    for (let i = 0; i < 6; i++) if (p[i].normal.x * x + p[i].normal.y * y + p[i].normal.z * z + p[i].constant < -r) return false;
    return true;
  }

  private boxVisible(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): boolean {
    const p = this.frustum.planes;
    for (let i = 0; i < 6; i++) {
      const n = p[i].normal;
      const x = n.x > 0 ? x1 : x0, y = n.y > 0 ? y1 : y0, z = n.z > 0 ? z1 : z0;
      if (n.x * x + n.y * y + n.z * z + p[i].constant < 0) return false;
    }
    return true;
  }

  update(camera: Camera, force = false): void {
    for (const s of this.species) { s.lod0.visible = s.lod1.visible = this.enabled; }
    if (this.impostorMesh) this.impostorMesh.visible = this.enabled && this.impostors;
    if (!this.enabled) { this.stats.instances = this.stats.triangles = 0; return; }
    camera.updateMatrixWorld();
    this.cam.setFromMatrixPosition(camera.matrixWorld);
    camera.getWorldDirection(this.dir);
    if (!force && this.cam.distanceToSquared(this.lastCam) < 0.04 && this.dir.dot(this.lastDir) > 0.99995) return;
    const t0 = performance.now();
    this.lastCam.copy(this.cam);
    this.lastDir.copy(this.dir);
    this.pm.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.pm);
    const q = this.q, ds = this.distanceScale;
    const meshD = q.meshDistance * ds, lod1D = q.lod1Distance * ds, impD = q.impostorDistance * ds;
    let impCount = 0;
    const impCap = this.impBuf.length / 8;
    const half = this.terrain.size / 2, C = this.cellSize, N = this.cellsN;
    const cx = this.cam.x, cy = this.cam.y, cz = this.cam.z;
    let tris = 0, n0 = 0, n1 = 0;
    for (const s of this.species) {
      const cull = Math.min((s.opts.cullDistance ?? 1e9) * ds, s.layer >= 0 && this.impostors ? impD : meshD);
      const h = s.built.height * s.maxScale + 2;
      const r = s.built.radius;
      let c0 = 0, c1 = 0;
      const cap0 = s.lod0.instanceMatrix.count, cap1 = s.lod1.instanceMatrix.count;
      for (let j = 0; j < s.cells; j++) {
        for (let i = 0; i < s.cells; i++) {
          const ci = j * s.cells + i;
          const a = s.starts[ci], b = s.starts[ci + 1];
          if (a === b) continue;
          const x0 = -half + i * C - 8, z0 = -half + j * C - 8, x1 = x0 + C + 16, z1 = z0 + C + 16;
          const tc = Math.min(j, N - 1) * N + Math.min(i, N - 1);
          const y0 = this.cellMin[tc] - 2, y1 = this.cellMax[tc] + h;
          const dx = Math.max(x0 - cx, 0, cx - x1), dy = Math.max(y0 - cy, 0, cy - y1), dz = Math.max(z0 - cz, 0, cz - z1);
          const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > cull) continue;
          if (!this.boxVisible(x0, y0, z0, x1, y1, z1)) continue;
          if (dist > meshD + 1) {
            // whole cell as impostors: one contiguous copy
            const n = Math.min(b - a, impCap - impCount);
            if (n > 0 && s.layer >= 0) { this.impBuf.set(s.imp.subarray(a * 8, (a + n) * 8), impCount * 8); impCount += n; }
            continue;
          }
          const d = s.data;
          for (let k = a; k < b; k++) {
            const o = k * 8;
            const px = d[o], py = d[o + 1], pz = d[o + 2], sc = d[o + 4];
            const ex = px - cx, ey = py + s.built.centerY * sc - cy, ez = pz - cz;
            const dd = Math.sqrt(ex * ex + ey * ey + ez * ez);
            if (dd > cull) continue;
            if (!this.inFrustum(px, py + s.built.centerY * sc, pz, r * sc)) continue;
            if (dd < lod1D && c0 < cap0) this.writeInstance(s, s.lod0, c0++, k, true);
            else if (dd < meshD && c1 < cap1) this.writeInstance(s, s.lod1, c1++, k, true);
            else if (s.layer >= 0 && impCount < impCap) { this.impBuf.set(s.imp.subarray(o, o + 8), impCount * 8); impCount++; }
          }
        }
      }
      for (const [m, c] of [[s.lod0, c0], [s.lod1, c1]] as const) {
        m.count = c;
        m.instanceMatrix.clearUpdateRanges();
        m.instanceMatrix.addUpdateRange(0, c * 16);
        m.instanceMatrix.needsUpdate = true;
        if (m.instanceColor) { m.instanceColor.clearUpdateRanges(); m.instanceColor.addUpdateRange(0, c * 3); m.instanceColor.needsUpdate = true; }
        m.visible = c > 0;
      }
      tris += c0 * triCount(s.built.lod0) + c1 * triCount(s.built.lod1);
      n0 += c0; n1 += c1;
    }
    if (this.impostorMesh && this.impAttr) {
      (this.impostorMesh.geometry as InstancedBufferGeometry).instanceCount = this.impostors ? impCount : 0;
      this.impAttr.clearUpdateRanges();
      this.impAttr.addUpdateRange(0, impCount * 8);
      this.impAttr.needsUpdate = true;
    }
    this.stats.lod0 = n0; this.stats.lod1 = n1; this.stats.impostors = this.impostors ? impCount : 0;
    this.stats.triangles = tris + this.stats.impostors * 2;
    this.stats.instances = n0 + n1 + this.stats.impostors;
    this.stats.updateMs = performance.now() - t0;
  }

  /**
   * Shadow casters: every instance whose light-space position falls inside the shadow box.
   * `toLight` maps world -> light view; box half extent `half` (m); near trees use LOD1 meshes.
   */
  updateShadowCasters(toLight: Matrix4, half: number, center: Vector3, meshRadius: number): void {
    const e = toLight.elements;
    let impCount = 0;
    const impCap = this.impShadowBuf.length / 8;
    const C = this.cellSize, th = this.terrain.size / 2;
    let total = 0;
    for (const s of this.species) {
      let c = 0;
      const cap = s.shadow.instanceMatrix.count;
      const hgt = s.built.height * s.maxScale;
      if (!this.enabled) { s.shadow.count = 0; continue; }
      for (let j = 0; j < s.cells; j++) {
        for (let i = 0; i < s.cells; i++) {
          const ci = j * s.cells + i;
          const a = s.starts[ci], b = s.starts[ci + 1];
          if (a === b) continue;
          const x = -th + (i + 0.5) * C, z = -th + (j + 0.5) * C;
          const tc = Math.min(j, this.cellsN - 1) * this.cellsN + Math.min(i, this.cellsN - 1);
          const y = (this.cellMin[tc] + this.cellMax[tc]) / 2;
          const lx = e[0] * x + e[4] * y + e[8] * z + e[12];
          const ly = e[1] * x + e[5] * y + e[9] * z + e[13];
          const rr = C * 0.75 + (this.cellMax[tc] - this.cellMin[tc]) * 0.5 + hgt;
          if (Math.abs(lx) > half + rr || Math.abs(ly) > half + rr) continue;
          const d = s.data;
          for (let k = a; k < b; k++) {
            const o = k * 8;
            const px = d[o], py = d[o + 1] + hgt * 0.5, pz = d[o + 2];
            const qx = e[0] * px + e[4] * py + e[8] * pz + e[12];
            const qy = e[1] * px + e[5] * py + e[9] * pz + e[13];
            const r = s.built.radius * d[o + 4];
            if (Math.abs(qx) > half + r || Math.abs(qy) > half + r) continue;
            const dx = px - center.x, dz = pz - center.z;
            if ((dx * dx + dz * dz < meshRadius * meshRadius || s.layer < 0) && c < cap) this.writeInstance(s, s.shadow, c++, k, false);
            else if (s.layer >= 0 && impCount < impCap) { this.impShadowBuf.set(s.imp.subarray(o, o + 8), impCount * 8); impCount++; }
          }
        }
      }
      s.shadow.count = c;
      s.shadow.instanceMatrix.clearUpdateRanges();
      s.shadow.instanceMatrix.addUpdateRange(0, c * 16);
      s.shadow.instanceMatrix.needsUpdate = true;
      total += c;
    }
    if (this.impostorShadow && this.impShadowAttr) {
      (this.impostorShadow.geometry as InstancedBufferGeometry).instanceCount = impCount;
      this.impShadowAttr.clearUpdateRanges();
      this.impShadowAttr.addUpdateRange(0, impCount * 8);
      this.impShadowAttr.needsUpdate = true;
    }
    this.stats.shadowCasters = total + impCount;
  }

  dispose(): void {
    for (const s of this.species) {
      s.built.lod0.dispose(); s.built.lod1.dispose(); s.built.texture?.dispose();
      s.material.dispose(); s.depth.dispose();
      s.lod0.dispose(); s.lod1.dispose(); s.shadow.dispose();
    }
    this.atlas?.dispose();
  }
}

function triCount(g: BufferGeometry): number {
  return (g.index ? g.index.count : g.attributes.position.count) / 3;
}
