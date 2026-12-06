/**
 * Scattered vegetation and rocks: per-species instance data (placed in WASM, sorted by 64 m
 * cells), per-frame cell culling + distance LOD into instanced draws (LOD0, LOD1) and a single
 * impostor draw, plus a separate caster set for the vegetation shadow map.
 *
 * Instances are 8 floats (x, y, z, scale, rotY, normal x, normal z, layer + rand) in an
 * InstancedInterleavedBuffer; the vertex shader builds the transform, applies the wind and the
 * per-instance tint. LOD changes crossfade with a screen-space dither over a distance band (the
 * instance is drawn by both LODs in the band; TAA resolves the dither). Swaying tree meshes supply
 * their own motion vectors to the core velocity buffer (`userData.nextgenVelocity`).
 */
import {
  BufferAttribute,
  Color,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  MirroredRepeatWrapping,
  RGBAFormat,
  UnsignedByteType,
  DoubleSide,
  DynamicDrawUsage,
  FrontSide,
  Frustum,
  Group,
  InstancedBufferGeometry,
  InstancedInterleavedBuffer,
  InterleavedBufferAttribute,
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
  type Material,
  type WebGLRenderer,
} from 'three';
import type { VelocityProvider } from '@threejs-nextgen/core';
import { patchMaterial, type QualitySettings, type SharedUniforms } from './shared';
import { VD_COMMON } from './glsl';
import {
  BARK_V, broadleafTexture, buildBroadleaf, buildConifer, buildRock, buildShrub, coniferTexture, finish,
  type BroadleafShape, type BuiltSpecies, type ConiferShape,
} from './species';
import { ImpostorAtlas } from './impostor';
import type { TerrainMesh } from './terrain';

export interface SpeciesOptions {
  name: string;
  kind: 'conifer' | 'broadleaf' | 'shrub' | 'rock';
  /** conifer shape overrides */
  shape?: Partial<ConiferShape>;
  /** broadleaf shape overrides */
  broadleaf?: Partial<BroadleafShape>;
  /** foliage colours (linear): conifer needles and new-growth tips */
  needles?: Color | string;
  tips?: Color | string;
  /** broadleaf leaf colours (linear) */
  leaves?: Color | string;
  leavesAlt?: Color | string;
  /** bark colour (linear) */
  bark?: Color | string;
  /** back-lit foliage transmission (default 1 broadleaf, 0.35 needles) */
  translucency?: number;
  /** per-instance foliage tint range (multipliers, linear) */
  tints?: [Color | string, Color | string];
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
  height: 18, crownBase: 0.1, crownRatio: 0.22, tier: 0.5, branches: 8, droop: 0.45, profile: 0.95,
  trunk: new Color(0.13, 0.08, 0.055), needles: new Color(0.035, 0.075, 0.035), tips: new Color(0.11, 0.19, 0.065), fullness: 0.8,
  hang: 0.9, roll: 0.55, lift: 0.12, bark: 'scaly', seed: 1,
};
const DEFAULT_BROADLEAF: BroadleafShape = {
  height: 14, bole: 0.3, crownRatio: 0.3, limbs: 6, spread: 0.65, twigs: 4, leafSize: 1.5, weep: 0.1, shell: 110,
  trunk: new Color(0.2, 0.18, 0.16), leaves: new Color(0.07, 0.15, 0.03), leavesAlt: new Color(0.2, 0.22, 0.05), bark: 'smooth', seed: 1,
};

const TREE_VERT_PARS = /* glsl */ `
attribute vec4 vdT0;   // x, y, z, scale
attribute vec4 vdT1;   // rotY, normal x, normal z, layer + rand
uniform vec4 vdTree;   // height, sway, flutter, align
uniform vec4 vdTree2;  // sink (m per unit scale), translucency, 0, 0
uniform vec3 vdTintA;
uniform vec3 vdTintB;
uniform vec4 vdFade;   // in start, in end, out start, out end (camera distance to the base)
varying vec3 vdWp;
varying float vdAbove;
varying vec3 vdTintV;
varying float vdFadeIn;
varying float vdFadeOut;
vec3 vdTP; vec3 vdTN;
mat3 vdTreeBasis() {
  float c = cos(vdT1.x), s = sin(vdT1.x);
  vec3 f = vec3(c, 0.0, -s);
  vec3 u = vec3(0.0, 1.0, 0.0);
  if (vdTree.w > 0.0) {
    vec2 n = vdT1.yz * vdTree.w;
    u = normalize(vec3(n.x, sqrt(max(0.0, 1.0 - dot(n, n))), n.y));
    f = normalize(f - u * dot(f, u));
  }
  return mat3(f, u, cross(f, u));
}
vec3 vdTreeWorld(vec3 p, mat3 B) {
  vec3 ip = vdT0.xyz;
  float sc = vdT0.w;
  vec3 w = ip + B * (p * sc);
  w.y -= vdTree2.x * sc;
  float hk = clamp(p.y / vdTree.x, 0.0, 1.5);
  vec2 wnd = vdWindAt(ip.xz, fract(ip.x * 0.137 + ip.z * 0.071));
  vec2 sway = wnd * hk * hk * vdTree.x * sc * 0.035 * vdTree.y;
#ifdef VD_FLUTTER
  float fl = sin((vdTime + vdTimeShift) * 5.5 + dot(p, vec3(3.1, 2.3, 1.7)) + ip.x * 0.7) * min(uv.x, 1.0) * 0.07 * vdTree.z * (0.2 + vdWind.z) * step(uv.y, 1.0) * sc;
#else
  float fl = 0.0;
#endif
  return w + vec3(sway.x + fl * 0.3, -0.2 * length(sway) * hk + fl, sway.y + fl * 0.3);
}
void vdTreeCompute() {
  mat3 B = vdTreeBasis();
  vdTP = vdTreeWorld(position, B);
  vdTN = B * normal;
  float rnd = fract(vdT1.w) / 0.98;
  vdTintV = mix(vdTintA, vdTintB, rnd) * (0.9 + 0.2 * fract(rnd * 7.31));
  float d = distance(cameraPosition, vdT0.xyz);
  vdFadeIn = 1.0 - smoothstep(vdFade.x, vdFade.y, d);
  vdFadeOut = 1.0 - smoothstep(vdFade.z, vdFade.w, d);
}
`;
const TREE_WP = 'vdWp = vdTP;\nvdAbove = vdTP.y - vdT0.y;';
const TREE_FRAG_PARS = /* glsl */ `
varying vec3 vdWp;
varying float vdAbove;
varying vec3 vdTintV;
varying float vdFadeIn;
varying float vdFadeOut;
uniform vec4 vdTree;
uniform vec4 vdTree2;
float vdBarkF = 0.0;
void vdDither() {
  float xi = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + vdFrameJitter);
  if (xi < vdFadeIn || xi >= vdFadeOut) discard;
}
`;
const BV = BARK_V + 0.01, BS = 0.98 - BARK_V;
/** map_fragment for the species atlas: bark repeats along the trunk; coverage-preserving alpha. */
const TREE_MAP = /* glsl */ `
vdDither();
#ifdef USE_MAP
{
  vec2 muv = vMapUv;
  vec2 gx = dFdx(muv), gy = dFdy(muv);
  vdBarkF = step(1.0, muv.y);
  if (vdBarkF > 0.5) { muv.y = ${BV.toFixed(4)} + fract(muv.y) * ${BS.toFixed(4)}; gx.y *= ${BS.toFixed(4)}; gy.y *= ${BS.toFixed(4)}; }
  vec4 sampledDiffuseColor = textureGrad(map, muv, gx, gy);
  vec2 ts = vec2(textureSize(map, 0));
  float mip = max(0.0, 0.5 * log2(max(dot(gx * ts, gx * ts), dot(gy * ts, gy * ts))));
  sampledDiffuseColor.a *= 1.0 + mip * 0.3;
  diffuseColor *= sampledDiffuseColor;
  diffuseColor.rgb *= mix(vdTintV, vec3(1.0), vdBarkF);
}
#endif
`;

const ROCK_FRAG_PARS = /* glsl */ `
uniform highp sampler2DArray vdAlbedoArr;
uniform highp sampler2DArray vdLayerNrmArr;
uniform vec4 vdLook;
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

/** One instanced draw: geometry shares the species' attributes plus an 8-float instance stream. */
interface Draw {
  mesh: Mesh;
  buf: Float32Array;
  ib: InstancedInterleavedBuffer;
  cap: number;
}

interface SpeciesRuntime {
  opts: SpeciesOptions;
  built: BuiltSpecies;
  materials: Material[];
  /** instance stream source: x, y, z, scale, rotY, nx, nz, layer + rand */
  inst: Float32Array;
  starts: Uint32Array;
  cells: number;
  count: number;
  layer: number;
  maxScale: number;
  uniforms: Record<string, IUniform>;
  fade0: Vector4;
  fade1: Vector4;
  lod0: Draw;
  lod1: Draw;
  shadow: Draw;
  tints: [Color, Color];
  sway: number;
  translucency: number;
}

const NO_FADE = () => new Vector4(-2, -1, 1e8, 1e9);

function instancedDraw(src: BufferGeometry, cap: number, material: Material, name: string): Draw {
  const g = new InstancedBufferGeometry();
  g.index = src.index;
  for (const k of Object.keys(src.attributes)) g.setAttribute(k, src.attributes[k]);
  const buf = new Float32Array(cap * 8);
  const ib = new InstancedInterleavedBuffer(buf, 8);
  ib.setUsage(DynamicDrawUsage);
  g.setAttribute('vdT0', new InterleavedBufferAttribute(ib, 4, 0));
  g.setAttribute('vdT1', new InterleavedBufferAttribute(ib, 4, 4));
  g.instanceCount = 0;
  g.boundingSphere = new Sphere(new Vector3(), 1e5);
  const mesh = new Mesh(g, material);
  mesh.name = name;
  mesh.frustumCulled = false;
  mesh.matrixAutoUpdate = false;
  mesh.castShadow = false;
  mesh.receiveShadow = true;
  mesh.userData.luminaIgnore = true;
  return { mesh, buf, ib, cap };
}

function commit(d: Draw, n: number): void {
  (d.mesh.geometry as InstancedBufferGeometry).instanceCount = n;
  d.ib.clearUpdateRanges();
  d.ib.addUpdateRange(0, n * 8);
  d.ib.needsUpdate = true;
  d.mesh.visible = n > 0;
}

export class Forest {
  readonly group = new Group();
  readonly shadowScene = new Scene();
  readonly species: SpeciesRuntime[] = [];
  readonly atlas = new ImpostorAtlas();
  impostorMesh: Mesh | null = null;
  impostorShadow: Mesh | null = null;
  private impBuf: Float32Array;
  private impShadowBuf: Float32Array;
  private impAttr: InstancedInterleavedBuffer | null = null;
  private impShadowAttr: InstancedInterleavedBuffer | null = null;
  private readonly impFade = new Vector4(-2, -1, 1e8, 1e9);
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
  /** set by Verdant: wind is animating the meshes (motion vectors needed) */
  swaying = true;
  private velocityOn = false;
  stats = { lod0: 0, lod1: 0, impostors: 0, triangles: 0, shadowCasters: 0, instances: 0, updateMs: 0 };

  constructor(private shared: SharedUniforms, private q: QualitySettings, private terrain: TerrainMesh) {
    this.impBuf = new Float32Array(q.maxInstances * 8);
    this.impShadowBuf = new Float32Array(40000 * 8);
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
    const col = (c: Color | string | undefined, d: Color) => (c instanceof Color ? c : c ? new Color(c) : d);
    const tints: [Color, Color] = [col(opts.tints?.[0], new Color(0.82, 0.95, 0.8)), col(opts.tints?.[1], new Color(1.12, 1.04, 0.88))];
    if (isRock) { tints[0] = new Color(1, 1, 1); tints[1] = new Color(1, 1, 1); }
    const align = opts.align ?? (isRock ? 1 : 0);
    const sway = isRock ? 0 : opts.kind === 'shrub' ? 0.3 : opts.kind === 'broadleaf' ? 1.3 : 1;
    const translucency = opts.translucency ?? (opts.kind === 'broadleaf' ? 1 : 0.35);
    const uniforms: Record<string, IUniform> = {
      vdTree: { value: new Vector4(built.height, sway, isRock ? 0 : opts.kind === 'broadleaf' ? 1.6 : 1, align) },
      vdTree2: { value: new Vector4(align > 0 ? 0.18 : 0.05, translucency, 0, 0) },
      vdTintA: { value: tints[0] },
      vdTintB: { value: tints[1] },
    };
    if (isRock) Object.assign(uniforms, this.terrain.uniforms);
    const defines: Record<string, string | number> = {};
    if (tex) defines.VD_FLUTTER = 1;
    const key = 'tree' + (tex ? 'f' : '') + (isRock ? 'r' : '');
    const mkLit = (fade: Vector4) => {
      const m = new MeshStandardMaterial({
        color: 0xffffff, roughness: isRock ? 0.85 : 0.78, metalness: 0, map: tex, alphaTest: tex ? 0.5 : 0,
        side: tex ? DoubleSide : FrontSide, vertexColors: true,
      });
      m.name = `verdant:${opts.name}`;
      const vertex: Array<[string, string]> = [
        ['#include <beginnormal_vertex>', 'vdTreeCompute();\nvec3 objectNormal = vdTN;'],
        ['#include <begin_vertex>', 'vec3 transformed = vdTP;'],
        ['#include <project_vertex>', '#include <project_vertex>\n' + TREE_WP],
      ];
      const fragment: Array<[string, string]> = [['#include <map_fragment>', TREE_MAP]];
      let shadow = { pos: 'vdWp', normal: 'normalize((vec4(normal, 0.0) * viewMatrix).xyz)', above: 'vdAbove' };
      if (tex) {
        // foliage keeps its crown-envelope normal on both faces; thin-leaf transmission
        fragment.push(['#include <normal_fragment_maps>', 'normal = normalize(vNormal);\n#include <normal_fragment_maps>']);
        fragment.push(['#include <lights_fragment_end>', `
  if (vdBarkF < 0.5) totalEmissiveRadiance += vdFoliageTransmission(normalize(vdWp - cameraPosition), normalize((vec4(normal, 0.0) * viewMatrix).xyz), diffuseColor.rgb) * vdTree2.y;
#include <lights_fragment_end>`]);
      }
      if (isRock) {
        vertex.push(['#include <worldpos_vertex>', '#include <worldpos_vertex>\nvdWn = vdTN;']);
        fragment.push(['#include <color_fragment>', '#include <color_fragment>\n' + ROCK_FRAG]);
        fragment.push(['#include <normal_fragment_maps>', 'normal = normalize((viewMatrix * vec4(vdRockN, 0.0)).xyz);\n#include <normal_fragment_maps>']);
        shadow = { pos: 'vdWp', normal: 'vdRockN', above: 'vdAbove' };
      }
      patchMaterial(m, this.shared, {
        key, uniforms: { ...uniforms, vdFade: { value: fade } }, defines,
        vertexPars: TREE_VERT_PARS + (isRock ? 'varying vec3 vdWn;' : ''),
        fragmentPars: TREE_FRAG_PARS + (isRock ? ROCK_FRAG_PARS : ''),
        vertex, fragment, shadow,
      });
      return m;
    };
    const mkDepth = (fade: Vector4) => {
      const d = new MeshDepthMaterial({ map: tex, alphaTest: tex ? 0.5 : 0, side: tex ? DoubleSide : FrontSide });
      patchMaterial(d, this.shared, {
        key: 'treeDepth' + (tex ? 'f' : ''), uniforms: { ...uniforms, vdFade: { value: fade } }, defines,
        vertexPars: TREE_VERT_PARS,
        vertex: [['#include <begin_vertex>', 'vdTreeCompute();\nvec3 transformed = vdTP;'], ['#include <project_vertex>', '#include <project_vertex>\n' + TREE_WP]],
        fragmentPars: TREE_FRAG_PARS,
        fragment: [['#include <map_fragment>', TREE_MAP]],
      });
      return d;
    };
    const fade0 = NO_FADE(), fade1 = NO_FADE();
    const m0 = mkLit(fade0), m1 = mkLit(fade1), d0 = mkDepth(fade0), d1 = mkDepth(fade1), dS = mkDepth(NO_FADE());
    const lod0 = instancedDraw(built.lod0, 4000, m0, `verdant:${opts.name}:lod0`);
    const lod1 = instancedDraw(built.lod1, 16000, m1, `verdant:${opts.name}:lod1`);
    const shadow = instancedDraw(built.lod1, 20000, dS, `verdant:${opts.name}:shadow`);
    for (const [d, depth] of [[lod0, d0], [lod1, d1]] as const) {
      d.mesh.customDepthMaterial = depth;
      d.mesh.userData.nextgenDepthMaterial = depth;
      if (!isRock) d.mesh.userData.nextgenVelocity = this.velocityProvider(uniforms, d === lod0 ? fade0 : fade1, defines);
    }
    this.group.add(lod0.mesh, lod1.mesh);
    this.shadowScene.add(shadow.mesh);
    let maxScale = 0;
    const layer = opts.impostor ?? opts.kind !== 'rock' ? this.species.filter((s) => s.layer >= 0).length : -1;
    const inst = new Float32Array(count * 8);
    for (let i = 0; i < count; i++) {
      const o = i * 8;
      maxScale = Math.max(maxScale, data[o + 4]);
      inst[o] = data[o]; inst[o + 1] = data[o + 1]; inst[o + 2] = data[o + 2]; inst[o + 3] = data[o + 4];
      inst[o + 4] = data[o + 3]; inst[o + 5] = data[o + 5]; inst[o + 6] = data[o + 6];
      inst[o + 7] = Math.max(0, layer) + Math.min(0.999, Math.max(0, data[o + 7])) * 0.98;
    }
    this.species.push({
      opts, built, materials: [m0, m1, d0, d1, dS], inst, starts, cells, count, layer, maxScale, uniforms,
      fade0, fade1, lod0, lod1, shadow, tints, sway, translucency,
    });
  }

  private velocityProvider(uniforms: Record<string, IUniform>, fade: Vector4, defines: Record<string, string | number>): VelocityProvider {
    return {
      vertexShader: VD_COMMON + TREE_VERT_PARS + /* glsl */ `
void main() {
  mat3 B = vdTreeBasis();
  vec3 c = vdTreeWorld(position, B);
  vdTimeShift = -vdTimeDelta;
  vec3 p = vdTreeWorld(position, B);
  nextgenVelocity(c, p);
}`,
      uniforms: { ...this.shared.u, ...uniforms, vdFade: { value: fade } },
      defines,
      side: DoubleSide,
      isMoving: () => this.velocityOn,
    };
  }

  private build(o: SpeciesOptions, index: number): BuiltSpecies {
    const seed = (o.seed ?? index * 7 + 3) | 0;
    if (o.kind === 'rock') return finish('rock', buildRock(seed, 0), buildRock(seed, 1), null);
    const col = (c: Color | string | undefined, d: Color) => (c instanceof Color ? c : c ? new Color(c) : d);
    if (o.kind === 'broadleaf') {
      const sh: BroadleafShape = { ...DEFAULT_BROADLEAF, ...o.broadleaf, seed };
      sh.leaves = col(o.leaves, sh.leaves);
      sh.leavesAlt = col(o.leavesAlt, sh.leavesAlt);
      sh.trunk = col(o.bark, sh.trunk);
      const tex = broadleafTexture(sh);
      return finish('broadleaf', buildBroadleaf(sh, 0), buildBroadleaf(sh, 1), tex);
    }
    const shape: ConiferShape = { ...DEFAULT_SHAPE, ...o.shape, seed };
    shape.needles = col(o.needles, shape.needles);
    shape.tips = col(o.tips, shape.tips);
    shape.trunk = col(o.bark, shape.trunk);
    const tex = coniferTexture(shape);
    if (o.kind === 'shrub') return finish('shrub', buildShrub(seed, 0), buildShrub(seed, 1), tex);
    return finish('conifer', buildConifer(shape, 0), buildConifer(shape, 1), tex);
  }

  /**
   * Bake impostors for every species that wants them (after all species are added). Call again
   * after a quality change: the atlas is reallocated at the tier's resolution.
   */
  bakeImpostors(renderer: WebGLRenderer): void {
    const withImp = this.species.filter((s) => s.layer >= 0);
    if (withImp.length === 0) return;
    const q = this.q;
    this.atlas.allocate(q.impostorRes, q.impostorFrames, withImp.length, q.impostorBlend);
    for (const s of withImp) {
      const map = s.built.texture;
      if (map) renderer.initTexture(map);
      const avg = s.opts.kind === 'broadleaf'
        ? new Color(s.opts.leaves ?? DEFAULT_BROADLEAF.leaves)
        : s.opts.needles instanceof Color ? s.opts.needles : new Color(s.opts.needles ?? DEFAULT_SHAPE.needles);
      this.atlas.bake(renderer, s.layer, s.built, map, avg.clone().multiplyScalar(0.8), s.sway, s.tints, s.translucency);
    }
    if (this.impostorMesh) return;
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
    const au = { ...this.atlas.uniforms, vdLod: this.terrain.uniforms.vdLod };
    const live = { ...au, vdFade: { value: this.impFade } };
    const depth = this.atlas.depthMaterial(this.shared, live, '');
    const main = mkImp(this.impBuf, this.atlas.material(this.shared, live));
    main.m.name = 'verdant:impostors';
    main.m.customDepthMaterial = depth;
    main.m.userData.nextgenDepthMaterial = depth;
    main.m.receiveShadow = true;
    this.impostorMesh = main.m;
    this.impAttr = main.ib;
    this.group.add(main.m);
    const sh = mkImp(this.impShadowBuf, this.atlas.depthMaterial(this.shared, { ...au, vdFade: { value: NO_FADE() } }, ''));
    sh.m.name = 'verdant:impostors:shadow';
    this.impostorShadow = sh.m;
    this.impShadowAttr = sh.ib;
    this.shadowScene.add(sh.m);
  }

  /** Grow the impostor instance buffer after a tier change. */
  resize(maxInstances: number): void {
    if (maxInstances * 8 <= this.impBuf.length || !this.impostorMesh) return;
    this.impBuf = new Float32Array(maxInstances * 8);
    const ib = new InstancedInterleavedBuffer(this.impBuf, 8);
    ib.setUsage(DynamicDrawUsage);
    const g = this.impostorMesh.geometry as InstancedBufferGeometry;
    g.setAttribute('vdI0', new InterleavedBufferAttribute(ib, 4, 0));
    g.setAttribute('vdI1', new InterleavedBufferAttribute(ib, 4, 4));
    this.impAttr = ib;
    this.lastCam.set(1e9, 0, 0);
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
    this.velocityOn = this.swaying && this.q.motionVectors;
    for (const s of this.species) { s.lod0.mesh.visible = s.lod1.mesh.visible = this.enabled; }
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
    const band1 = q.fadeBand * ds, band0 = band1 * 0.5;
    if (band1 > 0) this.impFade.set(meshD - band1, meshD, impD * 0.9, impD);
    else this.impFade.set(-2, -1, impD * 0.9, impD);
    let impCount = 0;
    const impBuf = this.impBuf, impCap = impBuf.length / 8;
    const half = this.terrain.size / 2, C = this.cellSize, N = this.cellsN;
    const cx = this.cam.x, cy = this.cam.y, cz = this.cam.z;
    let tris = 0, n0 = 0, n1 = 0;
    for (const s of this.species) {
      const hasImp = s.layer >= 0 && this.impostors;
      const cull = Math.min((s.opts.cullDistance ?? 1e9) * ds, hasImp ? impD : meshD);
      const meshEnd = hasImp ? meshD : cull;
      // dithered crossfades: LOD0 -> LOD1 at lod1D, LOD1 -> impostor (or nothing) at meshEnd
      if (band1 > 0) {
        s.fade0.set(-2, -1, lod1D - band0, lod1D);
        s.fade1.set(lod1D - band0, lod1D, meshEnd - band1, meshEnd);
      } else {
        s.fade0.set(-2, -1, 1e8, 1e9);
        s.fade1.set(-2, -1, 1e8, 1e9);
      }
      const in0 = band1 > 0 ? lod1D - band0 : lod1D;
      const in2 = band1 > 0 && hasImp ? meshD - band1 : meshD;
      const h = s.built.height * s.maxScale + 2;
      const r = s.built.radius;
      let c0 = 0, c1 = 0;
      const b0 = s.lod0.buf, b1 = s.lod1.buf, cap0 = s.lod0.cap, cap1 = s.lod1.cap;
      const d = s.inst;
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
            if (n > 0 && hasImp) { impBuf.set(d.subarray(a * 8, (a + n) * 8), impCount * 8); impCount += n; }
            continue;
          }
          for (let k = a; k < b; k++) {
            const o = k * 8;
            const px = d[o], py = d[o + 1], pz = d[o + 2], sc = d[o + 3];
            const ex = px - cx, ey = py - cy, ez = pz - cz;
            const dd = Math.sqrt(ex * ex + ey * ey + ez * ez);
            if (dd > cull) continue;
            if (!this.inFrustum(px, py + s.built.centerY * sc, pz, r * sc)) continue;
            if (dd < lod1D && c0 < cap0) { copy8(d, o, b0, c0 * 8); c0++; }
            if (dd >= in0 && dd < meshEnd && c1 < cap1) { copy8(d, o, b1, c1 * 8); c1++; }
            if (hasImp && dd >= in2 && impCount < impCap) { copy8(d, o, impBuf, impCount * 8); impCount++; }
          }
        }
      }
      commit(s.lod0, c0);
      commit(s.lod1, c1);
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
      const cap = s.shadow.cap;
      const hgt = s.built.height * s.maxScale;
      if (!this.enabled) { commit(s.shadow, 0); continue; }
      const d = s.inst;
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
          for (let k = a; k < b; k++) {
            const o = k * 8;
            const px = d[o], py = d[o + 1] + hgt * 0.5, pz = d[o + 2];
            const qx = e[0] * px + e[4] * py + e[8] * pz + e[12];
            const qy = e[1] * px + e[5] * py + e[9] * pz + e[13];
            const r = s.built.radius * d[o + 3];
            if (Math.abs(qx) > half + r || Math.abs(qy) > half + r) continue;
            const dx = px - center.x, dz = pz - center.z;
            if ((dx * dx + dz * dz < meshRadius * meshRadius || s.layer < 0) && c < cap) { copy8(d, o, s.shadow.buf, c * 8); c++; }
            else if (s.layer >= 0 && impCount < impCap) { copy8(d, o, this.impShadowBuf, impCount * 8); impCount++; }
          }
        }
      }
      commit(s.shadow, c);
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

  /**
   * Canopy cover of the scattered trees on a 16 m grid (R8, 0..1 crown area per cell). The terrain
   * shades it as distant forest beyond the impostor range and in the far ring.
   */
  canopyTexture(): DataTexture {
    const n = 256, cell = this.terrain.size / n, half = this.terrain.size / 2;
    const acc = new Float32Array(n * n);
    for (const s of this.species) {
      if (s.layer < 0) continue;
      const r = s.built.radiusXZ * 0.8;
      for (let i = 0; i < s.count; i++) {
        const o = i * 8;
        const cx = Math.floor((s.inst[o] + half) / cell), cz = Math.floor((s.inst[o + 2] + half) / cell);
        if (cx < 0 || cz < 0 || cx >= n || cz >= n) continue;
        const sc = s.inst[o + 3];
        acc[cz * n + cx] += Math.PI * r * r * sc * sc;
      }
    }
    const px = new Uint8Array(n * n * 4);
    for (let i = 0; i < n * n; i++) {
      const v = Math.min(1, acc[i] / (cell * cell));
      px[i * 4] = Math.round(Math.sqrt(v) * 255); px[i * 4 + 3] = 255;
    }
    const t = new DataTexture(px, n, n, RGBAFormat, UnsignedByteType);
    t.wrapS = t.wrapT = MirroredRepeatWrapping;
    t.magFilter = LinearFilter;
    t.minFilter = LinearMipmapLinearFilter;
    t.generateMipmaps = true;
    t.needsUpdate = true;
    return t;
  }

  /** Force the next update to rebuild the instance lists. */
  invalidate(): void { this.lastCam.set(1e9, 0, 0); }

  dispose(): void {
    for (const s of this.species) {
      s.built.lod0.dispose(); s.built.lod1.dispose(); s.built.texture?.dispose();
      for (const m of s.materials) m.dispose();
      for (const d of [s.lod0, s.lod1, s.shadow]) d.mesh.geometry.dispose();
    }
    this.impostorMesh?.geometry.dispose();
    this.impostorShadow?.geometry.dispose();
    this.atlas.dispose();
  }
}

function copy8(src: Float32Array, o: number, dst: Float32Array, p: number): void {
  dst[p] = src[o]; dst[p + 1] = src[o + 1]; dst[p + 2] = src[o + 2]; dst[p + 3] = src[o + 3];
  dst[p + 4] = src[o + 4]; dst[p + 5] = src[o + 5]; dst[p + 6] = src[o + 6]; dst[p + 7] = src[o + 7];
}

function triCount(g: BufferGeometry): number {
  return (g.index ? g.index.count : g.attributes.position.count) / 3;
}

