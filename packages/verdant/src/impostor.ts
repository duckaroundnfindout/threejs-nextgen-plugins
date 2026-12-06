/**
 * Runtime impostors: each species is rendered once at startup from G×G directions on a
 * hemi-octahedral grid (Ryan Brucks' octahedral impostors, upper hemisphere only) into two
 * array render targets:
 *   albedo: rgb albedo (crown AO baked in), a = depth along the frame's view axis (0..1 over ±R)
 *   normal: rgb object-space normal, a = coverage
 * Far instances are camera-facing quads (as wide as the crown, not the bounding sphere) that
 * bilinearly blend the four frames nearest to the view direction. The depth channel moves the
 * shaded point back into the crown, so shadow lookups and the sun's back-light happen where the
 * foliage actually is (a lit "volume", not a flat card). Instances crossfade with the mesh LOD
 * (screen-space dither, resolved by TAA) and sway with the shared wind.
 */
import {
  Color,
  DoubleSide,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  MeshDepthMaterial,
  MeshStandardMaterial,
  NoColorSpace,
  OrthographicCamera,
  Scene,
  ShaderMaterial,
  SRGBColorSpace,
  Vector3,
  Vector4,
  WebGLArrayRenderTarget,
  type IUniform,
  type Texture,
  type WebGLRenderer,
} from 'three';
import { BARK_V, type BuiltSpecies } from './species';
import { patchMaterial, type SharedUniforms } from './shared';

const CAPTURE_VERT = /* glsl */ `
uniform vec3 uCenter;
uniform vec3 uDir;
uniform float uR;
varying vec2 vUv;
varying vec3 vCol;
varying vec3 vN;
varying float vDepth;
void main() {
  vUv = uv;
#ifdef USE_COLOR
  vCol = color;
#else
  vCol = vec3(1.0);
#endif
  vN = normalize(normal);
  vDepth = dot(position - uCenter, uDir) / uR;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const CAPTURE_FRAG = /* glsl */ `
uniform sampler2D map;
uniform vec3 tint;
uniform float useMap;
uniform float mode;
varying vec2 vUv;
varying vec3 vCol;
varying vec3 vN;
varying float vDepth;
void main() {
  vec4 t = vec4(1.0);
  if (useMap > 0.5) {
    vec2 muv = vUv;
    if (muv.y >= 1.0) muv.y = ${BARK_V.toFixed(4)} + 0.01 + fract(muv.y) * ${(0.98 - BARK_V).toFixed(4)};
    t = texture2D(map, muv);
  }
  if (t.a < 0.4) discard;
  if (mode < 0.5) gl_FragColor = vec4(t.rgb * vCol * tint, clamp(vDepth * 0.5 + 0.5, 0.0, 1.0));
  else gl_FragColor = vec4(normalize(vN) * 0.5 + 0.5, 1.0);
}`;

export const IMPOSTOR_GLSL = /* glsl */ `
uniform highp sampler2DArray vdImpAlb;
uniform highp sampler2DArray vdImpNrm;
uniform vec4 vdImp;          // frames per side, blend, 0, 0
uniform vec4 vdImpSp[8];     // per layer: centre y, radius, half width / radius, sway
uniform vec3 vdImpTintA[8];
uniform vec3 vdImpTintB[8];
uniform float vdImpTr[8];    // per layer: foliage translucency
uniform vec4 vdLod;          // terrain CDLOD: patch quads, morph start, range0, 0
uniform vec4 vdFade;         // in start, in end, out start, out end (camera distance to the base)
vec2 vdHemiOct(vec3 d) {
  d.y = max(d.y, 0.0);
  vec2 q = d.xz / (abs(d.x) + d.y + abs(d.z));
  return vec2(q.x + q.y, q.x - q.y) * 0.5 + 0.5;
}
`;

const IMP_VERT_PARS = /* glsl */ `
attribute vec4 vdI0;   // x, y, z, scale
attribute vec4 vdI1;   // rotY, nx, nz, layer + rand
varying vec3 vdIuv;    // cell uv, layer
varying vec4 vdIf;     // frame base xy, frac xy
varying vec3 vdWp;
varying vec3 vdIv;     // world: towards the camera
varying float vdIR;
varying float vdAbove;
varying vec3 vdTintV;
varying float vdRot;
varying float vdFadeIn;
varying float vdFadeOut;
varying float vdTr;
vec3 vdPos; vec3 vdNrm;
void vdCompute() {
  int layer = int(floor(vdI1.w));
  float rnd = fract(vdI1.w) / 0.98;
  vec4 sp = vdImpSp[layer];
  float sc = vdI0.w;
  vec3 B0 = vdI0.xyz;
  if (!isOrthographic && vdLod.z > 0.0) {
    // stand on the terrain as CDLOD draws it here (coarse levels flatten ridges: no floating trees)
    float dB = distance(cameraPosition, B0);
    float L = max(0.0, ceil(log2(max(dB, 1.0) / vdLod.z)));
    float rg = vdLod.z * exp2(L);
    float km = clamp((dB - rg * vdLod.y) / (rg * (1.0 - vdLod.y)), 0.0, 1.0);
    int li = int(L);
    if (li > 0) B0.y += mix(vdHeightLvl(B0.xz, li), vdHeightLvl(B0.xz, li + 1), km) - vdHeightLvl(B0.xz, 0);
  }
  vec3 C = B0 + vec3(0.0, sp.x * sc, 0.0);
  float R = sp.y * sc;
  vec3 v = isOrthographic ? normalize((inverse(viewMatrix) * vec4(0.0, 0.0, 1.0, 0.0)).xyz) : normalize(cameraPosition - C);
  float c = cos(vdI1.x), s = sin(vdI1.x);
  // world -> local (undo the rotation about Y)
  vec3 lv = vec3(c * v.x - s * v.z, v.y, s * v.x + c * v.z);
  lv.y = max(lv.y, 0.02);
  lv = normalize(lv);
  float G = vdImp.x;
  vec2 f = clamp(vdHemiOct(lv) * G - 0.5, vec2(0.0), vec2(G - 1.001));
  vec2 base = floor(f);
  vec2 fr = f - base;
  if (vdImp.y < 0.5) { base = floor(f + 0.5); fr = vec2(0.0); }
  vec3 right = abs(v.y) > 0.999 ? vec3(1.0, 0.0, 0.0) : normalize(cross(vec3(0.0, 1.0, 0.0), v));
  vec3 up = cross(v, right);
  // quad only as wide as the crown (less overdraw than the bounding square)
  vec2 corner = position.xy * vec2(sp.z, 1.0);
  vdPos = C + (right * corner.x + up * corner.y) * R;
  // sway: shear the top of the quad with the shared wind field
  vec2 w = vdWindAt(vdI0.xz, fract(vdI0.x * 0.137 + vdI0.z * 0.071));
  float hk = clamp((vdPos.y - B0.y) / max(2.0 * sp.x * sc, 1.0), 0.0, 1.0);
  vdPos.xz += w * hk * hk * sp.x * 2.0 * sc * 0.035 * sp.w;
  vdNrm = v;
  vdIuv = vec3(corner * 0.5 + 0.5, float(layer));
  vdIf = vec4(base, fr);
  vdWp = vdPos;
  vdIv = v;
  vdIR = R;
  vdAbove = vdPos.y - B0.y;
  vdTr = vdImpTr[layer];
  vdTintV = mix(vdImpTintA[layer], vdImpTintB[layer], rnd) * (0.9 + 0.2 * fract(rnd * 7.31));
  vdRot = vdI1.x;
  float d = distance(cameraPosition, vdI0.xyz);
  vdFadeIn = 1.0 - smoothstep(vdFade.x, vdFade.y, d);
  vdFadeOut = 1.0 - smoothstep(vdFade.z, vdFade.w, d);
}
`;

const IMP_FRAG_PARS = /* glsl */ `
varying vec3 vdIuv;
varying vec4 vdIf;
varying vec3 vdWp;
varying vec3 vdIv;
varying float vdIR;
varying float vdAbove;
varying vec3 vdTintV;
varying float vdRot;
varying float vdFadeIn;
varying float vdFadeOut;
varying float vdTr;
vec3 vdImpN;
vec3 vdImpWp;
void vdImpSample(out vec4 alb, out vec4 nrm) {
  float G = vdImp.x;
  vec2 cell = clamp(vdIuv.xy, 0.002, 0.998);
  alb = vec4(0.0); nrm = vec4(0.0);
  for (int k = 0; k < 4; k++) {
    vec2 o = vec2(float(k & 1), float(k >> 1));
    float w = (o.x > 0.5 ? vdIf.z : 1.0 - vdIf.z) * (o.y > 0.5 ? vdIf.w : 1.0 - vdIf.w);
    if (w < 0.01) continue;
    vec2 fr = min(vdIf.xy + o, vec2(G - 1.0));
    vec3 uvw = vec3((fr + cell) / G, vdIuv.z);
    alb += texture(vdImpAlb, uvw) * w;
    nrm += texture(vdImpNrm, uvw) * w;
  }
  // coverage-preserving alpha: mips average thin foliage away, scale it back up with the mip level
  vec2 ts = vec2(textureSize(vdImpNrm, 0).xy) / G;
  vec2 gx = dFdx(vdIuv.xy) * ts, gy = dFdy(vdIuv.xy) * ts;
  float mip = 0.5 * log2(max(max(dot(gx, gx), dot(gy, gy)), 1e-8));
  nrm.a *= 1.0 + max(mip, 0.0) * 0.3;
}
void vdImpDither() {
  float xi = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + vdFrameJitter);
  if (xi < vdFadeIn || xi >= vdFadeOut) discard;
}
`;

export class ImpostorAtlas {
  albedo: WebGLArrayRenderTarget | null = null;
  normal: WebGLArrayRenderTarget | null = null;
  frames = 8;
  res = 128;
  /** shared by the impostor materials; values are swapped on a rebake */
  readonly uniforms: Record<string, IUniform>;
  bakeMs = 0;

  constructor() {
    this.uniforms = {
      vdImpAlb: { value: null as Texture | null },
      vdImpNrm: { value: null as Texture | null },
      vdImp: { value: new Vector4(8, 1, 0, 0) },
      vdImpSp: { value: Array.from({ length: 8 }, () => new Vector4()) },
      vdImpTintA: { value: Array.from({ length: 8 }, () => new Color(1, 1, 1)) },
      vdImpTintB: { value: Array.from({ length: 8 }, () => new Color(1, 1, 1)) },
      vdImpTr: { value: new Array(8).fill(1) },
      vdLod: { value: new Vector4() },
      vdFade: { value: new Vector4(-2, -1, 1e8, 1e9) },
    };
  }

  /** (Re)allocate the arrays. Keeps the uniforms object, so materials pick up the new textures. */
  allocate(res: number, frames: number, layers: number, blend: boolean): void {
    this.albedo?.dispose();
    this.normal?.dispose();
    this.res = res;
    this.frames = frames;
    const W = res * frames;
    const mk = (srgb: boolean) => {
      const t = new WebGLArrayRenderTarget(W, W, Math.max(1, layers), { depthBuffer: true, generateMipmaps: true, minFilter: LinearMipmapLinearFilter, magFilter: LinearFilter });
      t.texture.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
      t.texture.generateMipmaps = true;
      t.texture.minFilter = LinearMipmapLinearFilter;
      return t;
    };
    this.albedo = mk(true);
    this.normal = mk(false);
    this.uniforms.vdImpAlb.value = this.albedo.texture;
    this.uniforms.vdImpNrm.value = this.normal.texture;
    (this.uniforms.vdImp.value as Vector4).set(frames, blend ? 1 : 0, 0, 0);
    this.bakeMs = 0;
  }

  /** Render species `layer` into the atlas. */
  bake(renderer: WebGLRenderer, layer: number, sp: BuiltSpecies, map: Texture | null, clear: Color, sway: number, tints: [Color, Color], translucency: number): void {
    if (!this.albedo || !this.normal) return;
    const t0 = performance.now();
    const G = this.frames, res = this.res;
    (this.uniforms.vdImpSp.value as Vector4[])[layer].set(sp.centerY, sp.radius, sp.radiusXZ / sp.radius, sway);
    (this.uniforms.vdImpTintA.value as Color[])[layer].copy(tints[0]);
    (this.uniforms.vdImpTintB.value as Color[])[layer].copy(tints[1]);
    (this.uniforms.vdImpTr.value as number[])[layer] = translucency;
    const R = sp.radius;
    const center = new Vector3(0, sp.centerY, 0);
    const dirU = new Vector3();
    const mat = new ShaderMaterial({
      vertexShader: CAPTURE_VERT,
      fragmentShader: CAPTURE_FRAG,
      uniforms: {
        map: { value: map }, tint: { value: new Color(1, 1, 1) }, useMap: { value: map ? 1 : 0 }, mode: { value: 0 },
        uCenter: { value: center }, uDir: { value: dirU }, uR: { value: R },
      },
      vertexColors: true,
      side: DoubleSide,
    });
    const scene = new Scene();
    const mesh = new Mesh(sp.lod0, mat);
    scene.add(mesh);
    const cam = new OrthographicCamera(-R, R, R, -R, 0.01, R * 4);
    const d = new Vector3(), right = new Vector3(), up = new Vector3(), Y = new Vector3(0, 1, 0);
    const prevTarget = renderer.getRenderTarget();
    const prevAuto = renderer.autoClear;
    const prevClear = new Color();
    renderer.getClearColor(prevClear);
    const prevAlpha = renderer.getClearAlpha();
    for (let mode = 0; mode < 2; mode++) {
      const rt = mode === 0 ? this.albedo : this.normal;
      mat.uniforms.mode.value = mode;
      renderer.setRenderTarget(rt, layer);
      rt.scissorTest = false;
      rt.viewport.set(0, 0, res * G, res * G);
      // albedo alpha is depth: clear to the middle so mips at the silhouette stay neutral
      if (mode === 0) renderer.setClearColor(clear, 0.5);
      else renderer.setClearColor(new Color(0.5, 1, 0.5), 0);
      renderer.clear(true, true, false);
      renderer.autoClear = false;
      rt.scissorTest = true;
      for (let j = 0; j < G; j++) {
        for (let i = 0; i < G; i++) {
          const ex = ((i + 0.5) / G) * 2 - 1, ey = ((j + 0.5) / G) * 2 - 1;
          const qx = (ex + ey) * 0.5, qz = (ex - ey) * 0.5;
          d.set(qx, Math.max(0, 1 - Math.abs(qx) - Math.abs(qz)), qz).normalize();
          if (Math.abs(d.y) > 0.999) right.set(1, 0, 0);
          else right.crossVectors(Y, d).normalize();
          up.crossVectors(d, right);
          cam.position.copy(center).addScaledVector(d, R * 2);
          cam.up.copy(up);
          cam.lookAt(center);
          cam.updateMatrixWorld();
          dirU.copy(d);
          rt.viewport.set(i * res, j * res, res, res);
          rt.scissor.set(i * res, j * res, res, res);
          renderer.setRenderTarget(rt, layer);
          renderer.clear(false, true, false);
          renderer.render(scene, cam);
        }
      }
      rt.scissorTest = false;
      rt.viewport.set(0, 0, res * G, res * G);
    }
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAuto;
    renderer.setClearColor(prevClear, prevAlpha);
    mat.dispose();
    this.bakeMs += performance.now() - t0;
  }

  material(shared: SharedUniforms, uniforms: Record<string, IUniform>): MeshStandardMaterial {
    const m = new MeshStandardMaterial({ color: 0xffffff, roughness: 0.82, metalness: 0 });
    m.name = 'verdant:impostor';
    patchMaterial(m, shared, {
      key: 'impostor',
      uniforms,
      vertexPars: IMPOSTOR_GLSL + IMP_VERT_PARS,
      fragmentPars: IMPOSTOR_GLSL + IMP_FRAG_PARS,
      vertex: [
        ['#include <beginnormal_vertex>', 'vdCompute();\nvec3 objectNormal = vdNrm;'],
        ['#include <begin_vertex>', 'vec3 transformed = vdPos;'],
      ],
      fragment: [
        ['#include <map_fragment>', `#include <map_fragment>
  vdImpDither();
  vec4 vdA, vdN;
  vdImpSample(vdA, vdN);
  if (vdN.a < 0.5) discard;
  diffuseColor.rgb = vdA.rgb * vdTintV;
  // pixel depth: move the shading point into the crown
  vdImpWp = vdWp - vdIv * (vdA.a * 2.0 - 1.0) * vdIR;
  {
    vec3 ln = normalize(vdN.xyz * 2.0 - 1.0);
    float c = cos(vdRot), s = sin(vdRot);
    vdImpN = normalize(vec3(c * ln.x + s * ln.z, ln.y, -s * ln.x + c * ln.z));
  }`],
        ['#include <normal_fragment_maps>', 'normal = normalize((viewMatrix * vec4(vdImpN, 0.0)).xyz);\n#include <normal_fragment_maps>'],
        ['#include <lights_fragment_end>', `
  {
    vec3 Vw = normalize(vdImpWp - cameraPosition);
    totalEmissiveRadiance += vdFoliageTransmission(Vw, vdImpN, diffuseColor.rgb) * vdTr;
  }
#include <lights_fragment_end>`],
      ],
      shadow: { pos: 'vdImpWp', normal: 'vdImpN', above: 'max(vdAbove - (vdWp.y - vdImpWp.y), 0.0)' },
    });
    return m;
  }

  depthMaterial(shared: SharedUniforms, uniforms: Record<string, IUniform>, key: string): MeshDepthMaterial {
    const m = new MeshDepthMaterial();
    patchMaterial(m, shared, {
      key: 'impostorDepth' + key,
      uniforms,
      vertexPars: IMPOSTOR_GLSL + IMP_VERT_PARS,
      fragmentPars: IMPOSTOR_GLSL + IMP_FRAG_PARS,
      vertex: [['#include <begin_vertex>', 'vdCompute();\nvec3 transformed = vdPos;']],
      fragment: [['#include <alphatest_fragment>', '{ vdImpDither(); vec4 a, n; vdImpSample(a, n); if (n.a < 0.5) discard; }\n#include <alphatest_fragment>']],
    });
    return m;
  }

  dispose(): void {
    this.albedo?.dispose();
    this.normal?.dispose();
  }
}
