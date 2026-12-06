/**
 * Runtime impostors: each species is rendered once at startup from G×G directions on a
 * hemi-octahedral grid (Ryan Brucks' octahedral impostors, upper hemisphere only) into two
 * array render targets (albedo+alpha, object-space normal). Far instances are single camera-facing
 * quads that pick (or bilinearly blend) the frames nearest to the view direction.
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
import type { BuiltSpecies } from './species';
import { patchMaterial, type SharedUniforms } from './shared';

const CAPTURE_VERT = /* glsl */ `
varying vec2 vUv;
varying vec3 vCol;
varying vec3 vN;
void main() {
  vUv = uv;
#ifdef USE_COLOR
  vCol = color;
#else
  vCol = vec3(1.0);
#endif
  vN = normalize(normal);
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
void main() {
  vec4 t = useMap > 0.5 ? texture2D(map, vUv) : vec4(1.0);
  if (t.a < 0.5) discard;
  if (mode < 0.5) gl_FragColor = vec4(t.rgb * vCol * tint, 1.0);
  else {
    vec3 n = normalize(vN) * (gl_FrontFacing ? 1.0 : 1.0);
    gl_FragColor = vec4(n * 0.5 + 0.5, 1.0);
  }
}`;

export const IMPOSTOR_GLSL = /* glsl */ `
uniform highp sampler2DArray vdImpAlb;
uniform highp sampler2DArray vdImpNrm;
uniform vec4 vdImp;          // frames per side, blend, 0, 0
uniform vec4 vdImpSp[8];     // per layer: centre y, radius, 0, 0
vec2 vdHemiOct(vec3 d) {
  d.y = max(d.y, 0.0);
  vec2 q = d.xz / (abs(d.x) + d.y + abs(d.z));
  return vec2(q.x + q.y, q.x - q.y) * 0.5 + 0.5;
}
`;

const IMP_VERT_PARS = /* glsl */ `
attribute vec4 vdI0;   // x, y, z, scale
attribute vec4 vdI1;   // rotY, layer, tint, 0
varying vec3 vdIuv;    // cell uv, layer
varying vec4 vdIf;     // frame base xy, frac xy
varying vec3 vdWp;
varying float vdAbove;
varying float vdTint;
varying float vdRot;
vec3 vdPos; vec3 vdNrm;
void vdCompute() {
  int layer = int(vdI1.y + 0.5);
  vec4 sp = vdImpSp[layer];
  float sc = vdI0.w;
  vec3 C = vdI0.xyz + vec3(0.0, sp.x * sc, 0.0);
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
  vec2 corner = position.xy;
  vdPos = C + (right * corner.x + up * corner.y) * R;
  vdNrm = v;
  vdIuv = vec3(corner * 0.5 + 0.5, float(layer));
  vdIf = vec4(base, fr);
  vdWp = vdPos;
  vdAbove = vdPos.y - vdI0.y;
  vdTint = vdI1.z;
  vdRot = vdI1.x;
}
`;

const IMP_FRAG_PARS = /* glsl */ `
varying vec3 vdIuv;
varying vec4 vdIf;
varying vec3 vdWp;
varying float vdAbove;
varying float vdTint;
varying float vdRot;
vec3 vdImpN;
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
}
`;

export class ImpostorAtlas {
  readonly albedo: WebGLArrayRenderTarget;
  readonly normal: WebGLArrayRenderTarget;
  readonly frames: number;
  readonly uniforms: Record<string, IUniform>;
  bakeMs = 0;

  constructor(readonly res: number, frames: number, readonly layers: number, blend: boolean) {
    this.frames = frames;
    const W = res * frames;
    const mk = (srgb: boolean) => {
      const t = new WebGLArrayRenderTarget(W, W, layers, { depthBuffer: true, generateMipmaps: true, minFilter: LinearMipmapLinearFilter, magFilter: LinearFilter });
      t.texture.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
      t.texture.generateMipmaps = true;
      t.texture.minFilter = LinearMipmapLinearFilter;
      return t;
    };
    this.albedo = mk(true);
    this.normal = mk(false);
    this.uniforms = {
      vdImpAlb: { value: this.albedo.texture as Texture },
      vdImpNrm: { value: this.normal.texture as Texture },
      vdImp: { value: new Vector4(frames, blend ? 1 : 0, 0, 0) },
      vdImpSp: { value: Array.from({ length: 8 }, () => new Vector4()) },
    };
  }

  /** Render species `layer` into the atlas. `material` supplies map + tint. */
  bake(renderer: WebGLRenderer, layer: number, sp: BuiltSpecies, map: Texture | null, tint: Color, clear: Color): void {
    const t0 = performance.now();
    const G = this.frames, res = this.res;
    (this.uniforms.vdImpSp.value as Vector4[])[layer].set(sp.centerY, sp.radius, 0, 0);
    const mat = new ShaderMaterial({
      vertexShader: CAPTURE_VERT,
      fragmentShader: CAPTURE_FRAG,
      uniforms: { map: { value: map }, tint: { value: tint }, useMap: { value: map ? 1 : 0 }, mode: { value: 0 } },
      vertexColors: true,
      side: DoubleSide,
    });
    const scene = new Scene();
    const mesh = new Mesh(sp.lod0, mat);
    scene.add(mesh);
    const R = sp.radius;
    const cam = new OrthographicCamera(-R, R, R, -R, 0.01, R * 4);
    const center = new Vector3(0, sp.centerY, 0);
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
      if (mode === 0) renderer.setClearColor(clear, 0);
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

  material(shared: SharedUniforms): MeshStandardMaterial {
    const m = new MeshStandardMaterial({ color: 0xffffff, roughness: 0.85, metalness: 0 });
    m.name = 'verdant:impostor';
    patchMaterial(m, shared, {
      key: 'impostor',
      uniforms: this.uniforms,
      vertexPars: IMPOSTOR_GLSL + IMP_VERT_PARS,
      fragmentPars: IMPOSTOR_GLSL + IMP_FRAG_PARS,
      vertex: [
        ['#include <beginnormal_vertex>', 'vdCompute();\nvec3 objectNormal = vdNrm;'],
        ['#include <begin_vertex>', 'vec3 transformed = vdPos;'],
      ],
      fragment: [
        ['#include <map_fragment>', `#include <map_fragment>
  vec4 vdA, vdN;
  vdImpSample(vdA, vdN);
  if (vdA.a < 0.5) discard;
  diffuseColor.rgb = vdA.rgb * mix(vec3(0.82, 0.95, 0.8), vec3(1.12, 1.04, 0.88), vdTint);
  {
    vec3 ln = normalize(vdN.xyz * 2.0 - 1.0);
    float c = cos(vdRot), s = sin(vdRot);
    vdImpN = normalize(vec3(c * ln.x + s * ln.z, ln.y, -s * ln.x + c * ln.z));
  }`],
        ['#include <normal_fragment_maps>', 'normal = normalize((viewMatrix * vec4(vdImpN, 0.0)).xyz);\n#include <normal_fragment_maps>'],
      ],
      shadow: { pos: 'vdWp', normal: 'vdImpN', above: 'vdAbove' },
    });
    return m;
  }

  depthMaterial(shared: SharedUniforms): MeshDepthMaterial {
    const m = new MeshDepthMaterial();
    patchMaterial(m, shared, {
      key: 'impostorDepth',
      uniforms: this.uniforms,
      vertexPars: IMPOSTOR_GLSL + IMP_VERT_PARS,
      fragmentPars: IMPOSTOR_GLSL + IMP_FRAG_PARS,
      vertex: [['#include <begin_vertex>', 'vdCompute();\nvec3 transformed = vdPos;']],
      fragment: [['#include <alphatest_fragment>', '{ vec4 a, n; vdImpSample(a, n); if (a.a < 0.5) discard; }\n#include <alphatest_fragment>']],
    });
    return m;
  }

  dispose(): void {
    this.albedo.dispose();
    this.normal.dispose();
  }
}
