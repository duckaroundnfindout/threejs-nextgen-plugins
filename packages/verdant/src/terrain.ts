/**
 * CDLOD terrain (Strugar 2010): a quadtree selected on the CPU every frame, drawn as ONE
 * instanced draw of a single grid patch. Vertices morph continuously to the next-coarser grid
 * (and to the next height mip) as they approach the LOD range, so there are no cracks and no
 * popping. Heights come from an R32F mip atlas sampled with texelFetch in the vertex shader;
 * shading (normals, splatting) is per pixel from full-resolution textures.
 */
import {
  Box3,
  BufferAttribute,
  ClampToEdgeWrapping,
  DataArrayTexture,
  DataTexture,
  DynamicDrawUsage,
  FloatType,
  Frustum,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  MirroredRepeatWrapping,
  Mesh,
  MeshDepthMaterial,
  MeshStandardMaterial,
  NearestFilter,
  NoColorSpace,
  RedFormat,
  RepeatWrapping,
  RGBAFormat,
  SRGBColorSpace,
  Sphere,
  UnsignedByteType,
  Vector3,
  Vector4,
  type Camera,
  type IUniform,
  type PerspectiveCamera,
  type Wrapping,
} from 'three';
import { patchMaterial, type QualitySettings, type SharedUniforms } from './shared';
import type { TerrainResult } from './worker';

export interface TerrainData extends TerrainResult {
  n: number;
  size: number;
  mipCount: number;
  leafN: number;
}

const TERRAIN_VERT_PARS = /* glsl */ `
attribute vec4 vdNode;     // x0, z0, size, level
uniform vec4 vdLod;        // patch quads, morph start (fraction of range), range0, 0
varying vec3 vdW;
vec3 vdPos; vec3 vdNrm;
void vdCompute() {
  vec2 g = position.xz;
  float sz = vdNode.z / vdLod.x;
  int lvl = int(vdNode.w + 0.5);
  vec2 xz = vdNode.xy + g * sz;
  float h0 = vdHeightLvl(xz, lvl);
  float dist = distance(vec3(xz.x, h0, xz.y), cameraPosition);
  float range = vdLod.z * exp2(float(lvl));
  float k = clamp((dist - range * vdLod.y) / (range * (1.0 - vdLod.y)), 0.0, 1.0);
  vec2 fr = fract(g * 0.5) * 2.0;
  vec2 xzm = vdNode.xy + (g - fr * k) * sz;
  float h = mix(vdHeightLvl(xzm, lvl), vdHeightLvl(xzm, lvl + 1), k);
  vdPos = vec3(xzm.x, h, xzm.y);
  vdNrm = vdDecodeNormal(textureLod(vdNormalTex, vdTerrainUv(xzm), float(lvl)));
}
`;

const TERRAIN_FRAG_PARS = /* glsl */ `
uniform highp sampler2DArray vdAlbedoArr;
uniform highp sampler2DArray vdLayerNrmArr;
uniform vec4 vdScaleA;     // world tile size of grass, dirt, rock, sand
uniform vec4 vdScaleB;     // snow tile, far multiplier, far start, far end
uniform vec4 vdLook;       // height-blend sharpness, normal strength, macro variation, layers ready
uniform vec3 vdGrassTint;
uniform sampler2D vdForestTex;   // R: canopy cover of the scattered trees (0..1)
uniform vec4 vdForestP;          // canopy fade start, end (m), 0, 0
uniform vec3 vdForestCol;
varying vec3 vdW;
vec3 vdNw; float vdRough;

vec2 vdRot(vec2 p) { return vec2(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8); }

void vdLayer(int i, vec2 uv, vec2 dx, vec2 dy, inout vec4 a, inout vec4 n, float w) {
  a += textureGrad(vdAlbedoArr, vec3(uv, float(i)), dx, dy) * w;
  n += textureGrad(vdLayerNrmArr, vec3(uv, float(i)), dx, dy) * w;
}

void vdSplat(float dist, vec3 N, vec4 ctrl, vec4 nz, float wts[5], out vec3 alb, out float rough, out vec3 nW, out float ao) {
  float scales[5] = float[5](vdScaleA.x, vdScaleA.y, vdScaleA.z, vdScaleA.w, vdScaleB.x);
  float far = smoothstep(vdScaleB.z, vdScaleB.w, dist);
#ifndef VD_TWO_SCALE
  far = 0.0;
#endif
  vec2 xz = vdW.xz;
  vec2 dxz = dFdx(xz), dyz = dFdy(xz);
  vec2 xzF = vdRot(xz) / vdScaleB.y;
  vec2 dxF = vdRot(dxz) / vdScaleB.y, dyF = vdRot(dyz) / vdScaleB.y;
#ifdef VD_TRIPLANAR
  vec3 tw = pow(abs(N), vec3(4.0));
  tw /= tw.x + tw.y + tw.z;
  vec2 dzy = dFdx(vdW.zy), dzyy = dFdy(vdW.zy), dxy = dFdx(vdW.xy), dxyy = dFdy(vdW.xy);
#endif
  vec4 la[5]; vec4 ln[5];
  float best = -1.0;
  float hb[5];
  for (int i = 0; i < 5; i++) {
    la[i] = vec4(0.0); ln[i] = vec4(0.5, 0.5, 1.0, 1.0); hb[i] = -1.0;
    if (wts[i] < 0.004) continue;
    float s = scales[i];
    vec4 a = vec4(0.0), n = vec4(0.0);
#ifdef VD_TRIPLANAR
    if (i == 2 && tw.y < 0.97) {
      // rock on steep ground: triplanar (top plane + two side planes)
      if (tw.y > 0.01) vdLayer(i, xz / s, dxz / s, dyz / s, a, n, tw.y);
      vec4 nx = vec4(0.0), nzp = vec4(0.0), ax = vec4(0.0), az = vec4(0.0);
      vdLayer(i, vdW.zy / s, dzy / s, dzyy / s, ax, nx, 1.0);
      vdLayer(i, vdW.xy / s, dxy / s, dxyy / s, az, nzp, 1.0);
      a += ax * tw.x + az * tw.z;
      // side-plane normals as top-style xy so the generic perturbation below applies
      n += vec4(nx.yx, nx.zw) * tw.x + nzp * tw.z;
      if (dist < 260.0) {
        // second, finer rock octave on cliffs: sharp cracks and edges close up
        float s2 = s * 0.27, k = (1.0 - smoothstep(120.0, 260.0, dist)) * (1.0 - tw.y);
        vec4 fa = vec4(0.0), fn = vec4(0.0), fa2 = vec4(0.0), fn2 = vec4(0.0);
        vdLayer(i, vdRot(vdW.zy) / s2, vdRot(dzy) / s2, vdRot(dzyy) / s2, fa, fn, tw.x / max(tw.x + tw.z, 1e-3));
        vdLayer(i, vdRot(vdW.xy) / s2, vdRot(dxy) / s2, vdRot(dxyy) / s2, fa2, fn2, tw.z / max(tw.x + tw.z, 1e-3));
        fa += fa2; fn = vec4(fn.yx, fn.zw) + fn2;
        a.rgb *= mix(vec3(1.0), fa.rgb * 2.2, 0.55 * k);
        a.a = mix(a.a, a.a * 0.6 + fa.a * 0.5, k);
        n.xy = mix(n.xy, n.xy + (fn.xy - 0.5) * 1.3, k);
        n.w *= mix(1.0, fn.w * 1.2, 0.5 * k);
      }
      // strata: warped horizontal banding of the rock faces
      float band = sin((vdW.y + (nz.y - 0.5) * 40.0 + a.a * 6.0) * 0.42) * sin((vdW.y + nz.x * 25.0) * 0.11 + 1.3);
      a.rgb *= 1.0 + band * 0.12 * (1.0 - tw.y);
    } else
#endif
    {
      if (far < 0.999) vdLayer(i, xz / s, dxz / s, dyz / s, a, n, 1.0 - far);
      if (far > 0.001) vdLayer(i, xzF / s, dxF / s, dyF / s, a, n, far);
    }
    la[i] = a; ln[i] = n;
    hb[i] = wts[i] + a.a * vdLook.x * min(wts[i] * 4.0, 1.0);
    best = max(best, hb[i]);
  }
  float depth = 0.12 * vdLook.x + 0.02;
  float tot = 0.0;
  vec4 A = vec4(0.0), Nn = vec4(0.0);
  for (int i = 0; i < 5; i++) {
    float b = max(hb[i] - (best - depth), 0.0);
    tot += b;
    A += la[i] * b;
    Nn += ln[i] * b;
  }
  A /= max(tot, 1e-5);
  Nn /= max(tot, 1e-5);
  alb = A.rgb;
  rough = Nn.z;
  ao = Nn.w;
  vec2 t = (Nn.xy * 2.0 - 1.0) * vdLook.y;
  nW = normalize(N + vec3(t.x, 0.0, t.y));
}
`;

const TERRAIN_FRAG_MAIN = /* glsl */ `
{
  vec2 tuv = vdTerrainUv(vdW.xz);
  vec3 N = vdDecodeNormal(texture(vdNormalTex, tuv));
  vec2 farXz;
  float farW = vdFarRing(vdW.xz, farXz);
  if (farW > 0.0) {
    // the far ring's heights are not the mirrored ones: derive the normal from them
    float e = vdTerrain.y * 4.0;
    float hl = vdHeightLvl(vdW.xz - vec2(e, 0.0), 2), hr = vdHeightLvl(vdW.xz + vec2(e, 0.0), 2);
    float hd = vdHeightLvl(vdW.xz - vec2(0.0, e), 2), hu = vdHeightLvl(vdW.xz + vec2(0.0, e), 2);
    N = normalize(mix(N, normalize(vec3(hl - hr, 2.0 * e, hd - hu)), min(1.0, farW * 8.0)));
  }
  vec4 ctrl = texture(vdControlTex, tuv);
  vec4 nz = vdNoise(vdW.xz);
  vec4 w4; float snow;
  vdRules(vdW.y, N, ctrl, nz, w4, snow);
  float wts[5] = float[5](w4.x, w4.y, w4.z, w4.w, snow);
  float dist = length(vdW - cameraPosition);
  float slope = 1.0 - N.y;
  vec3 alb = vec3(0.3); float ao = 1.0; vdRough = 0.9; vdNw = N;
  if (vdLook.w > 0.5) vdSplat(dist, N, ctrl, nz, wts, alb, vdRough, vdNw, ao);
  else alb = vec3(0.09, 0.1, 0.06) * w4.x + vec3(0.12, 0.09, 0.06) * w4.y + vec3(0.2) * w4.z + vec3(0.3, 0.27, 0.22) * w4.w + vec3(0.8) * snow;
  float alt = clamp((vdW.y - vdRulesB.x) / vdRulesB.y, 0.0, 1.0);
  float wsum = max(dot(w4, vec4(1.0)) + snow, 1e-3);
  float gw = w4.x / wsum;
  // scree: alpine bare ground below the cliffs reads as grey gravel, not soil
  float scree = (w4.y / wsum) * smoothstep(0.1, 0.55, alt + slope * 0.8 + (nz.y - 0.5) * 0.4);
  if (scree > 0.02 && vdLook.w > 0.5) {
    vec3 gr = textureGrad(vdAlbedoArr, vec3(vdRot(vdW.xz) / (vdScaleA.z * 0.22), 2.0), dFdx(vdW.xz) / (vdScaleA.z * 0.22), dFdy(vdW.xz) / (vdScaleA.z * 0.22)).rgb;
    alb = mix(alb, gr * vec3(1.05, 1.03, 1.0) * (0.8 + 0.4 * nz.w), scree * 0.85);
  }
  // macro variation: brightness drift
  alb *= mix(1.0 - vdLook.z, 1.0 + vdLook.z, nz.z * 0.6 + nz.x * 0.4);
  // ground cover: under and beyond the grass the terrain takes the meadow colour of the blades
  // (same field, same dry patches), dominating with distance so the far field matches
  float dryM;
  vec3 meadow = vdMeadow(vdW.xz, alt, nz, dryM) * vdGrassTint;
  float cover = gw * mix(0.5, 0.92, smoothstep(6.0, 70.0, dist));
  alb = mix(alb, meadow * mix(vec3(0.95), vec3(0.85, 1.0, 0.8), clamp((ctrl.z - 0.5) * 2.0, 0.0, 1.0)), cover);
  // forests beyond the impostor range (and in the far ring): canopy colour from the scattered tree density
  {
    float fd = texture(vdForestTex, tuv).r;
    if (farW > 0.0) fd = mix(fd, texture(vdForestTex, vdTerrainUv(farXz)).r, farW);
    float fk = max(smoothstep(vdForestP.x, vdForestP.y, dist), step(0.001, farW) * step(vdForestP.x, 1e7)) * fd * (1.0 - snow);
    alb = mix(alb, vdForestCol * (0.8 + 0.4 * nz.z), fk);
    vdRough = mix(vdRough, 0.85, fk);
    vdNw = normalize(mix(vdNw, N, fk));
  }
  // erosion channels stay darker and damp
  float damp = clamp(ctrl.x * 1.5 - 0.3, 0.0, 1.0) * (1.0 - snow);
  alb *= 1.0 - damp * 0.35;
  vdRough = mix(vdRough, 0.55, damp * 0.5);
  // shoreline: wet band above the water level, darker silt below it
  // shoreline: wet band above the water level (rising and falling with a slow swash), darker silt below
  float swash = 0.12 * sin(vdTime * 0.7 + dot(vdW.xz, vec2(0.11, 0.07))) * vdWind.z;
  float shore = 1.0 - smoothstep(vdRulesA.x + swash, vdRulesA.x + swash + 0.7 + nz.w * 0.9, vdW.y);
  alb *= mix(1.0, 0.5, shore);
  vdRough = mix(vdRough, 0.18, shore * step(vdRulesA.x - 0.05, vdW.y));
  float cav = mix(1.0, smoothstep(0.85, 0.35, ctrl.w) * 0.55 + 0.45, 0.6);
  diffuseColor.rgb = alb * mix(1.0, ao, 0.7) * cav;
}
`;

export class TerrainMesh {
  static readonly blankForest = (() => { const t = new DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1); t.needsUpdate = true; return t; })();
  readonly mesh: Mesh<InstancedBufferGeometry, MeshStandardMaterial>;
  readonly material: MeshStandardMaterial;
  readonly depthMaterial: MeshDepthMaterial;
  readonly data: TerrainData;
  readonly size: number;
  readonly texel: number;
  readonly leafSize: number;
  readonly levels: number;
  readonly uniforms: Record<string, IUniform>;
  /** quadtree min/max heights per level (level 0 = leaves) */
  private minmax: Float32Array[] = [];
  private nodeAttr: InstancedBufferAttribute;
  private nodes: Float32Array;
  private count = 0;
  private range0 = 0;
  private readonly frustum = new Frustum();
  private readonly box = new Box3();
  private readonly pm = new Matrix4();
  private readonly cam = new Vector3();
  /** stats */
  patches = 0;
  triangles = 0;
  heightTexture: DataTexture;
  normalTexture: DataTexture;
  controlTexture: DataTexture;
  noiseTexture: DataTexture;
  lodScale = 1;
  freeze = false;
  /** draw mirrored terrain around the world bounds (distant horizon) */
  farRing = true;
  private readonly defines: Record<string, string | number> = {};

  constructor(data: TerrainData, private shared: SharedUniforms, private q: QualitySettings) {
    this.data = data;
    const n = data.n;
    this.size = data.size;
    this.texel = data.size / n;
    this.leafSize = q.patch * this.texel;
    this.levels = Math.round(Math.log2(data.size / this.leafSize)) + 1;

    // height mip atlas
    const aw = n + (n >> 1), ah = n;
    const atlas = new Float32Array(aw * ah);
    for (let y = 0; y < n; y++) atlas.set(data.heights.subarray(y * n, y * n + n), y * aw);
    let off = 0;
    for (let k = 1; k <= data.mipCount; k++) {
      const s = n >> k;
      const oy = n - 2 * s;
      for (let y = 0; y < s; y++) atlas.set(data.mips.subarray(off + y * s, off + y * s + s), (oy + y) * aw + n);
      off += s * s;
    }
    this.heightTexture = new DataTexture(atlas, aw, ah, RedFormat, FloatType);
    this.heightTexture.minFilter = this.heightTexture.magFilter = NearestFilter;
    this.heightTexture.generateMipmaps = false;
    this.heightTexture.needsUpdate = true;
    const rgba = (d: Uint8Array, size: number, wrap: Wrapping = ClampToEdgeWrapping) => {
      const t = new DataTexture(d, size, size, RGBAFormat, UnsignedByteType);
      t.wrapS = t.wrapT = wrap;
      t.minFilter = LinearMipmapLinearFilter;
      t.magFilter = LinearFilter;
      t.generateMipmaps = true;
      t.colorSpace = NoColorSpace;
      t.anisotropy = 4;
      t.needsUpdate = true;
      return t;
    };
    this.normalTexture = rgba(data.normal, n, MirroredRepeatWrapping);
    this.controlTexture = rgba(data.control, n, MirroredRepeatWrapping);
    this.noiseTexture = rgba(data.noise, 256, RepeatWrapping);
    const u = shared.u;
    u.vdHeightTex.value = this.heightTexture;
    u.vdNormalTex.value = this.normalTexture;
    u.vdControlTex.value = this.controlTexture;
    u.vdNoiseTex.value = this.noiseTexture;
    (u.vdTerrain.value as Vector4).set(data.size, this.texel, n, data.mipCount);

    this.buildMinMax();

    // patch geometry: (P+1)^2 grid in grid units, alternating diagonals
    const P = q.patch;
    const pos = new Float32Array((P + 1) * (P + 1) * 3);
    for (let z = 0, i = 0; z <= P; z++) for (let x = 0; x <= P; x++, i += 3) { pos[i] = x; pos[i + 2] = z; }
    const idx = new Uint16Array(P * P * 6);
    for (let z = 0, i = 0; z < P; z++) {
      for (let x = 0; x < P; x++, i += 6) {
        const a = z * (P + 1) + x, b = a + 1, c = a + P + 1, d = c + 1;
        if ((x + z) & 1) idx.set([a, c, b, b, c, d], i);
        else idx.set([a, c, d, a, d, b], i);
      }
    }
    const geo = new InstancedBufferGeometry();
    geo.setAttribute('position', new BufferAttribute(pos, 3));
    geo.setIndex(new BufferAttribute(idx, 1));
    this.nodes = new Float32Array(4096 * 4);
    this.nodeAttr = new InstancedBufferAttribute(this.nodes, 4);
    this.nodeAttr.setUsage(DynamicDrawUsage);
    geo.setAttribute('vdNode', this.nodeAttr);
    geo.instanceCount = 0;
    geo.boundingSphere = new Sphere(new Vector3(), data.size * 2);
    geo.boundingBox = new Box3(new Vector3(-data.size, -1e4, -data.size), new Vector3(data.size, 1e4, data.size));

    this.uniforms = {
      vdLod: { value: new Vector4(P, 0.82, 0, 0) },
      vdAlbedoArr: { value: null },
      vdLayerNrmArr: { value: null },
      vdScaleA: { value: new Vector4(3.2, 3.5, 7, 3) },
      vdScaleB: { value: new Vector4(6, 5.3, 25, 140) },
      vdLook: { value: new Vector4(0.9, 1.0, 0.12, 0) },
      vdGrassTint: { value: new Vector3(1, 1, 1) },
      vdForestTex: { value: TerrainMesh.blankForest },
      vdForestP: { value: new Vector4(1e8, 1e9, 0, 0) },
      vdForestCol: { value: new Vector3(0.028, 0.05, 0.026) },
    };

    const vert: Array<[string, string]> = [
      ['#include <beginnormal_vertex>', 'vdCompute();\nvec3 objectNormal = vdNrm;\n#ifdef USE_TANGENT\nvec3 objectTangent = vec3(1.0, 0.0, 0.0);\n#endif'],
      ['#include <begin_vertex>', 'vec3 transformed = vdPos;\nvdW = vdPos;'],
    ];
    const defines = this.defines;
    if (q.triplanar) defines.VD_TRIPLANAR = 1;
    if (q.twoScale) defines.VD_TWO_SCALE = 1;
    this.material = new MeshStandardMaterial({ color: 0xffffff, roughness: 1, metalness: 0 });
    this.material.name = 'verdant:terrain';
    patchMaterial(this.material, shared, {
      key: 'terrain',
      uniforms: this.uniforms,
      defines,
      vertexPars: TERRAIN_VERT_PARS,
      fragmentPars: TERRAIN_FRAG_PARS,
      vertex: vert,
      fragment: [
        ['#include <map_fragment>', '#include <map_fragment>\n' + TERRAIN_FRAG_MAIN],
        ['#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = vdRough;'],
        ['#include <normal_fragment_maps>', 'normal = normalize((viewMatrix * vec4(vdNw, 0.0)).xyz);\n#include <normal_fragment_maps>'],
      ],
      shadow: { pos: 'vdW', normal: 'vdNw', above: '0.0' },
    });
    this.depthMaterial = new MeshDepthMaterial();
    patchMaterial(this.depthMaterial, shared, {
      key: 'terrainDepth',
      uniforms: this.uniforms,
      vertexPars: TERRAIN_VERT_PARS,
      vertex: [['#include <begin_vertex>', 'vdCompute();\nvec3 transformed = vdPos;\nvdW = vdPos;']],
      fragmentPars: 'varying vec3 vdW;',
    });

    this.mesh = new Mesh(geo, this.material);
    this.mesh.name = 'verdant:terrain';
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = false;
    this.mesh.receiveShadow = true;
    this.mesh.customDepthMaterial = this.depthMaterial;
    this.mesh.userData.nextgenDepthMaterial = this.depthMaterial;
    // Lumina: terrain is not voxelised (a displaced instanced patch has no static triangles);
    // its sun shadows come from Verdant's horizon map instead.
    this.mesh.userData.luminaIgnore = true;
    this.mesh.matrixAutoUpdate = false;
  }

  /** Re-read the tier's shader switches (triplanar, two-scale); recompiles when they changed. */
  applyQuality(): void {
    const d = this.defines, q = this.q;
    const want: Record<string, number> = {};
    if (q.triplanar) want.VD_TRIPLANAR = 1;
    if (q.twoScale) want.VD_TWO_SCALE = 1;
    if (JSON.stringify(want) === JSON.stringify(d)) return;
    for (const k of Object.keys(d)) delete d[k];
    Object.assign(d, want);
    this.material.needsUpdate = true;
  }

  setLayers(albedo: DataArrayTexture, normal: DataArrayTexture): void {
    this.uniforms.vdAlbedoArr.value = albedo;
    this.uniforms.vdLayerNrmArr.value = normal;
    (this.uniforms.vdLook.value as Vector4).w = 1;
  }

  static layerTextures(buf: ArrayBuffer, res: number): [DataArrayTexture, DataArrayTexture] {
    const L = 5;
    const px = res * res * 4;
    const mk = (offset: number, srgb: boolean) => {
      const t = new DataArrayTexture(new Uint8Array(buf, offset, px * L), res, res, L);
      t.format = RGBAFormat;
      t.type = UnsignedByteType;
      t.wrapS = t.wrapT = RepeatWrapping;
      t.minFilter = LinearMipmapLinearFilter;
      t.magFilter = LinearFilter;
      t.generateMipmaps = true;
      t.anisotropy = 8;
      t.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
      t.needsUpdate = true;
      return t;
    };
    return [mk(0, true), mk(px * L, false)];
  }

  private buildMinMax(): void {
    const ln = this.data.leafN;
    let cur = this.data.leaf.slice();
    this.minmax = [cur];
    let s = ln;
    while (s > 1) {
      const c = s >> 1;
      const next = new Float32Array(c * c * 2);
      for (let y = 0; y < c; y++) {
        for (let x = 0; x < c; x++) {
          let mn = Infinity, mx = -Infinity;
          for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) {
            const k = ((y * 2 + j) * s + x * 2 + i) * 2;
            mn = Math.min(mn, cur[k]); mx = Math.max(mx, cur[k + 1]);
          }
          next[(y * c + x) * 2] = mn; next[(y * c + x) * 2 + 1] = mx;
        }
      }
      this.minmax.push(next);
      cur = next;
      s = c;
    }
  }

  /** min/max height of the leaf containing (x, z) */
  leafRange(x: number, z: number): [number, number] {
    const ln = this.data.leafN;
    const i = Math.min(ln - 1, Math.max(0, Math.floor((x + this.size / 2) / this.leafSize)));
    const j = Math.min(ln - 1, Math.max(0, Math.floor((z + this.size / 2) / this.leafSize)));
    const m = this.minmax[0];
    return [m[(j * ln + i) * 2], m[(j * ln + i) * 2 + 1]];
  }

  heightAt(x: number, z: number): number {
    const n = this.data.n, h = this.data.heights;
    const u = Math.min(Math.max((x + this.size / 2) / this.texel, 0), n - 1.001);
    const v = Math.min(Math.max((z + this.size / 2) / this.texel, 0), n - 1.001);
    const ix = Math.floor(u), iy = Math.floor(v), fx = u - ix, fy = v - iy;
    const i = iy * n + ix;
    const a = h[i] + (h[i + 1] - h[i]) * fx;
    const b = h[i + n] + (h[i + n + 1] - h[i + n]) * fx;
    return a + (b - a) * fy;
  }

  normalAt(x: number, z: number, out = new Vector3()): Vector3 {
    const e = this.texel;
    const l = this.heightAt(x - e, z), r = this.heightAt(x + e, z);
    const d = this.heightAt(x, z - e), u = this.heightAt(x, z + e);
    return out.set(l - r, 2 * e, d - u).normalize();
  }

  /** CDLOD quadtree selection for `camera`. */
  update(camera: Camera): void {
    if (this.freeze) return;
    camera.updateMatrixWorld();
    this.pm.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.pm);
    this.cam.setFromMatrixPosition(camera.matrixWorld);
    // scale ranges with the vertical field of view so narrow lenses keep detail
    const fov = (camera as PerspectiveCamera).fov ?? 55;
    const fovK = Math.min(2, Math.max(0.5, Math.tan((55 * Math.PI) / 360) / Math.tan((fov * Math.PI) / 360)));
    this.range0 = this.leafSize * this.q.lodRatio * this.lodScale * fovK;
    (this.uniforms.vdLod.value as Vector4).z = this.range0;
    this.count = 0;
    const top = this.levels - 1;
    const rootN = this.data.size / (this.leafSize * 2 ** top);
    const r0 = this.farRing ? -rootN : 0, r1 = this.farRing ? 2 * rootN : rootN;
    for (let j = r0; j < r1; j++) for (let i = r0; i < r1; i++) this.select(top, i, j);
    this.nodeAttr.clearUpdateRanges();
    this.nodeAttr.addUpdateRange(0, this.count * 4);
    this.nodeAttr.needsUpdate = true;
    this.mesh.geometry.instanceCount = this.count;
    this.patches = this.count;
    this.triangles = this.count * this.q.patch * this.q.patch * 2;
  }

  private nodeBox(level: number, i: number, j: number): Box3 {
    const s = this.leafSize * 2 ** level;
    const mm = this.minmax[level];
    const n = this.data.leafN >> level;
    const mi = (v: number) => { const m = ((v % (2 * n)) + 2 * n) % (2 * n); return m >= n ? 2 * n - 1 - m : m; };
    const k = (mi(j) * n + mi(i)) * 2;
    const x0 = -this.size / 2 + i * s, z0 = -this.size / 2 + j * s;
    if (i < 0 || j < 0 || i >= n || j >= n) {
      // far ring: heights blend into a rotated copy (vdFarRing), so use the global range
      const g = this.minmax[this.minmax.length - 1];
      this.box.min.set(x0, g[0], z0);
      this.box.max.set(x0 + s, g[1] * 1.12 + 50, z0 + s);
      return this.box;
    }
    this.box.min.set(x0, mm[k], z0);
    this.box.max.set(x0 + s, mm[k + 1], z0 + s);
    return this.box;
  }

  private inRange(level: number, i: number, j: number, range: number): boolean {
    const b = this.nodeBox(level, i, j);
    return b.distanceToPoint(this.cam) <= range;
  }

  private select(level: number, i: number, j: number): boolean {
    const range = this.range0 * 2 ** level;
    if (!this.inRange(level, i, j, range)) return false;
    const box = this.nodeBox(level, i, j);
    box.min.y -= 1; box.max.y += 1;
    if (!this.frustum.intersectsBox(box)) return true;
    if (level === 0 || !this.inRange(level, i, j, this.range0 * 2 ** (level - 1))) {
      this.add(level, i, j);
      return true;
    }
    for (let c = 0; c < 4; c++) {
      const ci = i * 2 + (c & 1), cj = j * 2 + (c >> 1);
      if (!this.select(level - 1, ci, cj)) {
        const b = this.nodeBox(level - 1, ci, cj);
        b.min.y -= 1; b.max.y += 1;
        if (this.frustum.intersectsBox(b)) this.add(level - 1, ci, cj);
      }
    }
    return true;
  }

  private add(level: number, i: number, j: number): void {
    if (this.count * 4 >= this.nodes.length) return;
    const s = this.leafSize * 2 ** level;
    const o = this.count * 4;
    this.nodes[o] = -this.size / 2 + i * s;
    this.nodes[o + 1] = -this.size / 2 + j * s;
    this.nodes[o + 2] = s;
    this.nodes[o + 3] = level;
    this.count++;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    this.material.dispose();
    this.depthMaterial.dispose();
    this.heightTexture.dispose();
    this.normalTexture.dispose();
    this.controlTexture.dispose();
    this.noiseTexture.dispose();
  }
}
