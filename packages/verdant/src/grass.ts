/**
 * GPU grass. The CPU only picks visible 4 m tiles around the camera (three tile geometries with
 * 1, 1/4 and 1/16 of the blades and fewer segments); every blade is placed, grown, bent by wind
 * and coloured in the vertex shader from the terrain textures and the shared material rules.
 * Blade positions are a low-discrepancy (R2) sequence, so each coarser tile is a prefix of the
 * finer one and distance thinning is a smooth per-blade rank cut with width compensation.
 */
import {
  Box3,
  BufferAttribute,
  Color,
  DoubleSide,
  DynamicDrawUsage,
  Frustum,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Matrix4,
  Mesh,
  MeshDepthMaterial,
  MeshStandardMaterial,
  Sphere,
  Vector3,
  Vector4,
  type Camera,
  type IUniform,
} from 'three';
import { patchMaterial, type QualitySettings, type SharedUniforms } from './shared';
import type { TerrainMesh } from './terrain';

const GRASS_VERT_PARS = /* glsl */ `
attribute vec4 vdTile;     // x0, z0, seed, 0
attribute vec4 vdBlade;    // side, rank, rand1, rand2
uniform vec4 vdGrassA;     // tile size, falloff (1/m), height (m), width (m)
uniform vec4 vdGrassB;     // radius, flower amount, stiffness, density threshold
uniform vec3 vdGrassCol;   // base colour (linear)
uniform vec3 vdGrassDry;   // dry tip colour (linear)
varying vec3 vdCol;
varying vec3 vdWp;
varying vec3 vdNt;
varying float vdAbove;
varying float vdT;
vec3 vdPos; vec3 vdNrm;

vec3 vdFlower(float h) {
  if (h < 0.3) return vec3(0.85, 0.82, 0.7);
  if (h < 0.55) return vec3(0.75, 0.55, 0.05);
  if (h < 0.75) return vec3(0.35, 0.12, 0.5);
  if (h < 0.9) return vec3(0.12, 0.2, 0.65);
  return vec3(0.7, 0.12, 0.08);
}

void vdCompute() {
  vec2 local = position.xz;
  float seed = vdTile.z;
  int sym = int(seed * 8.0);
  if ((sym & 1) == 1) local.x = 1.0 - local.x;
  if ((sym & 2) == 2) local.y = 1.0 - local.y;
  if ((sym & 4) == 4) local = local.yx;
  vec2 xz = vdTile.xy + local * vdGrassA.x;
  float hg = vdHeight(xz);
  vec3 base = vec3(xz.x, hg, xz.y);
  vec3 toCam = cameraPosition - base;
  float d = length(toCam);
  float keep = exp(-d * vdGrassA.y);
  float rank = vdBlade.y;
  float vis = clamp((keep - rank) / (0.2 * keep + 0.005), 0.0, 1.0);
  vis *= 1.0 - smoothstep(vdGrassB.x * 0.8, vdGrassB.x, d);
  vec2 tuv = vdTerrainUv(xz);
  vec3 N = vdDecodeNormal(textureLod(vdNormalTex, tuv, 0.0));
  vec4 ctrl = textureLod(vdControlTex, tuv, 0.0);
  vec4 nz = textureLod(vdNoiseTex, xz / vdRulesB.z, 0.0);
  vec4 w; float snow;
  vdRules(hg, N.y, ctrl, nz, w, snow);
  float gw = w.x + w.y * 0.25;
  float dens = smoothstep(vdGrassB.w, vdGrassB.w + 0.35, gw);
  float r1 = fract(vdBlade.z + seed * 7.13), r2 = fract(vdBlade.w + seed * 3.71);
  float alt = clamp((hg - vdRulesB.x) / vdRulesB.y, 0.0, 1.0);
  float patchH = mix(0.55, 1.45, smoothstep(0.25, 0.75, nz.g)) * mix(1.0, 0.6, alt) * (0.35 + 0.65 * dens);
  float flower = step(r2, vdGrassB.y * smoothstep(0.45, 0.8, nz.a) * dens * (1.0 - alt * 0.5));
  float height = vdGrassA.z * (0.6 + 0.8 * r1 * r1) * patchH * mix(1.0, 0.75, flower);
  float width = vdGrassA.w * (0.7 + 0.6 * r2) / sqrt(max(keep, 0.015));
  float on = vis * step(0.02, dens);
  height *= mix(0.25, 1.0, vis) * on;
  width *= on;
  float a = r1 * 6.2832 + seed * 12.1;
  vec2 dir = vec2(cos(a), sin(a));
  // widen blades seen edge-on (they would vanish otherwise)
  vec2 vxz = normalize(toCam.xz + 1e-4);
  float edge = 1.0 - abs(dot(dir, vxz));
  width *= 1.0 + 0.6 * edge * smoothstep(2.0, 8.0, d);
  float t = position.y;
  vec2 lean = vec2(cos(a * 1.7 + 1.0), sin(a * 1.7 + 1.0)) * (0.15 + 0.45 * r2) * (1.0 - flower * 0.6);
  vec2 wind = vdWindAt(xz, r1) * (1.0 - vdGrassB.z) * 1.4;
  vec2 bend = lean + wind;
  float bl = length(bend);
  bend /= max(1.0, bl * 0.9);
  vec2 disp = bend * height * t * t;
  float y = t * height * (1.0 - 0.3 * min(dot(bend, bend), 1.0));
  float prof = flower > 0.5 ? (t > 0.82 ? 3.2 * (1.0 - abs(t - 0.91) * 9.0) : 0.35) : pow(1.0 - t, 0.75);
  vec3 side = vec3(-dir.y, 0.0, dir.x);
  vdPos = base + vec3(disp.x, y, disp.y) + side * vdBlade.x * width * max(prof, 0.0);
  vec3 bn = normalize(vec3(dir.x, 0.0, dir.y) + side * vdBlade.x * 0.6 - vec3(bend.x, 0.0, bend.y) * t * 0.5);
  vdNrm = normalize(mix(bn, N, 0.55 - 0.25 * t));
  // colour: dark base, sunlit tip, per-blade hue, drier with altitude and on dry patches
  vec3 c = vdGrassCol * mix(0.75, 1.25, r2) * mix(vec3(1.0), vec3(1.25, 1.05, 0.65), alt * 0.8 + (nz.z - 0.5) * 0.6);
  c = mix(c, vdGrassDry, smoothstep(0.5, 1.0, t) * (0.1 + 0.6 * smoothstep(0.55, 0.95, r1 * 0.5 + nz.x * 0.5 + alt * 0.3)));
  c *= mix(0.32, 1.0, smoothstep(0.0, 0.6, t));
  if (flower > 0.5 && t > 0.8) c = vdFlower(fract(r1 * 3.7 + floor(nz.a * 5.0) * 0.21));
  vdCol = c;
  vdWp = vdPos;
  vdNt = N;
  vdAbove = vdPos.y - hg;
  vdT = t;
}
`;

const GRASS_FRAG_PARS = /* glsl */ `
varying vec3 vdCol;
varying vec3 vdWp;
varying vec3 vdNt;
varying float vdAbove;
varying float vdT;
uniform vec4 vdGrassC;   // translucency, 0, 0, 0
`;

/** R2 low-discrepancy sequence: every prefix is evenly spread. */
function r2(i: number): [number, number] {
  const a1 = 0.7548776662466927, a2 = 0.5698402909980532;
  return [(0.5 + a1 * i) % 1, (0.5 + a2 * i) % 1];
}

function bladeGeometry(blades: number, segments: number, total: number): InstancedBufferGeometry {
  const vpb = segments * 2 + 1;
  const pos = new Float32Array(blades * vpb * 3);
  const blade = new Float32Array(blades * vpb * 4);
  const idx: number[] = [];
  let h = 0x9e3779b9;
  const rnd = () => { h ^= h << 13; h ^= h >>> 17; h ^= h << 5; return (h >>> 0) / 4294967296; };
  for (let b = 0; b < blades; b++) {
    const [u, v] = r2(b);
    const ra = rnd(), rb = rnd();
    const rank = (b + 0.5) / total;
    const o = b * vpb;
    for (let s = 0; s <= segments; s++) {
      const t = s / segments;
      const n = s === segments ? 1 : 2;
      for (let k = 0; k < n; k++) {
        const vi = o + (s === segments ? segments * 2 : s * 2 + k);
        pos.set([u, t, v], vi * 3);
        blade.set([n === 1 ? 0 : k === 0 ? -1 : 1, rank, ra, rb], vi * 4);
      }
    }
    for (let s = 0; s < segments; s++) {
      const a = o + s * 2, bb = a + 1, c = a + 2, d = a + 3;
      if (s === segments - 1) idx.push(a, bb, o + segments * 2);
      else idx.push(a, bb, c, bb, d, c);
    }
  }
  const g = new InstancedBufferGeometry();
  g.setAttribute('position', new BufferAttribute(pos, 3));
  g.setAttribute('vdBlade', new BufferAttribute(blade, 4));
  g.setIndex(idx.length > 65535 ? new BufferAttribute(new Uint32Array(idx), 1) : new BufferAttribute(new Uint32Array(idx), 1));
  g.boundingSphere = new Sphere(new Vector3(), 1e5);
  return g;
}

export interface GrassSettings {
  enabled: boolean;
  /** multiplies the quality tier's near density (blades/m²) */
  density: number;
  /** metres */
  radius: number;
  height: number;
  width: number;
  /** 0..1 fraction of blades that flower (in flower patches) */
  flowers: number;
  /** 0..1, 1 = ignores wind */
  stiffness: number;
  /** back-lit translucency strength */
  translucency: number;
  color: Color;
  dryColor: Color;
}

export class Grass {
  readonly meshes: Mesh<InstancedBufferGeometry, MeshStandardMaterial>[] = [];
  readonly material: MeshStandardMaterial;
  readonly depthMaterial: MeshDepthMaterial;
  readonly settings: GrassSettings;
  readonly uniforms: Record<string, IUniform>;
  private tiles: Float32Array[] = [];
  private attrs: InstancedBufferAttribute[] = [];
  private readonly tileSize = 4;
  private readonly bladesPerTile: number;
  private readonly frustum = new Frustum();
  private readonly pm = new Matrix4();
  private readonly box = new Box3();
  private readonly cam = new Vector3();
  /** stats */
  blades = 0;
  tilesDrawn = 0;
  radiusScale = 1;

  constructor(private shared: SharedUniforms, private q: QualitySettings, private terrain: TerrainMesh) {
    this.settings = {
      enabled: true, density: 1, radius: q.grassRadius, height: 0.38, width: 0.022, flowers: 0.06, stiffness: 0.2, translucency: 1,
      color: new Color(0.06, 0.1, 0.025), dryColor: new Color(0.2, 0.17, 0.07),
    };
    this.bladesPerTile = Math.round(q.grassDensity * this.tileSize * this.tileSize / 16) * 16;
    this.uniforms = {
      vdGrassA: { value: new Vector4() },
      vdGrassB: { value: new Vector4() },
      vdGrassC: { value: new Vector4() },
      vdGrassCol: { value: this.settings.color },
      vdGrassDry: { value: this.settings.dryColor },
    };
    this.material = new MeshStandardMaterial({ color: 0xffffff, roughness: 0.62, metalness: 0, side: DoubleSide });
    this.material.name = 'verdant:grass';
    const vertex: Array<[string, string]> = [
      ['#include <beginnormal_vertex>', 'vdCompute();\nvec3 objectNormal = vdNrm;'],
      ['#include <begin_vertex>', 'vec3 transformed = vdPos;'],
    ];
    patchMaterial(this.material, shared, {
      key: 'grass',
      uniforms: this.uniforms,
      vertexPars: GRASS_VERT_PARS,
      fragmentPars: GRASS_FRAG_PARS,
      vertex,
      fragment: [
        ['#include <map_fragment>', '#include <map_fragment>\ndiffuseColor.rgb = vdCol;'],
        ['#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(0.9, 0.72, vdT);'],
        ['#include <lights_fragment_end>', `
  {
    // thin-leaf transmission: back-lit blades glow (sun visibility applies)
    vec3 Vw = normalize(vdWp - cameraPosition);
    float back = pow(clamp(dot(Vw, vdSunDir), 0.0, 1.0), 4.0) * 1.6 + 0.12;
    totalEmissiveRadiance += vdSunColor * vdSunVis * diffuseColor.rgb * back * vdT * vdGrassC.x * step(0.0, vdSunDir.y) * 0.3183;
  }
#include <lights_fragment_end>`],
      ],
      shadow: { pos: 'vdWp', normal: 'vdNt', above: 'vdAbove' },
    });
    this.depthMaterial = new MeshDepthMaterial({ side: DoubleSide });
    patchMaterial(this.depthMaterial, shared, {
      key: 'grassDepth',
      uniforms: this.uniforms,
      vertexPars: GRASS_VERT_PARS,
      vertex: [['#include <begin_vertex>', 'vdCompute();\nvec3 transformed = vdPos;']],
    });

    const lods: Array<[number, number]> = [
      [this.bladesPerTile, q.grassSegments],
      [this.bladesPerTile / 4, Math.max(1, Math.ceil(q.grassSegments / 2))],
      [this.bladesPerTile / 16, 1],
    ];
    const maxTiles = 2048;
    for (const [blades, segs] of lods) {
      const g = bladeGeometry(Math.max(1, Math.round(blades)), segs, this.bladesPerTile);
      const arr = new Float32Array(maxTiles * 4);
      const attr = new InstancedBufferAttribute(arr, 4);
      attr.setUsage(DynamicDrawUsage);
      g.setAttribute('vdTile', attr);
      g.instanceCount = 0;
      const m = new Mesh(g, this.material);
      m.name = 'verdant:grass';
      m.frustumCulled = false;
      m.castShadow = false;
      m.receiveShadow = true;
      m.customDepthMaterial = this.depthMaterial;
      m.userData.nextgenDepthMaterial = this.depthMaterial;
      m.userData.luminaIgnore = true;
      m.matrixAutoUpdate = false;
      this.meshes.push(m);
      this.tiles.push(arr);
      this.attrs.push(attr);
    }
  }

  update(camera: Camera): void {
    const s = this.settings;
    for (const m of this.meshes) m.visible = s.enabled;
    if (!s.enabled) { this.blades = 0; return; }
    const radius = Math.max(4, s.radius * this.radiusScale);
    // falloff so that the 1/4 and 1/16 tiles start at 0.3 R and 0.6 R
    const k = Math.log(4) / (0.3 * radius);
    const near = this.q.grassDensity * s.density;
    (this.uniforms.vdGrassA.value as Vector4).set(this.tileSize, k, s.height, s.width * Math.sqrt(this.q.grassDensity / Math.max(near, 1)));
    (this.uniforms.vdGrassB.value as Vector4).set(radius, s.flowers, s.stiffness, 0.3);
    (this.uniforms.vdGrassC.value as Vector4).set(s.translucency, 0, 0, 0);
    camera.updateMatrixWorld();
    this.pm.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.pm);
    this.cam.setFromMatrixPosition(camera.matrixWorld);
    const T = this.tileSize;
    const camH = this.cam.y - this.terrain.heightAt(this.cam.x, this.cam.z);
    const counts = [0, 0, 0];
    if (camH < radius) {
      const r = Math.sqrt(radius * radius - Math.max(0, camH) * Math.max(0, camH));
      const i0 = Math.floor((this.cam.x - r) / T), i1 = Math.floor((this.cam.x + r) / T);
      const j0 = Math.floor((this.cam.z - r) / T), j1 = Math.floor((this.cam.z + r) / T);
      const half = this.terrain.size / 2;
      for (let j = j0; j <= j1; j++) {
        for (let i = i0; i <= i1; i++) {
          const x0 = i * T, z0 = j * T;
          if (x0 < -half || z0 < -half || x0 + T > half || z0 + T > half) continue;
          const cx = x0 + T / 2 - this.cam.x, cz = z0 + T / 2 - this.cam.z;
          const dxz = Math.max(0, Math.sqrt(cx * cx + cz * cz) - T * 0.7072);
          const [mn, mx] = this.terrain.leafRange(x0 + T / 2, z0 + T / 2);
          const dy = Math.max(0, this.cam.y - mx - 1, mn - this.cam.y);
          const dist = Math.sqrt(dxz * dxz + dy * dy);
          if (dist > radius) continue;
          this.box.min.set(x0, mn - 0.5, z0);
          this.box.max.set(x0 + T, mx + 1.5, z0 + T);
          if (!this.frustum.intersectsBox(this.box)) continue;
          const lod = dist < 0.3 * radius ? 0 : dist < 0.6 * radius ? 1 : 2;
          const c = counts[lod]++;
          const arr = this.tiles[lod];
          if (c * 4 >= arr.length) { counts[lod]--; continue; }
          let hsh = (Math.imul(i, 73856093) ^ Math.imul(j, 19349663)) >>> 0;
          hsh = Math.imul(hsh ^ (hsh >>> 13), 0x5bd1e995) >>> 0;
          arr[c * 4] = x0; arr[c * 4 + 1] = z0; arr[c * 4 + 2] = ((hsh >>> 8) & 0xffff) / 65536; arr[c * 4 + 3] = 0;
        }
      }
    }
    let blades = 0;
    for (let l = 0; l < 3; l++) {
      const a = this.attrs[l];
      a.clearUpdateRanges();
      a.addUpdateRange(0, counts[l] * 4);
      a.needsUpdate = true;
      this.meshes[l].geometry.instanceCount = counts[l];
      this.meshes[l].visible = counts[l] > 0;
      blades += counts[l] * this.bladesPerTile / (l === 0 ? 1 : l === 1 ? 4 : 16);
    }
    this.blades = Math.round(blades);
    this.tilesDrawn = counts[0] + counts[1] + counts[2];
  }

  dispose(): void {
    for (const m of this.meshes) m.geometry.dispose();
    this.material.dispose();
    this.depthMaterial.dispose();
  }
}
