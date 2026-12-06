/**
 * Opaque lake surface at `waterLevel`: glossy, wind-driven ripple normals, and a colour that
 * reads the terrain height under each pixel (shallow sandy shelf -> deep water), so shores look
 * right without refraction or a depth copy. Being opaque, it writes the G-buffer, so Lumina's
 * reflections and Atmos' environment probe both work on it.
 */
import { Mesh, MeshStandardMaterial, PlaneGeometry, Vector4, type IUniform } from 'three';
import { patchMaterial, type SharedUniforms } from './shared';

const WATER_FRAG_PARS = /* glsl */ `
varying vec3 vdWp;
uniform vec4 vdWater;     // level, ripple strength, clarity (m), 0
uniform vec3 vdWaterDeep;
uniform vec3 vdWaterShallow;
vec3 vdWN;
vec2 vdWave(vec2 p, vec2 dir, float k, float sp, float a) {
  float ph = dot(p, dir) * k - vdTime * sp;
  return dir * cos(ph) * a * k;
}
`;

export class Water {
  readonly mesh: Mesh<PlaneGeometry, MeshStandardMaterial>;
  readonly uniforms: Record<string, IUniform>;

  constructor(shared: SharedUniforms, size: number, level: number) {
    const geo = new PlaneGeometry(size, size, 8, 8);
    geo.rotateX(-Math.PI / 2);
    this.uniforms = {
      vdWater: { value: new Vector4(level, 1, 3.5, 0) },
      vdWaterDeep: { value: { x: 0.004, y: 0.018, z: 0.022 } },
      vdWaterShallow: { value: { x: 0.05, y: 0.065, z: 0.045 } },
    };
    const mat = new MeshStandardMaterial({ color: 0xffffff, roughness: 0.035, metalness: 0 });
    mat.name = 'verdant:water';
    mat.userData.atmosNoWet = true;
    patchMaterial(mat, shared, {
      key: 'water',
      uniforms: this.uniforms,
      vertexPars: 'varying vec3 vdWp;',
      vertex: [['#include <project_vertex>', '#include <project_vertex>\nvdWp = (modelMatrix * vec4(transformed, 1.0)).xyz;']],
      fragmentPars: WATER_FRAG_PARS,
      fragment: [
        ['#include <map_fragment>', `#include <map_fragment>
  {
    float depth = max(vdWater.x - vdHeight(vdWp.xz), 0.0);
    float k = 1.0 - exp(-depth / vdWater.z);
    vec3 shallow = vdWaterShallow;
    diffuseColor.rgb = mix(shallow, vdWaterDeep, k);
    vec2 wd = normalize(vdWind.xy + 1e-4);
    vec2 wp = vdWp.xz;
    float amp = (0.004 + 0.02 * vdWind.z) * vdWater.y;
    vec2 s = vdWave(wp, wd, 0.9, 1.7, amp) + vdWave(wp, normalize(wd + vec2(0.6, -0.4)), 1.7, 2.6, amp * 0.6)
           + vdWave(wp, normalize(wd + vec2(-0.7, 0.5)), 3.1, 3.4, amp * 0.35) + vdWave(wp, vec2(0.8, 0.6), 6.3, 5.1, amp * 0.15);
    vec4 gust = textureLod(vdNoiseTex, (wp - vdWind.xy * vdTime * 4.0) / (vdRulesB.z * 0.08), 0.0);
    s *= 0.4 + 1.2 * gust.a;
    float dist = length(vdWp - cameraPosition);
    s *= 1.0 / (1.0 + dist * 0.004);
    vdWN = normalize(vec3(-s.x, 1.0, -s.y));
  }`],
        ['#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(0.25, 0.035, smoothstep(0.0, 0.25, max(vdWater.x - vdHeight(vdWp.xz), 0.0)));'],
        ['#include <normal_fragment_maps>', 'normal = normalize((viewMatrix * vec4(vdWN, 0.0)).xyz);\n#include <normal_fragment_maps>'],
      ],
      shadow: { pos: 'vdWp', normal: 'vdWN', above: 'max(vdWater.x - vdHeight(vdWp.xz), 0.0)' },
    });
    this.mesh = new Mesh(geo, mat);
    this.mesh.name = 'verdant:water';
    this.mesh.position.y = level;
    this.mesh.receiveShadow = true;
    this.mesh.userData.luminaIgnore = true;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
  }
}
