/**
 * Hero shaders: upgrade an existing material (e.g. from a GLB) to a MeshPhysicalMaterial with a
 * small procedural patch. Object-space, so details stay locked to a moving car.
 *   carPaint  base coat + metallic flakes (stable, object-space cells; fade to a roughness
 *             increase once a flake is sub-pixel) + orange peel on the clearcoat normal
 *   glass     tint, fresnel-driven opacity, rain beads that appear with ptRain / ptWet and
 *             run down vertical panes
 *   rubber    near-black, rough, fine moulding grain
 *   chrome / brushed / trim / neon (emissive tube falloff: hot core, coloured rim)
 */
import { Color, DoubleSide, MeshPhysicalMaterial } from 'three';
import type { IUniform, Material, MeshStandardMaterial } from 'three';
import { GLOBAL_PARS } from './glsl';

export type HeroKind = 'carPaint' | 'glass' | 'rubber' | 'chrome' | 'brushed' | 'trim' | 'neon';

export interface HeroOptions {
  color?: string | Color;
  /** carPaint: flake density/intensity 0..1 */
  flakes?: number;
  /** carPaint: orange peel strength 0..1 */
  orangePeel?: number;
  /** glass tint opacity 0..1 */
  opacity?: number;
  /** neon intensity */
  intensity?: number;
}

const VS_PARS = /* glsl */ `
varying vec3 vHpObj;
varying vec3 vHpWPos;
`;
const VS_MAIN = /* glsl */ `
  vHpObj = transformed;
  vHpWPos = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;
`;

function fsPars(id: number): string {
  return /* glsl */ `
#define HP_KIND ${id}
${GLOBAL_PARS}
varying vec3 vHpObj;
varying vec3 vHpWPos;
uniform vec4 hpP;
vec3 hpHash3( vec3 p ) {
  uvec3 q = uvec3( ivec3( floor( p ) ) + 32768 ) * uvec3( 1597334673u, 3812015801u, 2798796415u );
  uint n = ( q.x ^ q.y ^ q.z ) * 1597334673u;
  return vec3( uvec3( n, n * 16807u, n * 48271u ) >> 8u ) * ( 1.0 / 16777216.0 );
}
`;
}

// Inserted right before clearcoat_normal_fragment_begin (after normal maps & Atmos wetness).
const FS_NORMAL = /* glsl */ `
{
  vec3 dpx = dFdx( vHpObj ), dpy = dFdy( vHpObj );
  float foot = max( length( dpx ), length( dpy ) );
#if HP_KIND == 0
  // metallic flakes: 3D cells of ~0.25 mm (hpP.y = cell size in object units)
  float cs = hpP.y;
  vec3 h = hpHash3( vHpObj / cs );
  float vis = 1.0 - smoothstep( 0.6, 2.5, foot / cs );      // flake resolvable?
  vec3 tilt = ( h - 0.5 ) * 0.9 * hpP.x;
  normal = normalize( normal + tilt * vis * step( 0.55, h.x + h.y * 0.4 ) );
  roughnessFactor = mix( roughnessFactor + 0.08 * hpP.x, roughnessFactor * 0.6, vis );
  // sparkle colour shift
  diffuseColor.rgb *= 1.0 + ( h.z - 0.5 ) * 0.25 * hpP.x * vis;
#elif HP_KIND == 1
  // rain beads: static beads (cellular) + running drops on steep panes
  float rain = max( ptRain, ptWet * 0.6 );
  if ( rain > 0.01 ) {
    vec3 an = abs( normalize( cross( dpx, dpy ) ) );
    vec2 q = an.x > an.y && an.x > an.z ? vHpObj.zy : an.y > an.z ? vHpObj.xz : vHpObj.xy;
    vec2 g = q * 70.0;
    vec2 c = floor( g ), f = fract( g );
    vec3 r = hpHash3( vec3( c, 7.0 ) );
    vec2 d = f - ( 0.25 + 0.5 * r.xy );
    float rad = 0.12 + 0.28 * r.z;
    float bead = step( r.z, rain * 0.9 ) * smoothstep( rad, rad * 0.7, length( d ) );
    // running drops: columns, drop position slides down with time
    float col = floor( q.x * 25.0 );
    vec3 rc = hpHash3( vec3( col, 3.0, 1.0 ) );
    float yy = fract( q.y * 1.2 + ptTime * ( 0.15 + 0.3 * rc.x ) + rc.y );
    float run = step( rc.z, rain * 0.5 ) * smoothstep( 0.05, 0.0, abs( fract( q.x * 25.0 ) - 0.5 ) - 0.08 ) * smoothstep( 0.0, 0.03, yy ) * smoothstep( 0.12, 0.05, yy );
    float trail = step( rc.z, rain * 0.5 ) * smoothstep( 0.06, 0.0, abs( fract( q.x * 25.0 ) - 0.5 ) - 0.03 ) * smoothstep( 0.05, 0.6, yy ) * 0.4;
    vec2 nd = bead * d / max( rad, 1e-3 ) * 2.0 + vec2( 0.0, run );
    normal = normalize( normal + vec3( nd, 0.0 ) * 0.8 );
    diffuseColor.a = min( 1.0, diffuseColor.a + ( bead + run ) * 0.35 + trail * 0.15 );
    roughnessFactor = min( roughnessFactor, 0.05 );
  }
#elif HP_KIND == 2
  float g = texture( ptNoise, vHpObj * 9.0 ).b;
  roughnessFactor = clamp( roughnessFactor + ( g - 0.5 ) * 0.12, 0.0, 1.0 );
  normal = normalize( normal + ( texture( ptNoise, vHpObj * 23.0 ).rgb - 0.5 ) * 0.06 );
#elif HP_KIND == 4
  // brushed: streaks along object X
  float st = texture( ptNoise, vec3( vHpObj.x * 0.8, vHpObj.y * 60.0, vHpObj.z * 60.0 ) ).b;
  roughnessFactor = clamp( roughnessFactor + ( st - 0.5 ) * 0.25, 0.05, 1.0 );
  diffuseColor.rgb *= 0.92 + st * 0.16;
#elif HP_KIND == 6
  // neon tube: hot white core facing the viewer, saturated rim
  float ndv = abs( dot( normalize( normal ), normalize( vViewPosition ) ) );
  totalEmissiveRadiance *= mix( 0.35, 1.0, pow( ndv, 0.6 ) );
  totalEmissiveRadiance = mix( totalEmissiveRadiance, vec3( max( max( totalEmissiveRadiance.r, totalEmissiveRadiance.g ), totalEmissiveRadiance.b ) ), pow( ndv, 6.0 ) * 0.6 );
#endif
}
`;

const FS_CLEARCOAT = /* glsl */ `
#if HP_KIND == 0 && defined( USE_CLEARCOAT )
  {
    vec3 op = texture( ptNoise, vHpObj * hpP.w ).rgb - 0.5;
    clearcoatNormal = normalize( clearcoatNormal + op * hpP.z );
  }
#endif
`;

const FS_GLASS_FRESNEL = /* glsl */ `
#if HP_KIND == 1
  {
    float ndv = abs( dot( normalize( normal ), normalize( vViewPosition ) ) );
    diffuseColor.a = mix( diffuseColor.a, 1.0, pow( 1.0 - ndv, 4.0 ) * 0.85 );
  }
#endif
`;

const KIND_ID: Record<HeroKind, number> = { carPaint: 0, glass: 1, rubber: 2, chrome: 3, brushed: 4, trim: 5, neon: 6 };

export function patchHero(src: Material, kind: HeroKind, o: HeroOptions, globals: Record<string, IUniform>): MeshPhysicalMaterial {
  const s = src as MeshStandardMaterial;
  const m = new MeshPhysicalMaterial();
  m.name = src.name;
  const base = o.color !== undefined ? new Color(o.color) : s.color ? s.color.clone() : new Color(0.5, 0.5, 0.5);
  m.color.copy(base);
  const hpP = { value: { x: o.flakes ?? 0.7, y: 0.0006, z: (o.orangePeel ?? 0.5) * 0.06, w: 260 } };
  switch (kind) {
    case 'carPaint':
      m.metalness = 0.55; m.roughness = 0.32; m.clearcoat = 1; m.clearcoatRoughness = 0.03;
      break;
    case 'glass':
      m.color.copy(o.color !== undefined ? new Color(o.color) : new Color(0.06, 0.08, 0.08));
      m.metalness = 0; m.roughness = 0.02; m.transparent = true; m.opacity = o.opacity ?? 0.45;
      m.side = DoubleSide; m.depthWrite = false; m.envMapIntensity = 1.4;
      break;
    case 'rubber':
      if (o.color === undefined) m.color.setRGB(0.028, 0.028, 0.03);
      m.metalness = 0; m.roughness = 0.86;
      break;
    case 'chrome':
      if (o.color === undefined) m.color.setRGB(0.92, 0.92, 0.94);
      m.metalness = 1; m.roughness = 0.06;
      break;
    case 'brushed':
      if (o.color === undefined) m.color.setRGB(0.75, 0.75, 0.77);
      m.metalness = 1; m.roughness = 0.3;
      break;
    case 'trim':
      if (o.color === undefined) m.color.setRGB(0.03, 0.03, 0.032);
      m.metalness = 0; m.roughness = 0.55; m.clearcoat = 0.3; m.clearcoatRoughness = 0.4;
      break;
    case 'neon':
      m.color.setRGB(0.02, 0.02, 0.02);
      m.emissive.copy(base);
      m.emissiveIntensity = o.intensity ?? 6;
      m.roughness = 0.2;
      break;
  }
  const id = KIND_ID[kind];
  m.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, globals, { hpP });
    shader.vertexShader = shader.vertexShader
      .replace('void main() {', VS_PARS + 'void main() {')
      .replace('#include <project_vertex>', '#include <project_vertex>\n' + VS_MAIN);
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', fsPars(id) + 'void main() {')
      .replace('#include <clearcoat_normal_fragment_begin>', FS_NORMAL + '\n#include <clearcoat_normal_fragment_begin>\n' + FS_CLEARCOAT)
      .replace('#include <lights_physical_fragment>', FS_GLASS_FRESNEL + '\n#include <lights_physical_fragment>');
  };
  m.customProgramCacheKey = () => `patinaHero${id}`;
  return m;
}
