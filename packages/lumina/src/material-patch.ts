/**
 * Patches built-in three materials so the main forward pass
 *   1. multiplies the key light (directional / sun light whose direction matches Lumina's sun)
 *      by Lumina's screen-space shadow mask, sampled at gl_FragCoord;
 *   2. scales three's own ambient / hemisphere / light-probe / env irradiance by
 *      `luminaAmbient` and env specular by `luminaSpec` (0 when Lumina supplies those terms,
 *      so nothing is counted twice; 1 when the corresponding Lumina feature is off);
 *   3. writes a clearcoat-aware roughness into the core G-buffer (car paint!);
 *   4. evaluates Lumina's local lights *forward* (unshadowed, same BRDF / area-light code as the
 *      deferred path) where the deferred result cannot reach: transparent materials always, and
 *      opaque materials while rendering from a camera other than the main one (environment-probe
 *      captures), so probes see lamp-lit surfaces even though the lamps left three's light list.
 *
 * Chains with any existing onBeforeCompile (core G-buffer patch, Atmos wetness, user hooks)
 * and extends customProgramCacheKey. Idempotent.
 */
import { ShaderChunk, Texture, Vector2, Vector3 } from 'three';
import type { IUniform, Material } from 'three';
import { LIGHT_EVAL_CHUNK, LIGHT_TEXELS, MAX_LIGHTS } from './lights-glsl';

export interface LuminaMaterialUniforms {
  luminaMask: IUniform<Texture | null>;
  luminaMaskInvRes: IUniform<Vector2>;
  luminaSunView: IUniform<Vector3>;
  luminaMaskOn: IUniform<number>;
  luminaAmbient: IUniform<number>;
  luminaSpec: IUniform<number>;
  luminaLights: IUniform<Texture | null>;
  luminaLightCount: IUniform<number>;
  luminaLTC1: IUniform<Texture | null>;
  luminaLTC2: IUniform<Texture | null>;
  luminaLightIntensity: IUniform<number>;
  /** forward local lights on opaque materials (1 only in non-main renders) */
  luminaFwdOpaque: IUniform<number>;
  /** forward local lights on transparent materials */
  luminaFwdTransparent: IUniform<number>;
}

export function createMaterialUniforms(): LuminaMaterialUniforms {
  return {
    luminaMask: { value: null },
    luminaMaskInvRes: { value: new Vector2(1, 1) },
    luminaSunView: { value: new Vector3(0, 1, 0) },
    luminaMaskOn: { value: 0 },
    luminaAmbient: { value: 1 },
    luminaSpec: { value: 1 },
    luminaLights: { value: null },
    luminaLightCount: { value: 0 },
    luminaLTC1: { value: null },
    luminaLTC2: { value: null },
    luminaLightIntensity: { value: 1 },
    luminaFwdOpaque: { value: 0 },
    luminaFwdTransparent: { value: 0 },
  };
}

const DECL = /* glsl */ `
uniform sampler2D luminaMask;
uniform vec2 luminaMaskInvRes;
uniform vec3 luminaSunView;
uniform float luminaMaskOn;
uniform float luminaAmbient;
uniform float luminaSpec;
float luminaSunMask( const in vec3 dir ) {
  if ( luminaMaskOn < 0.5 || dot( dir, luminaSunView ) < 0.9995 ) return 1.0;
  return texture( luminaMask, gl_FragCoord.xy * luminaMaskInvRes ).r;
}
`;

const FORWARD_DECL = /* glsl */ `
uniform highp sampler2D luminaLights;
uniform int luminaLightCount;
uniform highp sampler2D luminaLTC1;
uniform highp sampler2D luminaLTC2;
uniform float luminaLightIntensity;
uniform float luminaFwdOpaque;
uniform float luminaFwdTransparent;
${LIGHT_EVAL_CHUNK}
// view-space forward evaluation of Lumina's light table (no shadows)
void luminaForwardLights( vec3 P, vec3 N, vec3 V, float rough, vec3 diffC, vec3 F0, inout vec3 dDiff, inout vec3 dSpec ) {
  vec3 R = reflect( -V, N );
  mat3 vm = mat3( viewMatrix );
  for ( int i = 0; i < ${MAX_LIGHTS}; i ++ ) {
    if ( i >= luminaLightCount ) break;
    vec4 bs = texelFetch( luminaLights, ivec2( ${LIGHT_TEXELS}, i ), 0 );
    vec3 dd = P - ( viewMatrix * vec4( bs.xyz, 1.0 ) ).xyz;
    if ( dot( dd, dd ) > bs.w * bs.w ) continue;
    LLight Lt = lFetchLight( luminaLights, i );
    Lt.pos = ( viewMatrix * vec4( Lt.pos, 1.0 ) ).xyz;
    Lt.axis = vm * Lt.axis;
    if ( Lt.type == LL_RECT ) Lt.p.xyz = vm * Lt.p.xyz;
    vec3 dI, sI;
    lEval( Lt, P, N, V, R, rough, F0, true, luminaLTC1, luminaLTC2, dI, sI );
    float sw = ( Lt.flags & 4 ) != 0 ? lEmitterSpecWeight( rough ) : 1.0;
    dDiff += diffC * dI * ( Lt.diffMul * luminaLightIntensity / PI );
    dSpec += sI * ( Lt.specMul * sw * luminaLightIntensity );
  }
}
`;

const forwardCall = (flag: string) => /* glsl */ `
#if defined( STANDARD )
  if ( ${flag} > 0.5 ) luminaForwardLights( geometryPosition, geometryNormal, geometryViewDir, material.roughness,
    material.diffuseContribution, material.specularColorBlended, reflectedLight.directDiffuse, reflectedLight.directSpecular );
#endif
`;

const SCALE_INDIRECT = /* glsl */ `
#if defined( RE_IndirectDiffuse )
  irradiance *= luminaAmbient;
  iblIrradiance *= luminaAmbient;
#endif
#if defined( RE_IndirectSpecular )
  radiance *= luminaSpec;
  clearcoatRadiance *= luminaSpec;
#endif
`;

let patchedBegin: string | null = null;
function lightsBeginPatched(): string {
  if (patchedBegin) return patchedBegin;
  let s = ShaderChunk.lights_fragment_begin;
  s = s.replace(
    'getDirectionalLightInfo( directionalLight, directLight );',
    'getDirectionalLightInfo( directionalLight, directLight );\n\t\tdirectLight.color *= luminaSunMask( directLight.direction );',
  );
  s = s.replace(
    'getSunLightInfo( sunLight, directLight );',
    'getSunLightInfo( sunLight, directLight );\n\t\tdirectLight.color *= luminaSunMask( directLight.direction );',
  );
  patchedBegin = s;
  return s;
}

const patched = new WeakSet<Material>();

export function patchMaterialForLumina(material: Material, uniforms: LuminaMaterialUniforms): void {
  if (patched.has(material)) return;
  patched.add(material);
  const m = material as Material & { isShaderMaterial?: boolean; isRawShaderMaterial?: boolean; isMeshBasicMaterial?: boolean };
  if (m.isShaderMaterial || m.isRawShaderMaterial || m.isMeshBasicMaterial) return;
  if (material.userData?.luminaIgnore) return;
  const prevCompile = material.onBeforeCompile;
  const prevKey = material.customProgramCacheKey;
  material.onBeforeCompile = function (shader, renderer) {
    prevCompile.call(this, shader, renderer);
    let fs = shader.fragmentShader;
    if (fs.includes('luminaSunMask') || !fs.includes('#include <lights_fragment_begin>')) return;
    const opaque = !this.transparent;
    Object.assign(shader.uniforms, uniforms);
    fs = fs.replace('void main() {', DECL + FORWARD_DECL + 'void main() {');
    fs = fs.replace('#include <lights_fragment_end>', forwardCall(opaque ? 'luminaFwdOpaque' : 'luminaFwdTransparent') + '#include <lights_fragment_end>');
    // Transparent surfaces are not in the G-buffer, so Lumina cannot light them: leave them alone.
    if (opaque) {
      fs = fs.replace('#include <lights_fragment_begin>', lightsBeginPatched());
      fs = fs.replace('#include <lights_fragment_end>', SCALE_INDIRECT + '#include <lights_fragment_end>');
    }
    // clearcoat-aware roughness for the reflection pass (core writes roughnessFactor)
    fs = fs.replace(
      'gNormalRoughness = vec4( normalize( normal ), roughnessFactor );',
      `#ifdef USE_CLEARCOAT
  gNormalRoughness = vec4( normalize( normal ), mix( roughnessFactor, min( roughnessFactor, material.clearcoatRoughness ), material.clearcoat ) );
#else
  gNormalRoughness = vec4( normalize( normal ), roughnessFactor );
#endif`,
    );
    shader.fragmentShader = fs;
  };
  material.customProgramCacheKey = function () {
    return prevKey.call(this) + '|lum2' + (this.transparent ? 't' : 'o');
  };
  material.needsUpdate = true;
}
