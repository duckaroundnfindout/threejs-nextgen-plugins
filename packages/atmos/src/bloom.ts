/**
 * AtmosBloom: energy-conserving HDR bloom (Jimenez 2014 "Next Generation Post Processing in Call
 * of Duty: Advanced Warfare": 13-tap downsample with Karis average on the first mip, 3x3 tent
 * upsample), no threshold. Fog-aware: the bloom mix grows with the fog optical depth to each
 * pixel, so bright emissives get a soft glow halo in mist / rain ("light scattering in fog"),
 * plus an optional subtle lens-droplet overlay when it rains.
 */
import { HalfFloatType, LinearFilter, Matrix4, RGBAFormat, Vector2, Vector3, WebGLRenderTarget, type IUniform, type Texture } from 'three';
import type { Effect, FrameContext } from '@threejs-nextgen/core';
import { GLSL_COMMON } from '@threejs-nextgen/core';
import { NOISE_GLSL } from './glsl';
import { Pass } from './pass';

const DOWN_FRAG = /* glsl */ `
uniform sampler2D tSrc;
uniform vec2 uTexel;
uniform float uKaris;
out vec4 fragColor;
vec3 s(vec2 o) { return min(texture(tSrc, vUv + o * uTexel).rgb, vec3(3e3)); }
float kw(vec3 c) { return 1.0 / (1.0 + dot(c, vec3(0.2126, 0.7152, 0.0722))); }
void main() {
  vec3 a = s(vec2(-2.0, 2.0)), b = s(vec2(0.0, 2.0)), c = s(vec2(2.0, 2.0));
  vec3 d = s(vec2(-2.0, 0.0)), e = s(vec2(0.0, 0.0)), f = s(vec2(2.0, 0.0));
  vec3 g = s(vec2(-2.0, -2.0)), h = s(vec2(0.0, -2.0)), i = s(vec2(2.0, -2.0));
  vec3 j = s(vec2(-1.0, 1.0)), k = s(vec2(1.0, 1.0)), l = s(vec2(-1.0, -1.0)), m = s(vec2(1.0, -1.0));
  vec3 o;
  if (uKaris > 0.5) {
    // Karis average per 2x2 block kills fireflies (sun glints, specular sparkles)
    vec3 g0 = (a + b + d + e) * 0.25, g1 = (b + c + e + f) * 0.25, g2 = (d + e + g + h) * 0.25, g3 = (e + f + h + i) * 0.25, g4 = (j + k + l + m) * 0.25;
    float w0 = kw(g0), w1 = kw(g1), w2 = kw(g2), w3 = kw(g3), w4 = kw(g4);
    o = (g0 * w0 * 0.125 + g1 * w1 * 0.125 + g2 * w2 * 0.125 + g3 * w3 * 0.125 + g4 * w4 * 0.5) /
        (w0 * 0.125 + w1 * 0.125 + w2 * 0.125 + w3 * 0.125 + w4 * 0.5);
  } else {
    o = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
  }
  fragColor = vec4(o, 1.0);
}`;

const UP_FRAG = /* glsl */ `
uniform sampler2D tSrc;      // lower (smaller) mip, already accumulated
uniform sampler2D tBase;     // this level's downsample
uniform vec2 uTexel;
uniform float uRadius;
out vec4 fragColor;
void main() {
  vec2 t = uTexel * uRadius;
  vec3 u = texture(tSrc, vUv + vec2(-t.x, t.y)).rgb + texture(tSrc, vUv + vec2(t.x, t.y)).rgb
         + texture(tSrc, vUv + vec2(-t.x, -t.y)).rgb + texture(tSrc, vUv + vec2(t.x, -t.y)).rgb;
  vec3 e = texture(tSrc, vUv + vec2(t.x, 0.0)).rgb + texture(tSrc, vUv + vec2(-t.x, 0.0)).rgb
         + texture(tSrc, vUv + vec2(0.0, t.y)).rgb + texture(tSrc, vUv + vec2(0.0, -t.y)).rgb;
  vec3 c = texture(tSrc, vUv).rgb;
  vec3 tent = (u + e * 2.0 + c * 4.0) / 16.0;
  fragColor = vec4(texture(tBase, vUv).rgb + tent, 1.0);
}`;

const FINAL_FRAG = GLSL_COMMON + NOISE_GLSL + /* glsl */ `
uniform sampler2D tInput;
uniform sampler2D tBloom;
uniform sampler2D tDepth;
uniform mat4 uInvViewProj;
uniform vec3 uCamPos;
uniform float uStrength;
uniform float uFogGlow;
uniform float uLevels;
uniform float uFogDensity;
uniform float uFogHeight;
uniform float uFogFalloff;
uniform float uDroplets;
uniform float uTime;
uniform vec2 uAspect;
out vec4 fragColor;
float fogOD(float y0, float dy, float dist) {
  float k = uFogFalloff;
  float base = uFogDensity * exp(-k * max(y0 - uFogHeight, -50.0));
  float x = k * dy * dist;
  float f = abs(x) > 1e-4 ? (1.0 - exp(-x)) / x : 1.0 - 0.5 * x;
  return base * dist * f;
}
// static + sliding lens droplets (cheap, procedural), two size classes: returns the uv offset of the
// refracted image (a drop on the lens is a tiny inverting lens: it shows a flipped, blurred view of
// the scene around it) and the coverage mask
vec3 dropLayer(vec2 uv, float t, float cells, float seed, float slideP) {
  vec2 p = uv * uAspect * cells;
  vec2 cell = floor(p);
  vec2 f = fract(p) - 0.5;
  vec3 h = vec3(hash12(cell + seed), hash12(cell + 17.3 + seed), hash12(cell + 41.1 + seed));
  float life = fract(t * (0.04 + 0.08 * h.z) + h.x);
  vec2 c = (h.xy - 0.5) * 0.6;
  float slide = step(slideP, h.z);
  c.y -= life * life * 0.7 * slide;                   // some drops slide down
  vec2 d = (f - c) * vec2(1.0, mix(1.0, 0.75, slide)); // sliding drops are elongated
  float r = 0.07 + 0.09 * h.y;
  float l = length(d);
  float m = smoothstep(r, r * 0.8, l) * step(0.45, h.x) * (1.0 - life * life);
  // inverted, magnified refraction: offset grows towards the rim (spherical cap)
  float k = l / r;
  vec2 off = -d / r * (0.6 + 0.8 * k * k) * r * 2.4 / cells;
  return vec3(off * m, m);
}
vec3 droplets(vec2 uv, float t) {
  vec3 a = dropLayer(uv, t, 6.0, 0.0, 0.65);
  vec3 b = dropLayer(uv, t * 0.7, 15.0, 7.7, 0.85);
  return a.z >= b.z ? a : b;
}
void main() {
  vec3 col = texture(tInput, vUv).rgb;
  float d = texture(tDepth, vUv).r;
  vec3 wp = worldPosFromDepth(vUv, d, uInvViewProj);
  vec3 rel = wp - uCamPos;
  float dist = d >= 1.0 ? 3000.0 : length(rel);
  float fog = 1.0 - exp(-fogOD(uCamPos.y, rel.y / max(length(rel), 1e-4), dist));
  vec3 bloom = texture(tBloom, vUv).rgb / uLevels;
  if (uDroplets > 0.0) {
    vec3 dr = droplets(vUv, uTime);
    if (dr.z > 0.001) {
      vec2 ruv = clamp(vUv + dr.xy, vec2(0.0), vec2(1.0));
      vec3 refr = texture(tInput, ruv).rgb;
      vec3 blurred = texture(tBloom, ruv).rgb / uLevels;
      // drops are out of focus on the lens: mostly the blurred image, a darker meniscus at the rim
      float rim = smoothstep(0.25, 0.0, dr.z) * step(0.001, dr.z);
      col = mix(col, mix(refr, blurred, 0.7) * (1.08 - 0.5 * rim), dr.z * uDroplets);
    }
  }
  // regular bloom: energy-conserving lerp (Jimenez 2014). Fog glow (multiple scattering of bright
  // sources in the fog): only ADD the halo where it is brighter than the pixel, so fog spreads light
  // around lamps without blurring/dulling the rest of the image.
  col = mix(col, bloom, clamp(uStrength, 0.0, 0.9));
  col += max(bloom - col, vec3(0.0)) * clamp(uFogGlow * fog, 0.0, 0.9);
  fragColor = vec4(col, 1.0);
}`;

export class AtmosBloom implements Effect {
  readonly name = 'atmos.bloom';
  enabled = true;
  /** base energy fraction moved into the bloom (0.02..0.08 looks photographic) */
  strength = 0.04;
  /** extra bloom where fog is dense (glow halos in mist / rain) */
  fogGlow = 0.35;
  radius = 1;
  /** lens droplets 0..1 (driven by Atmos from rain amount when `autoDroplets`) */
  droplets = 0;
  private levels: number;
  private down: WebGLRenderTarget[] = [];
  private up: WebGLRenderTarget[] = [];
  private readonly downPass = new Pass(DOWN_FRAG, { tSrc: { value: null }, uTexel: { value: new Vector2() }, uKaris: { value: 0 } });
  private readonly upPass = new Pass(UP_FRAG, { tSrc: { value: null }, tBase: { value: null }, uTexel: { value: new Vector2() }, uRadius: { value: 1 } });
  private readonly finalPass: Pass;
  private w = 0;
  private h = 0;

  constructor(levels = 6, private readonly fog: Record<string, IUniform> | null = null) {
    this.levels = levels;
    this.finalPass = new Pass(FINAL_FRAG, {
      tInput: { value: null }, tBloom: { value: null }, tDepth: { value: null },
      uInvViewProj: { value: new Matrix4() }, uCamPos: { value: new Vector3() },
      uStrength: { value: 0.04 }, uFogGlow: { value: 0.35 }, uLevels: { value: levels },
      uFogDensity: fog?.uFogDensity ?? { value: 0 }, uFogHeight: fog?.uFogHeight ?? { value: 0 }, uFogFalloff: fog?.uFogFalloff ?? { value: 0.05 },
      uDroplets: { value: 0 }, uTime: { value: 0 }, uAspect: { value: new Vector2(1, 1) },
    });
  }

  setLevels(n: number): void {
    if (n === this.levels) return;
    this.levels = n;
    this.alloc();
  }

  setSize(w: number, h: number): void {
    this.w = w;
    this.h = h;
    this.alloc();
  }

  private alloc(): void {
    for (const t of [...this.down, ...this.up]) t.dispose();
    this.down = [];
    this.up = [];
    let w = this.w, h = this.h;
    for (let i = 0; i < this.levels; i++) {
      w = Math.max(1, w >> 1);
      h = Math.max(1, h >> 1);
      const mk = () => new WebGLRenderTarget(w, h, { type: HalfFloatType, format: RGBAFormat, minFilter: LinearFilter, magFilter: LinearFilter, depthBuffer: false, generateMipmaps: false });
      this.down.push(mk());
      this.up.push(mk());
    }
  }

  render(ctx: FrameContext, input: Texture, output: WebGLRenderTarget): void {
    const { renderer } = ctx;
    if (this.down.length !== this.levels || this.w !== ctx.width) this.setSize(ctx.width, ctx.height);
    const du = this.downPass.uniforms;
    let src: Texture = input;
    let sw = ctx.width, sh = ctx.height;
    for (let i = 0; i < this.levels; i++) {
      du.tSrc.value = src;
      (du.uTexel.value as Vector2).set(1 / sw, 1 / sh);
      du.uKaris.value = i === 0 ? 1 : 0;
      this.downPass.render(renderer, this.down[i]);
      src = this.down[i].texture;
      sw = this.down[i].width; sh = this.down[i].height;
    }
    const uu = this.upPass.uniforms;
    let acc: Texture = this.down[this.levels - 1].texture;
    for (let i = this.levels - 2; i >= 0; i--) {
      uu.tSrc.value = acc;
      uu.tBase.value = this.down[i].texture;
      const lower = this.down[i + 1];
      (uu.uTexel.value as Vector2).set(1 / lower.width, 1 / lower.height);
      uu.uRadius.value = this.radius;
      this.upPass.render(renderer, this.up[i]);
      acc = this.up[i].texture;
    }
    const fu = this.finalPass.uniforms;
    fu.tInput.value = input;
    fu.tBloom.value = acc;
    fu.tDepth.value = ctx.depthTexture;
    (fu.uInvViewProj.value as Matrix4).copy(ctx.invViewProjection);
    (fu.uCamPos.value as Vector3).copy(ctx.cameraPosition);
    fu.uStrength.value = this.strength;
    fu.uFogGlow.value = this.fog ? this.fogGlow : 0;
    fu.uLevels.value = this.levels;
    fu.uDroplets.value = this.droplets;
    fu.uTime.value = ctx.time;
    (fu.uAspect.value as Vector2).set(ctx.width / ctx.height, 1);
    this.finalPass.render(renderer, output);
  }

  dispose(): void {
    for (const t of [...this.down, ...this.up]) t.dispose();
    this.downPass.dispose();
    this.upPass.dispose();
    this.finalPass.dispose();
  }
}
