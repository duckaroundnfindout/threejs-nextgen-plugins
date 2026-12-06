/**
 * GLSL for Lens. All fullscreen passes go through core's FullscreenPass (GLSL ES 3.00, `vUv`).
 *
 * Conventions
 *  - "internal" = render resolution (ctx.width/height), "output" = canvas resolution.
 *  - Jitter j (internal px): the main pass is rasterised with the projection shifted by +j px, so
 *    internal texel k shows the UNJITTERED scene position (k + 0.5 - j).
 *  - Velocity = currentUv - previousUv (unjittered, uv units). History lookup: uv - velocity.
 *  - Colour history is stored "tonemapped": c / (1 + max(c)) (reversible, firefly-resistant).
 */
import { GLSL_COMMON } from '@threejs-nextgen/core';

const TM = /* glsl */ `
float max3(vec3 c) { return max(c.r, max(c.g, c.b)); }
vec3 tm(vec3 c) { return c / (1.0 + max3(c)); }
vec3 itm(vec3 c) { return c / max(1.0 - max3(c), 1.0 / 4096.0); }
vec3 toYCoCg(vec3 c) { return vec3(dot(c, vec3(0.25, 0.5, 0.25)), dot(c, vec3(0.5, 0.0, -0.5)), dot(c, vec3(-0.25, 0.5, -0.25))); }
vec3 fromYCoCg(vec3 c) { return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
`;

// ---------------------------------------------------------------------------------------------
// 1. Motion (internal res): dilated velocity, linear depth, history trust (disocclusion+reactive)
// ---------------------------------------------------------------------------------------------
export const MOTION_FRAG = GLSL_COMMON + /* glsl */ `
uniform sampler2D tDepth;
uniform sampler2D tVel;         // core velocity buffer: xy = curUv - prevUv (unjittered), z = prev view depth
uniform sampler2D tPrevMotion;
uniform sampler2D tColor;
uniform sampler2D tScene;
uniform sampler2D tMask;        // optional external reactive mask (ctx.shared 'reactiveMask'), r = 0..1
uniform float uHasMask;
uniform vec2 uJitterUv;         // current jitter in uv
uniform vec2 uPrevJitterUv;
uniform vec2 uRes;
uniform float uNear;
uniform float uFar;
uniform float uPrevValid;
uniform float uReactive;
uniform float uDisocclusion;
out vec4 fragColor;

float overlay(ivec2 q) {
  return luminance(max(texelFetch(tColor, q, 0).rgb - texelFetch(tScene, q, 0).rgb, 0.0));
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 mx = ivec2(uRes) - 1;
  float dc = texelFetch(tDepth, p, 0).r;
  // closest depth in 3x3: background pixels at silhouettes take the foreground motion
  float dmin = dc, dmax = dc;
  ivec2 pmin = p;
  vec4 dcross = vec4(dc);   // left, right, down, up
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    if (x == 0 && y == 0) continue;
    ivec2 q = clamp(p + ivec2(x, y), ivec2(0), mx);
    float d = texelFetch(tDepth, q, 0).r;
    if (y == 0) { if (x < 0) dcross.x = d; else dcross.y = d; }
    if (x == 0) { if (y < 0) dcross.z = d; else dcross.w = d; }
    if (d < dmin) { dmin = d; pmin = q; }
    dmax = max(dmax, d);
  }
  vec2 vel = texelFetch(tVel, pmin, 0).xy;

  float zc = linearizeDepth(dc, uNear, uFar);
  float trust = 1.0;
  vec2 uv = (vec2(p) + 0.5) / uRes;
  vec4 vc = texelFetch(tVel, p, 0);
  vec2 puv = (uv - uJitterUv) - vc.xy;
  float expZ = vc.z;
  if (any(lessThan(puv, vec2(0.0))) || any(greaterThan(puv, vec2(1.0)))) trust = 0.0;
  else if (uPrevValid > 0.5 && uDisocclusion > 0.0 && dc < 1.0) {
    // previous frame's linear depth around the reprojected point (previous texels are jittered)
    vec2 tp = (puv + uPrevJitterUv) * uRes - 0.5;
    ivec2 b = ivec2(floor(tp));
    float best = 1e9;
    for (int j = 0; j < 4; j++) {
      ivec2 q = clamp(b + ivec2(j & 1, j >> 1), ivec2(0), mx);
      float pz = texelFetch(tPrevMotion, q, 0).z;
      best = min(best, (expZ - pz) / max(expZ, 1e-3));
    }
    // positive = something was IN FRONT of us last frame -> disocclusion. Tolerance grows with
    // local depth slope so grazing surfaces do not reject themselves.
    float slope = (linearizeDepth(dmax, uNear, uFar) - linearizeDepth(dmin, uNear, uFar)) / max(zc, 1e-3);
    float tol = 0.015 + 0.5 * min(slope, 0.5);
    trust = 1.0 - smoothstep(tol, tol * 3.0, best) * uDisocclusion;
  }
  float rr = 0.0;
  if (uReactive > 0.0) {
    // thin additive overlays composited after the main pass (rain streaks, sparks): a 1-texel
    // ridge of (input - scene colour) along at least one axis. Neighbours at a clearly different
    // depth do not count (a 1-px sky gap between leaves shows clouds composited over the sky).
    float oc = overlay(p);
    vec4 zc4 = vec4(linearizeDepth(dcross.x, uNear, uFar), linearizeDepth(dcross.y, uNear, uFar),
                    linearizeDepth(dcross.z, uNear, uFar), linearizeDepth(dcross.w, uNear, uFar));
    bvec4 same = lessThan(abs(zc4 - zc), vec4(0.05 * zc + 0.05));
    float l = same.x ? overlay(clamp(p - ivec2(1, 0), ivec2(0), mx)) : oc;
    float r = same.y ? overlay(clamp(p + ivec2(1, 0), ivec2(0), mx)) : oc;
    float dn = same.z ? overlay(clamp(p - ivec2(0, 1), ivec2(0), mx)) : oc;
    float up = same.w ? overlay(clamp(p + ivec2(0, 1), ivec2(0), mx)) : oc;
    // Rain is a near-vertical streak: a ridge across x that CONTINUES along y. Requiring the
    // continuation (>= 2 of the 4 texels above/below at >= half the brightness) rejects the
    // per-pixel noise / texture detail that GI, reflections and fog add after the main pass.
    float ridge = oc - max(l, r);
    float th = 0.5 * oc;
    float along = step(th, up) + step(th, dn)
                + step(th, overlay(clamp(p + ivec2(0, 2), ivec2(0), mx))) + step(th, overlay(clamp(p - ivec2(0, 2), ivec2(0), mx)));
    float lc = luminance(texelFetch(tColor, p, 0).rgb);
    rr = clamp(ridge / (lc + 0.02) * uReactive * 2.0, 0.0, 1.0) * step(1.5, along);
  }
  if (uHasMask > 0.5) rr = max(rr, texture(tMask, uv).r);
  // w packs history trust (disocclusion, 0..1) + 2 x reactive level (0..15)
  fragColor = vec4(vel, zc, trust + 2.0 * floor(rr * 15.0 + 0.5));
}`;

// ---------------------------------------------------------------------------------------------
// 2. Temporal resolve / upscale (output res, MRT: history colour + aux)
// ---------------------------------------------------------------------------------------------
export const TAA_FRAG = TM + /* glsl */ `
uniform sampler2D tColor;
uniform sampler2D tMotion;
uniform sampler2D tHist;
uniform sampler2D tAux;
uniform sampler2D tNormal;
uniform vec2 uInRes;
uniform vec2 uOutRes;
uniform vec2 uJitter;
uniform float uReset;
uniform float uMaxWeight;
uniform float uGamma;
uniform float uAntiFlicker;
uniform float uSpecular;
uniform float uHasNormal;
uniform float uLockThreshold;
uniform float uLockDecay;
uniform float uLockMisses;
uniform vec2 uReconScale;   // reconstruction kernel: internal px -> kernel units
uniform vec2 uCovScale;     // coverage kernel: internal px -> kernel units
layout(location = 0) out vec4 oHist;
layout(location = 1) out vec4 oAux;

// Catmull-Rom history fetch in 5 bilinear taps (corners dropped). rgb tonemapped, a = weight.
vec4 historyCR(vec2 uv) {
#ifdef LOW_QUALITY
  return texture(tHist, uv);
#endif
  vec2 pos = uv * uOutRes;
  vec2 tc1 = floor(pos - 0.5) + 0.5;
  vec2 f = pos - tc1;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  vec2 w3 = f * f * (-0.5 + 0.5 * f);
  vec2 w12 = w1 + w2;
  vec2 inv = 1.0 / uOutRes;
  vec2 tc0 = (tc1 - 1.0) * inv;
  vec2 tc3 = (tc1 + 2.0) * inv;
  vec2 tc12 = (tc1 + w2 / w12) * inv;
  float wa = w12.x * w0.y, wb = w0.x * w12.y, wc = w12.x * w12.y, wd = w3.x * w12.y, we = w12.x * w3.y;
  vec4 r = texture(tHist, vec2(tc12.x, tc0.y)) * wa
         + texture(tHist, vec2(tc0.x, tc12.y)) * wb
         + texture(tHist, tc12) * wc
         + texture(tHist, vec2(tc3.x, tc12.y)) * wd
         + texture(tHist, vec2(tc12.x, tc3.y)) * we;
  return r / (wa + wb + wc + wd + we);
}

vec3 clipAABB(vec3 q, vec3 bmin, vec3 bmax) {
  vec3 c = 0.5 * (bmax + bmin);
  vec3 e = 0.5 * (bmax - bmin) + 1e-5;
  vec3 v = q - c;
  vec3 a = abs(v / e);
  float m = max(a.x, max(a.y, a.z));
  return m > 1.0 ? c + v / m : q;
}

void main() {
  vec2 uv = vUv;
  vec2 sp = uv * uInRes + uJitter;          // position in jittered internal texel space
  ivec2 kc = ivec2(floor(sp));
  ivec2 mx = ivec2(uInRes) - 1;
  vec3 sum = vec3(0.0), m1 = vec3(0.0), m2 = vec3(0.0);
  vec3 cmin = vec3(1e9), cmax = vec3(-1e9);
  float wsum = 0.0, cov = 0.0;
  float ys[9];
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    ivec2 k = kc + ivec2(x, y);
    vec3 c = toYCoCg(tm(max(texelFetch(tColor, clamp(k, ivec2(0), mx), 0).rgb, 0.0)));
    ys[(y + 1) * 3 + x + 1] = c.x;
    vec2 d = vec2(k) + 0.5 - sp;            // sample -> output pixel centre, internal px
    vec2 dR = d * uReconScale;
    float w = exp(-2.29 * dot(dR, dR));     // Blackman-Harris approximation (reconstruction)
    vec2 dO = d * uCovScale;
    cov += exp(-2.29 * dot(dO, dO));        // how well this frame covers THIS output pixel
    sum += c * w; wsum += w;
    m1 += c; m2 += c * c;
    cmin = min(cmin, c); cmax = max(cmax, c);
  }
  vec3 cur = sum / wsum;
  cov = min(cov, 1.0);
  m1 /= 9.0;
  vec3 sigma = sqrt(max(m2 / 9.0 - m1 * m1, 0.0));

  vec4 mo = texelFetch(tMotion, clamp(kc, ivec2(0), mx), 0);
  vec2 puv = uv - mo.xy;
  float speed = length(mo.xy * uOutRes);
  float rq = floor(mo.w * 0.5);
  float trust = mo.w - 2.0 * rq;          // disocclusion trust
  float react = rq / 15.0;                // thin overlay (rain) on this pixel
  bool off = any(lessThan(puv, vec2(0.0))) || any(greaterThan(puv, vec2(1.0)));
  vec4 h = historyCR(puv);
  vec4 aux = texelFetch(tAux, clamp(ivec2(puv * uOutRes), ivec2(0), ivec2(uOutRes) - 1), 0);
  float W = max(h.a, 0.0) * trust * (1.0 - 0.9 * react);
  if (uReset > 0.5 || off) { W = 0.0; aux = vec4(0.0); }
  vec3 hy = toYCoCg(clamp(h.rgb, 0.0, 0.9998));

  float stat = 1.0 - clamp(speed * 0.25, 0.0, 1.0);
  // G-buffer guidance: glossy surfaces carry reflections whose motion differs from the surface
  // motion vector -> clip tighter there while moving.
  float gloss = 0.0;
  if (uHasNormal > 0.5) {
    vec4 nr = texelFetch(tNormal, clamp(kc, ivec2(0), mx), 0);
    if (dot(nr.xyz, nr.xyz) > 0.01) gloss = (1.0 - nr.a) * (1.0 - nr.a);
  }
  float gamma = mix(1.0, uGamma, stat) * (1.0 - 0.4 * gloss * uSpecular * (1.0 - stat));
  vec3 ext = gamma * sigma;
  vec3 bmin = max(m1 - ext, cmin), bmax = min(m1 + ext, cmax);
  // anti-flicker: pixels whose luma OSCILLATES around the history (sub-pixel speculars, wires
  // that only some jitter phases hit) get a wider box while the view is (nearly) still.
  // aux.y < 0 marks "an overlay (rain) crossed this pixel recently": its luma oscillation is not
  // flicker of the scene, and widening the box there is exactly what leaves rain trails.
  float rmem = max(max(-aux.y, 0.0) - 0.125, react);
#ifndef LOW_QUALITY
  float fl = max(aux.y, 0.0) * uAntiFlicker * stat * stat;
  vec3 fe = vec3(fl, fl * 0.25, fl * 0.25);
  bmin -= fe; bmax += fe;
#endif

  // Locks (thin-feature preservation, cf. FSR2): when the nearest input sample is a 1-texel
  // ridge (wire, fence slat, specular glint), remember its luma for a few frames and keep the
  // clip box open towards it, so phases in which the jitter misses the feature do not erase it
  // from history. Locks follow the reprojection, die on disocclusion and fade with speed.
  float yc = ys[4], ridge = 0.0;
#ifndef LOW_QUALITY
  for (int i = 0; i < 4; i++) {
    float a = ys[i], b = ys[8 - i];
    float d1 = yc - a, d2 = yc - b;
    if (d1 * d2 > 0.0) ridge = max(ridge, min(abs(d1), abs(d2)) / (0.08 + max(yc, max(a, b))));
  }
#endif
  vec2 dk = (vec2(kc) + 0.5 - sp) * uCovScale;
  float nearW = exp(-2.29 * dot(dk, dk));
  // aux.z packs lock strength (fraction) + 2 x consecutive frames the lock luma was missing
  float misses = floor(aux.z * 0.5);
  float lock = (aux.z - 2.0 * misses) * trust * (1.0 - clamp((speed - 2.0) / 6.0, 0.0, 1.0)) * (1.0 - react);
  float lockY = aux.w;
  if (ridge > uLockThreshold && nearW > 0.2 && rmem <= 0.0) { lock = 1.0; lockY = yc; misses = 0.0; }
  else {
    lock = max(lock - uLockDecay, 0.0);
    // is the locked luma still somewhere in this frame's neighbourhood? A wire that the jitter
    // missed comes back within a few frames; an object that moved away never does.
    float tol = 0.35 * abs(lockY - m1.x) + 0.01;
    float best = 1e9;
    for (int i = 0; i < 9; i++) best = min(best, abs(ys[i] - lockY));
    misses = best < tol ? 0.0 : misses + 1.0;
    if (misses > uLockMisses) lock = 0.0;
  }
  if (W <= 0.0 || lock <= 0.0) { lock = 0.0; misses = 0.0; }
  bmin.x = min(bmin.x, mix(bmin.x, lockY, lock));
  bmax.x = max(bmax.x, mix(bmax.x, lockY, lock));
  bmin.yz -= 0.02 * lock; bmax.yz += 0.02 * lock;
  // Rectify in proportion to what this frame knows about THIS output pixel: when upscaling, a
  // pixel far from every jittered sample would otherwise be clipped every frame but almost
  // never refreshed, and random-walk to the box extremes (dotted edges). Full strength in motion.
  float rect = max(clamp(0.2 + 1.6 * cov, 0.0, 1.0), 1.0 - stat);
  vec3 hc = mix(hy, clipAABB(hy, bmin, bmax), rect);

  float maxW = mix(uMaxWeight * 0.6, uMaxWeight, stat);
  float alpha = cov / max(W + cov, 1e-4);
  vec3 res = mix(hc, cur, clamp(alpha, 0.0, 1.0));
  float Wn = min(W + cov, maxW);

  float dY = cur.x - hy.x;
  float osc = (dY * aux.x < 0.0) ? min(abs(dY), abs(aux.x)) : 0.0;
  float flick = mix(max(aux.y, 0.0), osc, 0.2) * trust;
  if (W <= 0.0) flick = 0.0;
  if (rmem > 0.0) flick = -rmem;

  vec3 rgb = fromYCoCg(res);
  if (any(isnan(rgb)) || any(isinf(rgb))) { rgb = vec3(0.0); Wn = 0.0; }
  oHist = vec4(clamp(rgb, 0.0, 0.9998), Wn);
  oAux = vec4(dY, flick, min(lock, 0.999) + 2.0 * min(misses, 15.0), lockY);
}`;

// ---------------------------------------------------------------------------------------------
// 3. Depth of field (half INTERNAL res, before the temporal resolve so TAA denoises the bokeh)
// ---------------------------------------------------------------------------------------------
const COC = /* glsl */ `
uniform sampler2D tFocus;
uniform float uNear;
uniform float uFar;
uniform float uLensK;    // f^2 / N  (m^2)
uniform float uFocalM;   // focal length (m)
uniform float uPxPerM;   // sensor metres -> half-res pixels
uniform float uMaxCoc;   // half-res pixels
float cocAt(float d) {
  float z = linearizeDepth(d, uNear, uFar);
  float S = max(texture(tFocus, vec2(0.5)).r, uFocalM * 1.5);
  float c = uLensK / (S - uFocalM) * (1.0 - S / z) * uPxPerM;
  return clamp(c, -uMaxCoc, uMaxCoc);
}
`;

export const FOCUS_FRAG = GLSL_COMMON + /* glsl */ `
uniform sampler2D tDepth;
uniform sampler2D tPrev;
uniform vec2 uPoint;
uniform float uNear;
uniform float uFar;
uniform float uAuto;
uniform float uManual;
uniform float uBlend;
out vec4 fragColor;
void main() {
  float target = uManual;
  if (uAuto > 0.5) {
    // nearest of a small cross: prefer the subject over the background behind it
    float z = 1e9;
    for (int i = 0; i < 9; i++) {
      vec2 o = vec2(float(i % 3) - 1.0, float(i / 3) - 1.0) * 0.012;
      float d = texture(tDepth, uPoint + o).r;
      z = min(z, linearizeDepth(d, uNear, uFar));
    }
    target = z;
  }
  float prev = texture(tPrev, vec2(0.5)).r;
  fragColor = vec4(prev <= 0.0 ? target : mix(prev, target, uBlend), 0.0, 0.0, 1.0);
}`;

export const DOF_PREFILTER_FRAG = GLSL_COMMON + COC + /* glsl */ `
uniform sampler2D tInput;
uniform sampler2D tDepth;
uniform vec2 uTexel;     // 1 / internal res
out vec4 fragColor;
void main() {
  // 2x2 box of the (internal-res, linear HDR) input; CoC of the nearest of 4 depths so thin
  // foreground keeps its blur
  vec2 o = uTexel * 0.5;
  vec3 c = vec3(0.0);
  float d = 1.0;
  for (int i = 0; i < 4; i++) {
    vec2 uv = vUv + vec2((i & 1) == 1 ? o.x : -o.x, (i >> 1) == 1 ? o.y : -o.y);
    c += texture(tInput, uv).rgb;
    d = min(d, texture(tDepth, uv).r);
  }
  fragColor = vec4(c * 0.25, cocAt(d));
}`;

export const DOF_GATHER_FRAG = GLSL_COMMON + /* glsl */ `
uniform sampler2D tPre;
uniform vec2 uTexel;     // 1 / half res
uniform float uMaxCoc;
uniform float uRadScale;
uniform float uFrame;    // rotates the spiral per frame; the temporal resolve averages it out
out vec4 fragColor;
const float GOLDEN = 2.39996323;
void main() {
  vec4 c0 = texture(tPre, vUv);
  float cd = c0.a, cs = abs(cd);
  vec3 col = c0.rgb;
  float tot = 1.0, fg = 0.0;
  float radius = uRadScale;
  float ang = ign(gl_FragCoord.xy, uFrame) * TAU;
  for (int i = 0; i < 160; i++) {
    if (radius >= uMaxCoc) break;
    vec2 tc = vUv + vec2(cos(ang), sin(ang)) * uTexel * radius;
    vec4 s = texture(tPre, tc);
    float ss = abs(s.a);
    if (s.a > cd) ss = min(ss, cs * 2.0);          // farther than centre: may not bleed over it
    float m = smoothstep(radius - 0.5, radius + 0.5, ss);
    col += mix(col / tot, s.rgb, m);
    tot += 1.0;
    if (s.a < cd - 1.0) fg += m;
    radius += uRadScale / radius;
    ang += GOLDEN;
  }
  fragColor = vec4(col / tot, clamp(fg / tot * 3.0, 0.0, 1.0));
}`;

export const DOF_COMPOSITE_FRAG = GLSL_COMMON + COC + /* glsl */ `
uniform sampler2D tInput;
uniform sampler2D tDof;
uniform sampler2D tDepth;
out vec4 fragColor;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 c = texelFetch(tInput, p, 0).rgb;
  vec4 dof = texture(tDof, vUv);
  float coc = abs(cocAt(texelFetch(tDepth, p, 0).r));
  // own blur (full-res CoC keeps in-focus edges crisp) or foreground spilling over us
  float b = max(smoothstep(0.25, 1.0, coc), dof.a);
  fragColor = vec4(mix(c, dof.rgb, b), 1.0);
}`;

// ---------------------------------------------------------------------------------------------
// 4. Motion blur tiles (McGuire et al. 2012, simplified)
// ---------------------------------------------------------------------------------------------
export const TILEMAX_FRAG = /* glsl */ `
uniform sampler2D tMotion;
uniform vec2 uInRes;
uniform vec2 uScale;      // uv velocity -> output px of blur
uniform float uMaxPx;
uniform int uTile;
out vec4 fragColor;
void main() {
  ivec2 base = ivec2(gl_FragCoord.xy) * uTile;
  ivec2 mx = ivec2(uInRes) - 1;
  vec2 best = vec2(0.0); float bl = 0.0;
  for (int y = 0; y < 32; y++) {
    if (y >= uTile) break;
    for (int x = 0; x < 32; x++) {
      if (x >= uTile) break;
      vec2 v = texelFetch(tMotion, min(base + ivec2(x, y), mx), 0).xy * uScale;
      float l = dot(v, v);
      if (l > bl) { bl = l; best = v; }
    }
  }
  float len = sqrt(bl);
  if (len > uMaxPx) best *= uMaxPx / len;
  fragColor = vec4(best, 0.0, 1.0);
}`;

export const NEIGHBORMAX_FRAG = /* glsl */ `
uniform sampler2D tTiles;
out vec4 fragColor;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 mx = textureSize(tTiles, 0) - 1;
  vec2 best = vec2(0.0); float bl = 0.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 v = texelFetch(tTiles, clamp(p + ivec2(x, y), ivec2(0), mx), 0).xy;
    float l = dot(v, v);
    if (l > bl) { bl = l; best = v; }
  }
  fragColor = vec4(best, 0.0, 1.0);
}`;

// ---------------------------------------------------------------------------------------------
// 5. Final (output res): RCAS sharpen + motion blur -> linear HDR chain output
// ---------------------------------------------------------------------------------------------
export const FINAL_FRAG = GLSL_COMMON + TM + /* glsl */ `
uniform sampler2D tHist;       // tonemapped history (or linear input when TAA is off)
uniform vec2 uOutRes;
uniform float uSharpness;
uniform float uLinearInput;
#ifdef USE_MB
uniform sampler2D tMotion;
uniform sampler2D tNeighborMax;
uniform vec2 uInRes;
uniform vec2 uMbScale;
uniform float uMbMaxPx;
uniform int uMbSamples;
#endif
out vec4 fragColor;

vec3 histT(vec2 uv) {
  vec3 c = texture(tHist, uv).rgb;
  return uLinearInput > 0.5 ? tm(max(c, 0.0)) : c;
}
vec3 fetchT(ivec2 p) {
  // TAA off: the input is the INTERNAL-resolution colour (plain bilinear upscale when renderScale < 1)
  if (uLinearInput > 0.5) return histT((vec2(p) + 0.5) / uOutRes);
  return texelFetch(tHist, clamp(p, ivec2(0), ivec2(uOutRes) - 1), 0).rgb;
}

// AMD FidelityFX RCAS (robust contrast-adaptive sharpening), on tonemapped colour
vec3 rcas(ivec2 p) {
  vec3 e = fetchT(p);
  if (uSharpness <= 0.0) return e;
  vec3 b = fetchT(p + ivec2(0, -1)), d = fetchT(p + ivec2(-1, 0)), f = fetchT(p + ivec2(1, 0)), h = fetchT(p + ivec2(0, 1));
  vec3 mn4 = min(min(b, d), min(f, h));
  vec3 mx4 = max(max(b, d), max(f, h));
  vec3 hitMin = mn4 / (4.0 * mx4 + 1e-4);
  vec3 hitMax = (1.0 - mx4) / (4.0 * mn4 - 4.0 - 1e-4);
  vec3 lobeRGB = max(-hitMin, hitMax);
  float lobe = max(-0.1875, min(max3(lobeRGB), 0.0)) * uSharpness;
  return clamp((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 0.0, 0.9998);
}

vec3 sceneAt(vec2 uv) { return itm(histT(uv)); }

#ifdef USE_MB
float cone(float dist, float len) { return clamp(1.0 - dist / max(len, 1e-3), 0.0, 1.0); }
float cylinder(float dist, float len) { return 1.0 - smoothstep(0.95 * len, 1.05 * len, dist); }
float softDepth(float za, float zb) { return clamp(1.0 - (za - zb) / max(0.02 * min(za, zb), 0.05), 0.0, 1.0); }
vec4 motionAt(vec2 uv) {
  ivec2 k = clamp(ivec2(uv * uInRes), ivec2(0), ivec2(uInRes) - 1);
  return texelFetch(tMotion, k, 0);
}
#endif

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 c = itm(rcas(p));
#ifdef USE_MB
  vec2 vn = texture(tNeighborMax, vUv).xy;
  float ln = length(vn);
  if (ln > 0.5) {
    vec4 mc = motionAt(vUv);
    vec2 vc = mc.xy * uMbScale;
    float lc = min(length(vc), uMbMaxPx);
    float zc = mc.z;
    float wc = 1.0 / max(lc, 1.0);
    vec3 acc = c * wc;
    float wsum = wc;
    float j = ign(gl_FragCoord.xy, 0.0) - 0.5;
    int n = uMbSamples;
    for (int i = 0; i < 32; i++) {
      if (i >= n) break;
      float t = mix(-1.0, 1.0, (float(i) + j + 1.0) / float(n + 1));
      vec2 off = vn * t * 0.5;
      float dist = length(off);
      vec2 suv = vUv + off / uOutRes;
      vec4 ms = motionAt(suv);
      float ls = min(length(ms.xy * uMbScale), uMbMaxPx);
      float f = softDepth(zc, ms.z), b = softDepth(ms.z, zc);
      float w = f * cone(dist, ls) + b * cone(dist, lc) + cylinder(dist, ls) * cylinder(dist, lc) * 2.0;
      acc += sceneAt(suv) * w;
      wsum += w;
    }
    c = acc / wsum;
  }
#endif
  fragColor = vec4(c, 1.0);
}`;

// ---------------------------------------------------------------------------------------------
// 6. Auto exposure (after bloom, before core tone mapping): log-average with centre weighting
// ---------------------------------------------------------------------------------------------
export const AE_LUM_FRAG = GLSL_COMMON + /* glsl */ `
uniform sampler2D tInput;
uniform float uCenter;
uniform vec2 uRange;   // log2 luminance clamp
out vec4 fragColor;
void main() {
  // 64x64 target: 4x4 bilinear taps per texel
  vec2 cell = 1.0 / vec2(64.0);
  vec2 base = floor(vUv * 64.0) * cell;
  float s = 0.0;
  for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
    vec2 uv = base + (vec2(x, y) + 0.5) * 0.25 * cell;
    float l = luminance(texture(tInput, uv).rgb);
    s += clamp(log2(max(l, 1e-6)), uRange.x, uRange.y);
  }
  vec2 q = vUv - 0.5;
  float w = mix(1.0, exp(-dot(q, q) * 8.0), uCenter);
  fragColor = vec4(s / 16.0 * w, w, 0.0, 1.0);
}`;

export const AE_REDUCE_FRAG = /* glsl */ `
uniform sampler2D tInput;
out vec4 fragColor;
void main() {
  ivec2 b = ivec2(gl_FragCoord.xy) * 8;
  vec2 s = vec2(0.0);
  for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) s += texelFetch(tInput, b + ivec2(x, y), 0).xy;
  fragColor = vec4(s, 0.0, 1.0);
}`;

export const AE_ADAPT_FRAG = /* glsl */ `
uniform sampler2D tSum;      // 1x1: (sum w*logL, sum w)
uniform sampler2D tPrev;     // 1x1: r = adapted log2 lum
uniform float uUp;           // adaptation blend when brightening
uniform float uDown;
uniform float uReset;
uniform float uKeyLog;       // log2 of the target mid-grey after pipeline.exposure
uniform float uPipeLog;      // log2(pipeline.exposure)
uniform float uStrength;
uniform float uComp;
uniform vec2 uEv;            // min/max EV correction
out vec4 fragColor;
void main() {
  vec2 s = texelFetch(tSum, ivec2(0), 0).xy;
  float target = s.x / max(s.y, 1e-4);
  float prev = texelFetch(tPrev, ivec2(0), 0).r;
  float a = uReset > 0.5 ? target : mix(prev, target, target > prev ? uUp : uDown);
  float ev = clamp(uStrength * (uKeyLog - a - uPipeLog) + uComp, uEv.x, uEv.y);
  fragColor = vec4(a, exp2(ev), ev, 1.0);
}`;

// ---------------------------------------------------------------------------------------------
// 7. Anamorphic streak (horizontal-only bloom of bright highlights)
// ---------------------------------------------------------------------------------------------
export const STREAK_PREFILTER_FRAG = GLSL_COMMON + /* glsl */ `
uniform sampler2D tInput;
uniform vec2 uTexel;     // 1 / source res
uniform float uThreshold;
out vec4 fragColor;
void main() {
  // 4 source rows -> 1 (the streak target is 1/4 height), 2 columns -> 1
  vec3 c = vec3(0.0);
  for (int y = 0; y < 4; y++) for (int x = 0; x < 2; x++) {
    vec3 s = texture(tInput, vUv + (vec2(x, y) - vec2(0.5, 1.5)) * uTexel).rgb;
    float l = luminance(s);
    c += s * max(l - uThreshold, 0.0) / max(l, 1e-4) / (1.0 + l * 0.05);
  }
  fragColor = vec4(c / 8.0, 1.0);
}`;

export const STREAK_BLUR_FRAG = /* glsl */ `
uniform sampler2D tInput;
uniform float uStep;     // in texels of tInput
out vec4 fragColor;
void main() {
  float tx = 1.0 / float(textureSize(tInput, 0).x);
  vec3 c = texture(tInput, vUv).rgb * 0.24;
  c += (texture(tInput, vUv + vec2(tx * uStep, 0.0)).rgb + texture(tInput, vUv - vec2(tx * uStep, 0.0)).rgb) * 0.19;
  c += (texture(tInput, vUv + vec2(tx * uStep * 2.0, 0.0)).rgb + texture(tInput, vUv - vec2(tx * uStep * 2.0, 0.0)).rgb) * 0.12;
  c += (texture(tInput, vUv + vec2(tx * uStep * 3.0, 0.0)).rgb + texture(tInput, vUv - vec2(tx * uStep * 3.0, 0.0)).rgb) * 0.07;
  fragColor = vec4(c, 1.0);
}`;

// ---------------------------------------------------------------------------------------------
// 8. Finish (output res, after bloom): exposure, white balance, grading, CA, vignette, grain
// ---------------------------------------------------------------------------------------------
export const FINISH_FRAG = GLSL_COMMON + /* glsl */ `
uniform sampler2D tInput;
uniform sampler2D tExposure;
uniform sampler2D tStreak;
uniform float uAutoExposure;
uniform float uStreak;
uniform vec3 uStreakTint;
uniform mat3 uWhiteBalance;
uniform vec3 uLift;
uniform vec3 uGammaInv;
uniform vec3 uGain;
uniform float uContrast;
uniform float uSaturation;
uniform float uCA;
uniform float uVignette;
uniform float uVignetteRound;
uniform vec2 uAspect;
uniform float uGrain;
uniform float uGrainSize;
uniform float uFrame;
out vec4 fragColor;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

void main() {
  vec2 uv = vUv;
  vec2 q = uv - 0.5;
  vec3 c;
  if (uCA > 0.0) {
    // lateral chromatic aberration: R and B magnified differently, grows with radius^2
    vec2 o = q * dot(q, q) * uCA;
    c = vec3(texture(tInput, uv - o).r, texture(tInput, uv).g, texture(tInput, uv + o).b);
  } else {
    c = texture(tInput, uv).rgb;
  }
  if (uStreak > 0.0) c += texture(tStreak, uv).rgb * uStreak * uStreakTint;
  if (uAutoExposure > 0.5) c *= texture(tExposure, vec2(0.5)).g;
  c = max(uWhiteBalance * c, 0.0);
  // contrast + saturation around mid grey in log space (keeps HDR intact)
  float L = luminance(c);
  c = max(mix(vec3(L), c, uSaturation), 0.0);
  c = 0.18 * pow(c / 0.18 + 1e-6, vec3(uContrast));
  // lift / gamma / gain (HDR-safe form)
  c = c * uGain + uLift * 0.1;
  c = sign(c) * pow(abs(c), uGammaInv);
  if (uVignette > 0.0) {
    vec2 vq = q * mix(vec2(1.0), uAspect, uVignetteRound);
    float r = dot(vq, vq) * 2.0;
    c *= mix(1.0, pow(max(1.0 - r, 0.0), 1.5) , uVignette);
  }
  if (uGrain > 0.0) {
    vec2 gp = floor(gl_FragCoord.xy / uGrainSize);
    float n = hash12(gp + fract(uFrame * 0.6180339) * 913.0) + hash12(gp * 1.37 + fract(uFrame * 0.7548776) * 517.0) - 1.0;
    float lum = luminance(c);
    // film grain is most visible in the mid tones; scale relative to the signal
    float amp = uGrain * (0.35 + 0.65 * exp(-lum * 2.0));
    c = max(c * (1.0 + n * amp), 0.0) + n * amp * 0.004;
    c = max(c, 0.0);
  }
  fragColor = vec4(c, 1.0);
}`;

// ---------------------------------------------------------------------------------------------
// Debug views (lens.debugView): velocity / reactive / trust
// ---------------------------------------------------------------------------------------------
export const DEBUG_FRAG = /* glsl */ `
uniform sampler2D tMotion;
uniform sampler2D tVel;
uniform int uMode;
uniform vec2 uInRes;
out vec4 fragColor;
void main() {
  ivec2 k = clamp(ivec2(vUv * uInRes), ivec2(0), ivec2(uInRes) - 1);
  vec4 m = texelFetch(tMotion, k, 0);
  float rq = floor(m.w * 0.5);
  vec3 c;
  if (uMode == 1) {
    vec4 v = texelFetch(tVel, k, 0);
    vec2 px = v.xy * uInRes;              // internal pixels per frame
    c = vec3(abs(px) * 0.2, v.w > 0.5 ? 0.5 : 0.0);
  } else if (uMode == 2) c = vec3(rq / 15.0);
  else c = vec3(m.w - 2.0 * rq);
  fragColor = vec4(c, 1.0);
}`;
