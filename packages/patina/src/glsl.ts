/**
 * GLSL for the Patina surface patch. Injected into MeshStandardMaterial / MeshPhysicalMaterial
 * via onBeforeCompile. Everything that changes albedo / roughness / metalness / normal runs
 * BEFORE `#include <normal_fragment_maps>`, so any patch that inserts after that token (Atmos
 * wetness) sees Patina's final surface, and the core G-buffer write at the end of main() too.
 *
 * Texture fetches per pixel on a flat surface (one projection active):
 *   hex tiling 3 taps x 3 textures = 9  (structured "cells" tiling: 3)
 *   macro noise 1 (3D) + streak noise 1 (3D, only on vertical faces with drip > 0)
 *   weathering volume 1 (3D, only inside the baked box)
 *   decals: 1 cell fetch + 3 texelFetch per candidate + 3 per hit + 2 atlas per hit
 * Blend zones between projections run up to 2-3 projections (dynamic branches, rare).
 */

export const SURFACE_VERT_PARS = /* glsl */ `
varying vec3 vPtPos;
varying vec3 vPtNrm;
varying vec3 vPtWPos;
varying vec3 vPtWNrm;
#if PT_SPACE == 1
varying vec3 vPtB0;
varying vec3 vPtB1;
varying vec3 vPtB2;
#endif
#ifdef PT_CURV
attribute vec2 patinaCurv;
varying vec2 vPtCurv;
#endif
`;

export const SURFACE_VERT_MAIN = /* glsl */ `
{
  vec4 ptW = vec4( transformed, 1.0 );
  mat3 ptM = mat3( modelMatrix );
#ifdef USE_BATCHING
  ptW = batchingMatrix * ptW;
  ptM = ptM * mat3( batchingMatrix );
#endif
#ifdef USE_INSTANCING
  ptW = instanceMatrix * ptW;
  ptM = ptM * mat3( instanceMatrix );
#endif
  ptW = modelMatrix * ptW;
  vPtWPos = ptW.xyz;
  vPtWNrm = normalize( ptM * objectNormal );
#if PT_SPACE == 1
  vPtPos = transformed;
  #ifdef USE_INSTANCING
  vPtPos += instanceMatrix[3].xyz * 0.6180339; // per-instance variation in object space
  #endif
  vPtNrm = objectNormal;
  vPtB0 = normalize( ptM[0] );
  vPtB1 = normalize( ptM[1] );
  vPtB2 = normalize( ptM[2] );
#else
  vPtPos = vPtWPos;
  vPtNrm = vPtWNrm;
#endif
#ifdef PT_CURV
  vPtCurv = patinaCurv;
#endif
}
`;

/** Shared by surfaces and hero shaders: globals that live in one uniform object. */
export const GLOBAL_PARS = /* glsl */ `
uniform float ptTime;
uniform float ptRain;
uniform float ptWet;
uniform float ptSurfWet; // Patina-only wetness (patina.wetness); Atmos does its own via ctx.shared
uniform highp sampler3D ptNoise;
`;

export const SURFACE_FRAG_PARS = /* glsl */ `
${GLOBAL_PARS}
varying vec3 vPtPos;
varying vec3 vPtNrm;
varying vec3 vPtWPos;
varying vec3 vPtWNrm;
#if PT_SPACE == 1
varying vec3 vPtB0;
varying vec3 vPtB1;
varying vec3 vPtB2;
#endif
#ifdef PT_CURV
varying vec2 vPtCurv;
#endif

uniform sampler2D ptTexA;   // sRGB albedo + height
uniform sampler2D ptTexB;   // normal.xy, roughness, AO
uniform sampler2D ptTexC;   // wear threshold, feature, metal, tint mask
uniform vec4 ptMeanA;
uniform vec4 ptMeanB;
uniform vec4 ptMeanC;
uniform vec4 ptIntact;      // rgb, roughness of the un-revealed state
uniform vec4 ptIntact2;     // metal, hide multiplier rgb (overlay features)
uniform vec4 ptMap;         // 1/tile (1/m), hexes per tile, blend sharpness, normal strength
uniform vec4 ptLayout;      // cols, rows, stagger K, per-cell tone jitter
uniform vec2 ptRot;         // cos, sin of the mapping rotation
uniform vec3 ptOffset;      // per-material random offset (tile units)
uniform vec3 ptTint;        // live colour of the primary tint layer (linear)
uniform vec3 ptTint2;       // ... secondary layer
uniform vec3 ptTintRef;     // baked reference colour of the primary layer (linear)
uniform vec3 ptTintRef2;    // ... secondary layer
uniform vec4 ptGround;      // parallax depth (uv units per height unit), grazing coverage, 0, 0
uniform vec4 ptWetP;        // per-surface wetness, porosity (darkening), pooling, 0
uniform vec4 ptWearP;       // wear, feature mode, normal hide, macro variation
uniform vec4 ptFade0;       // albedo multiplier / roughness add at wear 0
uniform vec4 ptFade1;       // ... at wear 1
uniform vec4 ptWeather;     // dirt, streaks, moss, dust response
uniform vec4 ptEdge;        // edge-wear reveal, edge lighten, ao strength, roughness scale
uniform vec4 ptMisc;        // ground height (fallback), metal add, roughness bias, tint of the intact state

#if PT_GRIME
uniform highp sampler3D ptGrime;
uniform vec3 ptGrimeMin;
uniform vec3 ptGrimeInv;
uniform vec4 ptGrimeCal;    // flat-near baseline, flat-far baseline, max height (m), voxel (m)
#endif

#if PT_DECALS
uniform highp sampler2D ptDecalData;   // RGBA32F, 5 texels per decal, 256 decals per row
uniform highp sampler2D ptDecalCells;  // RGBA32F per grid cell: offset, count
uniform highp sampler2D ptDecalIdx;    // R32F index list, 1024 per row
uniform sampler2D ptDecalA;            // atlas: sRGB albedo + alpha
uniform sampler2D ptDecalB;            // atlas: normal.xy, roughness, metal
uniform vec4 ptDecalGrid;              // minX, minZ, 1/cell, gridW
uniform vec4 ptDecalGrid2;             // gridH, enabled, atlas slots per row, 0
#endif

float ptAO = 1.0;

struct PtS { vec4 a; vec4 b; vec4 c; };

vec4 ptHash4( ivec2 p ) {
  uvec2 q = uvec2( p ) * uvec2( 1597334673u, 3812015801u );
  uint n = ( q.x ^ q.y ) * 1597334673u;
  uvec4 r = uvec4( n, n * 16807u, n * 48271u, n * 69621u );
  return vec4( r >> 8u ) * ( 1.0 / 16777216.0 );
}

PtS ptFetch( vec2 uv, vec2 dx, vec2 dy ) {
  PtS s;
  s.a = textureGrad( ptTexA, uv, dx, dy );
  s.b = textureGrad( ptTexB, uv, dx, dy );
  s.c = textureGrad( ptTexC, uv, dx, dy );
  // normal -> "negative slope" (dh/du, dh/dv with sign flipped), exact for a height field
  vec2 n = s.b.xy * 2.0 - 1.0;
  float z = sqrt( max( 1.0 - dot( n, n ), 0.0 ) );
  s.b.xy = n / max( z, 0.15 );
  return s;
}

// --- hex tiling (Mikkelsen 2022) with variance-preserving blending (Burley 2019) ------------
// Each hexagon of the triangle grid carries a random offset (and rotation for isotropic
// materials). The 3 taps are blended with sharpened barycentric weights, then re-centred on the
// known texture mean and rescaled by 1/sqrt(sum w^2): contrast does not wash out in the blend.
void ptTriGrid( vec2 st, out vec3 w, out ivec2 v1, out ivec2 v2, out ivec2 v3 ) {
  st *= 3.4641016;
  vec2 sk = vec2( st.x - 0.57735027 * st.y, 1.15470054 * st.y );
  ivec2 base = ivec2( floor( sk ) );
  vec3 t = vec3( fract( sk ), 0.0 );
  t.z = 1.0 - t.x - t.y;
  float s = step( 0.0, -t.z );
  float s2 = 2.0 * s - 1.0;
  w = vec3( -t.z * s2, s - t.y * s2, s - t.x * s2 );
  int is = int( s );
  v1 = base + ivec2( is, is );
  v2 = base + ivec2( is, 1 - is );
  v3 = base + ivec2( 1 - is, is );
}

PtS ptTap( vec2 uv, vec2 dx, vec2 dy, ivec2 v ) {
  vec4 h = ptHash4( v );
#if PT_TILING == 2
  // offsets quantised to the structure period along u (corrugation stays coherent), no rotation
  vec2 off = vec2( floor( h.x * ptLayout.x ) / ptLayout.x, h.y );
  return ptFetch( uv + off, dx, dy );
#elif PT_TILING == 4
  // offsets along u only (bedded rock: layers stay continuous), no rotation
  return ptFetch( uv + vec2( h.x, 0.0 ), dx, dy );
#else
  vec2 off = h.xy;
  #if PT_ROTATE
  float a = h.z * 6.2831853;
  float c = cos( a ), sn = sin( a );
  mat2 R = mat2( c, sn, -sn, c );
  PtS s = ptFetch( R * uv + off, R * dx, R * dy );
  s.b.xy = s.b.xy * R; // slopes back to the un-rotated frame (R^T)
  return s;
  #else
  return ptFetch( uv + off, dx, dy );
  #endif
#endif
}

PtS ptHex( vec2 uv, vec2 dx, vec2 dy ) {
  vec3 w; ivec2 v1, v2, v3;
  ptTriGrid( uv * ptMap.y, w, v1, v2, v3 );
  w = pow( max( w, 0.0 ), vec3( ptMap.z ) );
  w /= dot( w, vec3( 1.0 ) );
  PtS s1 = ptTap( uv, dx, dy, v1 );
  PtS s2 = ptTap( uv, dx, dy, v2 );
  PtS s3 = ptTap( uv, dx, dy, v3 );
  float k = inversesqrt( dot( w, w ) );
  PtS o;
  o.a = clamp( ptMeanA + ( w.x * ( s1.a - ptMeanA ) + w.y * ( s2.a - ptMeanA ) + w.z * ( s3.a - ptMeanA ) ) * k, 0.0, 1.0 );
  o.b.zw = clamp( ptMeanB.zw + ( w.x * ( s1.b.zw - ptMeanB.zw ) + w.y * ( s2.b.zw - ptMeanB.zw ) + w.z * ( s3.b.zw - ptMeanB.zw ) ) * k, 0.0, 1.0 );
  o.b.xy = ( w.x * s1.b.xy + w.y * s2.b.xy + w.z * s3.b.xy ) * k;
  o.c = clamp( ptMeanC + ( w.x * ( s1.c - ptMeanC ) + w.y * ( s2.c - ptMeanC ) + w.z * ( s3.c - ptMeanC ) ) * k, 0.0, 1.0 );
  return o;
}

// --- structured materials: per-cell random source cell (1 tap) ------------------------------
// Bricks, tiles, planks, pavers: the destination cell (row r, column c with stagger) reads a
// random source cell of the tile, mapped through cell-local coordinates. Cells never blend, so
// joints stay crisp; no two neighbours repeat the same pattern.
PtS ptCells( vec2 uv, vec2 dx, vec2 dy ) {
  float cols = ptLayout.x, rows = ptLayout.y, K = ptLayout.z;
  float r = floor( uv.y * rows );
  float cu = uv.x * cols + fract( r * K );
  float c = floor( cu );
  vec2 loc = vec2( fract( cu ), fract( uv.y * rows ) );
  vec4 h = ptHash4( ivec2( int( c ), int( r ) ) );
  float rs = floor( h.x * rows ), cs = floor( h.y * cols );
  vec2 src = vec2( ( cs + loc.x - fract( rs * K ) ) / cols, ( rs + loc.y ) / rows );
  PtS s = ptFetch( src, dx, dy );
  s.a.rgb *= 1.0 + ( h.z - 0.5 ) * ptLayout.w;
  return s;
}

PtS ptSample( vec2 uv, vec2 dx, vec2 dy ) {
#if PT_TILING == 1
  return ptCells( uv, dx, dy );
#elif PT_TILING == 3
  return ptFetch( uv, dx, dy );
#else
  return ptHex( uv, dx, dy );
#endif
}

#if PT_POM
// height only (texA.a) with the same stochastic tiling as ptSample: used by the parallax march
float ptTapH( vec2 uv, vec2 dx, vec2 dy, ivec2 v ) {
  vec4 h = ptHash4( v );
#if PT_TILING == 2
  return textureGrad( ptTexA, uv + vec2( floor( h.x * ptLayout.x ) / ptLayout.x, h.y ), dx, dy ).a;
#elif PT_TILING == 4
  return textureGrad( ptTexA, uv + vec2( h.x, 0.0 ), dx, dy ).a;
#elif PT_ROTATE
  float a = h.z * 6.2831853;
  float c = cos( a ), sn = sin( a );
  mat2 R = mat2( c, sn, -sn, c );
  return textureGrad( ptTexA, R * uv + h.xy, R * dx, R * dy ).a;
#else
  return textureGrad( ptTexA, uv + h.xy, dx, dy ).a;
#endif
}
float ptHeight( vec2 uv, vec2 dx, vec2 dy ) {
#if PT_TILING == 1
  return ptCells( uv, dx, dy ).a.a;
#elif PT_TILING == 3
  return textureGrad( ptTexA, uv, dx, dy ).a;
#else
  vec3 w; ivec2 v1, v2, v3;
  ptTriGrid( uv * ptMap.y, w, v1, v2, v3 );
  w = pow( max( w, 0.0 ), vec3( ptMap.z ) );
  w /= dot( w, vec3( 1.0 ) );
  float m = ptMeanA.a;
  float d = w.x * ( ptTapH( uv, dx, dy, v1 ) - m ) + w.y * ( ptTapH( uv, dx, dy, v2 ) - m ) + w.z * ( ptTapH( uv, dx, dy, v3 ) - m );
  return clamp( m + d * inversesqrt( dot( w, w ) ), 0.0, 1.0 );
#endif
}
// Parallax occlusion march along the view ray through the height layer (reference plane = mean
// height, so the average surface stays on the geometry). Adaptive: the step count follows the
// on-screen parallax extent in pixels, and the effect fades out below ~1 px (far / steep views
// cost nothing). vt: view direction in uv units (tangential), vn: along the height axis.
vec2 ptPom( vec2 uv, vec2 dx, vec2 dy, vec2 vt, float vn, out float fade ) {
  vec2 total = vt / max( vn, 0.1 ) * ptGround.x;
  float px = length( total ) / max( max( length( dx ), length( dy ) ), 1e-7 );
  fade = smoothstep( 0.6, 2.0, px );
  if ( fade <= 0.0 ) return uv;
  float n = clamp( px * 0.6, 4.0, 20.0 );
  float st = 1.0 / n;
  vec2 p = uv + total * ( 1.0 - ptMeanA.a );
  float z = 1.0, zp = 1.0;
  float h = ptHeight( p, dx, dy ), hp = h;
  for ( int i = 0; i < 20; i++ ) {
    if ( h >= z || float( i ) >= n ) break;
    zp = z; hp = h;
    z -= st;
    p -= total * st;
    h = ptHeight( p, dx, dy );
  }
  float d0 = hp - zp, d1 = h - z;
  float t = ( d1 >= 0.0 && d0 < 0.0 ) ? d0 / ( d0 - d1 ) : 1.0;
  vec2 hit = p + total * st * ( 1.0 - t );
  return mix( uv, hit, fade );
}
#endif

vec3 ptSoftLight( vec3 base, vec3 blend, float amt ) {
  return mix( base, base * blend * 2.0, amt );
}
`;

/**
 * Main surface block. Inserted right BEFORE `#include <normal_fragment_maps>`: `normal`,
 * `diffuseColor`, `roughnessFactor`, `metalnessFactor`, `faceDirection` exist here.
 */
export const SURFACE_FRAG_MAIN = /* glsl */ `
{
  // ---------------- mapping space -----------------
  vec3 nM = normalize( vPtNrm );
#ifdef DOUBLE_SIDED
  nM *= faceDirection;
#endif
  vec3 nW = normalize( vPtWNrm );
#ifdef DOUBLE_SIDED
  nW *= faceDirection;
#endif
  vec3 P = vPtPos * ptMap.x + ptOffset;
  vec3 dPx = dFdx( P ), dPy = dFdy( P );
  mat2 Rm = mat2( ptRot.x, ptRot.y, -ptRot.y, ptRot.x );
  vec3 wp = abs( nM );
#if PT_PROJ == 1
  wp = vec3( 0.0, 1.0, 0.0 );
#else
  wp = pow( wp, vec3( 6.0 ) );
  wp /= dot( wp, vec3( 1.0 ) );
  wp = max( wp - 0.02, 0.0 );
  wp /= dot( wp, vec3( 1.0 ) );
#endif
  PtS S;
  S.a = vec4( 0.0 ); S.b = vec4( 0.0 ); S.c = vec4( 0.0 );
  vec3 pert = vec3( 0.0 );
  // X projection: u along z, v along y (walls facing +-X read upright)
  if ( wp.x > 0.0 ) {
    PtS s = ptSample( Rm * P.zy, Rm * dPx.zy, Rm * dPy.zy );
    vec2 t = s.b.xy * Rm;
    S.a += s.a * wp.x; S.b.zw += s.b.zw * wp.x; S.c += s.c * wp.x;
    pert += wp.x * vec3( 0.0, t.y, t.x );
  }
  // Y projection: u along x, v along z
  float pomFade = 0.0;
  if ( wp.y > 0.0 ) {
    vec2 uvY = Rm * P.xz, dxY = Rm * dPx.xz, dyY = Rm * dPy.xz;
#if PT_POM
    {
      vec3 V = normalize( cameraPosition - vPtWPos );
  #if PT_SPACE == 1
      V = vec3( dot( V, vPtB0 ), dot( V, vPtB1 ), dot( V, vPtB2 ) );
  #endif
      if ( nM.y > 0.5 && V.y > 0.02 ) uvY = ptPom( uvY, dxY, dyY, Rm * V.xz, V.y, pomFade );
    }
#endif
    PtS s = ptSample( uvY, dxY, dyY );
    vec2 t = s.b.xy * Rm;
    S.a += s.a * wp.y; S.b.zw += s.b.zw * wp.y; S.c += s.c * wp.y;
    pert += wp.y * vec3( t.x, 0.0, t.y );
  }
  // Z projection: u along x, v along y
  if ( wp.z > 0.0 ) {
    PtS s = ptSample( Rm * P.xy, Rm * dPx.xy, Rm * dPy.xy );
    vec2 t = s.b.xy * Rm;
    S.a += s.a * wp.z; S.b.zw += s.b.zw * wp.z; S.c += s.c * wp.z;
    pert += wp.z * vec3( t.x, t.y, 0.0 );
  }
  vec3 alb = S.a.rgb;
  float h01 = S.a.a;
  float rough = S.b.z;
  float ao = S.b.w;
  float wearT = S.c.x, feat = S.c.y, metal = S.c.z, tintM = S.c.w;
  float hl = h01 - ptMeanA.a;
#if PT_POM
  // far field: at grazing views the tall layer (blades, stones) hides what lies between them.
  // Near the camera the parallax march resolves that per pixel; further away it is statistical.
  {
    float gz = 1.0 - abs( dot( normalize( cameraPosition - vPtWPos ), nW ) );
    float cov = ptGround.y * smoothstep( 0.45, 0.97, gz ) * ( 1.0 - pomFade * 0.7 );
    alb = mix( alb, ptTintRef, cov * 0.8 );
    tintM = mix( tintM, 1.0, cov );
    ao = mix( ao, 1.0, cov * 0.7 );
  }
#endif

  // ---------------- macro variation (one 3D fetch, no projection) ---------
  vec4 mac = texture( ptNoise, vPtWPos * 0.061 );
  float macV = ( mac.r - 0.5 ) * 1.4 + ( mac.g - 0.5 ) * 0.6;

  // ---------------- geometric signals ------------------------------------------
  float crev = 0.0, occFar = 0.0, drip = 0.0, convex = 0.0;
  float hgt = vPtWPos.y - ptMisc.x;
#if PT_GRIME
  {
    vec3 gp = ( vPtWPos + nW * ptGrimeCal.w * 0.6 - ptGrimeMin ) * ptGrimeInv;
    if ( all( greaterThan( gp, vec3( 0.0 ) ) ) && all( lessThan( gp, vec3( 1.0 ) ) ) ) {
      vec4 g = texture( ptGrime, gp );
      crev = clamp( ( g.r - ptGrimeCal.x ) / ( 1.0 - ptGrimeCal.x ) * 2.2, 0.0, 1.0 );
      convex = clamp( ( ptGrimeCal.x - g.r ) / ptGrimeCal.x * 3.0, 0.0, 1.0 );
      occFar = clamp( ( g.g - ptGrimeCal.y ) / ( 1.0 - ptGrimeCal.y ) * 1.6, 0.0, 1.0 );
      drip = g.b;
      hgt = g.a * ptGrimeCal.z;
    }
  }
#endif
#ifdef PT_CURV
  convex = max( convex, vPtCurv.x );
  crev = max( crev, vPtCurv.y );
#endif
  float up = nW.y;
  float vert = 1.0 - abs( up );

  // ---------------- intrinsic wear: features revealed by local wear -----------------
  float W = clamp( ptWearP.x * ( 0.45 + 1.1 * mac.g ) + convex * ptEdge.x * ptWearP.x, 0.0, 1.0 );
  float aaW = 0.04 + fwidth( wearT );
  float rev = feat * smoothstep( wearT - aaW, wearT + aaW, W );
  float hide = max( feat - rev, 0.0 );
  tintM = mix( tintM, ptMisc.w, hide * ( 1.0 - ptWearP.y ) );
  vec3 hidden = ptWearP.y > 0.5 ? alb * ptIntact2.yzw : ptIntact.rgb;
  alb = mix( alb, hidden, hide );
  rough = mix( rough, ptIntact.a, hide * ( 1.0 - ptWearP.y ) );
  metal = mix( metal, ptIntact2.x, hide * ( 1.0 - ptWearP.y ) );
  ao = mix( ao, 1.0, hide * 0.7 );
  float nHide = 1.0 - hide * ptWearP.z;
  // ageing of the base layer (fresh <-> weathered)
  float Wf = clamp( ptWearP.x * ( 0.7 + 0.6 * mac.g ), 0.0, 1.0 );
  alb *= mix( ptFade0.rgb, ptFade1.rgb, Wf );
  rough += mix( ptFade0.w, ptFade1.w, Wf );
  // live tints: the texel is modelled as reference colour x variation, where the reference is the
  // mix of the two layer colours by the tint mask; the live colour replaces the reference. Exact
  // for pure layers, and mixed texels (anti-aliased edges, mips) blend the colours instead of
  // multiplying one layer's ratio onto the other (no pink fringes, no blow-up on dark references).
  alb *= mix( ptTint2, ptTint, tintM ) / max( mix( ptTintRef2, ptTintRef, tintM ), vec3( 0.004 ) );
  alb = min( alb, vec3( 0.95 ) );
  // macro variation: brightness, a touch of hue, roughness
  alb *= 1.0 + macV * 0.22 * ptWearP.w;
  alb *= mix( vec3( 1.0 ), vec3( 1.04, 1.0, 0.94 ), clamp( ( mac.b - 0.5 ) * 2.0, -1.0, 1.0 ) * 0.5 * ptWearP.w );
  rough += macV * 0.07 * ptWearP.w;
  // cavity darkening (part of the baked AO goes into albedo so it survives GI replacing ambient)
  alb *= mix( 1.0, ao, 0.35 * ptEdge.z );

  // ---------------- weathering that follows geometry -----------------------------
  float Wg = ptWearP.x;
  if ( Wg > 0.001 ) {
    float spot = 0.55 + 0.9 * mac.a;
    // crevices / contact shadows / splash band where walls meet the ground
    float band = vert * ( 1.0 - smoothstep( 0.02, 0.28 + 0.4 * mac.g, hgt ) );
    float dirt = ( crev * 0.85 + occFar * 0.4 + band * 0.75 ) * spot;
    dirt = clamp( dirt * Wg * ptWeather.x * 1.4 - hl * 1.5, 0.0, 1.0 );
    alb = mix( alb, alb * vec3( 0.5, 0.46, 0.41 ), dirt * 0.85 );
    rough = mix( rough, max( rough, 0.88 ), dirt * 0.6 );
    // streaks running down from ledges / wall tops (vertically stretched noise)
    if ( drip * vert > 0.01 ) {
      float sn = texture( ptNoise, vec3( vPtWPos.x * 1.9, vPtWPos.y * 0.07, vPtWPos.z * 1.9 ) ).g;
      float st = vert * drip * smoothstep( 0.42, 0.72, sn + drip * 0.25 ) * Wg * ptWeather.y;
      alb *= 1.0 - 0.5 * st;
      alb = mix( alb, alb * vec3( 1.0, 0.93, 0.82 ), st );
      rough = mix( rough, rough * 0.85, st );
    }
    // damp + moss: low down, in crevices, on sheltered up-facing spots
    float low = 1.0 - smoothstep( 0.0, 0.45 + 0.5 * mac.r, hgt );
    float damp = low * ( 0.5 + 0.5 * vert ) + crev * 0.6 + max( up, 0.0 ) * occFar * 0.6;
    alb *= 1.0 - 0.28 * clamp( damp, 0.0, 1.0 ) * Wg * ptWeather.z;
    float moss = clamp( ( damp * ( 0.25 + mac.a * 1.1 ) - ( 1.0 - Wg ) * 1.15 ) * 2.5 - hl * 4.0, 0.0, 1.0 ) * ptWeather.z;
    vec3 mossC = mix( vec3( 0.035, 0.06, 0.018 ), vec3( 0.09, 0.11, 0.03 ), mac.b );
    alb = mix( alb, mossC, moss * 0.9 );
    rough = mix( rough, 0.92, moss );
    nHide *= 1.0 - moss * 0.6;
    metal *= 1.0 - moss;
    // dust settles on up-facing, sheltered surfaces
    float dust = smoothstep( 0.55, 0.92, up ) * Wg * ptWeather.w * ( 0.35 + 0.65 * occFar ) * smoothstep( 0.25, 0.75, mac.g + hl * 2.0 );
    alb = mix( alb, vec3( 0.36, 0.33, 0.29 ), dust * 0.55 );
    rough = mix( rough, 0.95, dust * 0.7 );
    metal *= 1.0 - dust;
    // abraded convex edges are lighter
    alb = mix( alb, min( alb * 1.35 + 0.015, vec3( 1.0 ) ), convex * Wg * ptEdge.y );
  }
  ptAO = ao * ( 1.0 - min( crev * 0.55 + occFar * 0.35, 0.8 ) );

  // ---------------- perturbed normal (mapping space -> world) ----------------
  vec3 nMp = normalize( nM + pert * ( ptMap.w * nHide ) );
#if PT_SPACE == 1
  vec3 nWp = normalize( mat3( vPtB0, vPtB1, vPtB2 ) * nMp );
#else
  vec3 nWp = nMp;
#endif

#if PT_DECALS
  // ---------------- decals: clustered world-space boxes -----------------------
  if ( ptDecalGrid2.y > 0.5 ) {
    vec2 gc = ( vPtWPos.xz - ptDecalGrid.xy ) * ptDecalGrid.z;
    if ( gc.x >= 0.0 && gc.y >= 0.0 && gc.x < ptDecalGrid.w && gc.y < ptDecalGrid2.x ) {
      vec4 cell = texelFetch( ptDecalCells, ivec2( gc ), 0 );
      int off = int( cell.x ), cnt = int( cell.y );
      vec3 dWx = dFdx( vPtWPos ), dWy = dFdy( vPtWPos );
      for ( int k = 0; k < 48; k++ ) {
        if ( k >= cnt ) break;
        int li = off + k;
        int di = int( texelFetch( ptDecalIdx, ivec2( li & 1023, li >> 10 ), 0 ).r );
        ivec2 base = ivec2( ( di & 255 ) * 5, di >> 8 );
        vec4 r0 = texelFetch( ptDecalData, base, 0 );
        vec4 r1 = texelFetch( ptDecalData, base + ivec2( 1, 0 ), 0 );
        vec4 r2 = texelFetch( ptDecalData, base + ivec2( 2, 0 ), 0 );
        vec3 lp = vec3( dot( r0.xyz, vPtWPos ) + r0.w, dot( r1.xyz, vPtWPos ) + r1.w, dot( r2.xyz, vPtWPos ) + r2.w );
        if ( any( greaterThan( abs( lp ), vec3( 0.5 ) ) ) ) continue;
        vec4 r3 = texelFetch( ptDecalData, base + ivec2( 3, 0 ), 0 );
        vec4 r4 = texelFetch( ptDecalData, base + ivec2( 4, 0 ), 0 );
        vec3 zAx = normalize( r2.xyz );
        float facing = smoothstep( 0.2, 0.55, dot( nW, zAx ) );
        float fz = 1.0 - smoothstep( 0.3, 0.5, abs( lp.z ) );
        float slot = r3.x, kind = r3.y;
        float spr = ptDecalGrid2.z;
        vec2 sOrg = vec2( mod( slot, spr ), floor( slot / spr ) ) / spr;
        vec2 duv = clamp( lp.xy + 0.5, 0.004, 0.996 );
        vec2 auv = sOrg + duv / spr;
        vec2 gx = vec2( dot( r0.xyz, dWx ), dot( r1.xyz, dWx ) ) / spr;
        vec2 gy = vec2( dot( r0.xyz, dWy ), dot( r1.xyz, dWy ) ) / spr;
        vec4 A = textureGrad( ptDecalA, auv, gx, gy );
        vec4 B = textureGrad( ptDecalB, auv, gx, gy );
        float a = A.a * r3.z * facing * fz;
        if ( kind > 0.5 && kind < 1.5 ) {
          // road paint: thin layer that wears off the high points of the surface first
          float wn = texture( ptNoise, vPtWPos * 1.7 ).b * 0.6 + texture( ptNoise, vPtWPos * 0.23 ).g * 0.6;
          float keep = smoothstep( r3.w - 0.08, r3.w + 0.08, wn + 0.55 - hl * 3.0 );
          a *= keep;
          alb = mix( alb, r4.rgb * mix( 0.9, 1.05, wn ), a );
          rough = mix( rough, r4.a, a );
          metal *= 1.0 - a;
          nHide = 1.0;
          nWp = normalize( mix( nWp, normalize( nW + ( nWp - nW ) * 0.55 ), a ) );
        } else if ( kind > 1.5 && kind < 2.5 ) {
          // puddle: dark wet bed, near-mirror flat water
          alb *= 1.0 - 0.55 * a;
          rough = mix( rough, 0.03, a );
          nWp = normalize( mix( nWp, nW, a ) );
        } else {
          vec2 tn = ( B.xy * 2.0 - 1.0 ) * r3.w;
          vec3 xAx = normalize( r0.xyz ), yAx = normalize( r1.xyz );
          vec3 dn = normalize( nWp + ( xAx * tn.x + yAx * tn.y ) * a );
          if ( kind > 2.5 ) {
            // multiply: keeps the underlying texture detail (stains, cracks, tyre marks)
            alb *= mix( vec3( 1.0 ), A.rgb * r4.rgb * 2.0, a );
            rough = mix( rough, B.z, a * 0.7 );
          } else {
            alb = mix( alb, A.rgb * r4.rgb, a );
            rough = mix( rough, B.z, a );
            metal = mix( metal, B.w, a );
          }
          nWp = dn;
        }
      }
    }
  }
#endif

  float wetS = max( ptSurfWet, ptWetP.x );
  if ( wetS > 0.001 ) {
    // porous darkening, glossy film, standing water in low spots of up-facing surfaces.
    // ptWetP.y = porosity (sand / soil darken a lot), ptWetP.z = how readily water pools.
    float up = smoothstep( 0.6, 0.95, nWp.y );
    float pool = up * smoothstep( 0.0, 0.25, ( wetS * 0.35 - hl * 1.5 + ( mac.b - 0.5 ) * 0.6 ) * ptWetP.z + ( ptWetP.z - 1.0 ) * 0.3 );
    float dk = 0.55 + 0.45 * dot( alb, vec3( 0.2126, 0.7152, 0.0722 ) );
    alb *= mix( 1.0, mix( 1.0, dk, ptWetP.y ), wetS );
    rough = mix( rough, rough * mix( 0.7, 0.35, ptWetP.y ), wetS );
    rough = mix( rough, 0.03, pool );
    alb *= 1.0 - 0.25 * pool;
    nWp = normalize( mix( nWp, nW, pool ) );
  }
  diffuseColor.rgb *= alb;
  roughnessFactor = clamp( rough * ptEdge.w + ptMisc.z, 0.02, 1.0 );
  metalnessFactor = clamp( metalnessFactor + metal + ptMisc.y, 0.0, 1.0 );
  normal = normalize( mat3( viewMatrix ) * nWp );
}
`;

export const SURFACE_AO = /* glsl */ `
  reflectedLight.indirectDiffuse *= ptAO;
#if defined( STANDARD )
  reflectedLight.indirectSpecular *= mix( 1.0, ptAO, 0.6 );
#endif
`;
