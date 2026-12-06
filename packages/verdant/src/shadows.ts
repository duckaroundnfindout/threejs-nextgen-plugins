/**
 * Sun shadows for Verdant content:
 *  - Horizon map: for every terrain texel, the height above the ground at which the sun becomes
 *    visible (and the distance to the occluder, for penumbra width), found by marching the
 *    height mip pyramid towards the sun. Works for anything standing on the terrain (grass,
 *    canopies, user objects via `verdant.patchMaterial`). Rebuilt in strips over 4 frames when the
 *    sun moves.
 *  - Vegetation shadow map: one orthographic depth map around the camera, rendered from a caster
 *    set (LOD1 meshes near, sun-facing impostors further out) that is independent of the view
 *    frustum, so trees behind the camera still cast into view.
 */
import {
  DepthTexture,
  FloatType,
  HalfFloatType,
  LessEqualCompare,
  LinearFilter,
  Matrix4,
  MirroredRepeatWrapping,
  NearestFilter,
  OrthographicCamera,
  RGFormat,
  Vector3,
  Vector4,
  WebGLRenderTarget,
  type WebGLRenderer,
} from 'three';
import { FullscreenPass } from '@threejs-nextgen/core';
import { VD_COMMON } from './glsl';
import type { SharedUniforms, QualitySettings } from './shared';
import type { Forest } from './forest';
import type { TerrainMesh } from './terrain';

const HORIZON_FRAG = /* glsl */ `
${VD_COMMON}
uniform vec3 uSun;
uniform float uSteps;
out vec4 fragColor;
void main() {
  float S = vdTerrain.x, n = vdTerrain.z, d = vdTerrain.y;
  vec2 xz = (vUv - 0.5 / n) * S - S * 0.5;
  float h0 = vdHeight(xz);
  float hl = length(uSun.xz);
  if (uSun.y <= 0.0) { fragColor = vec4(1e4, 0.0, 0.0, 1.0); return; }
  if (hl < 1e-4) { fragColor = vec4(-1e4, 0.0, 0.0, 1.0); return; }
  vec2 dir = uSun.xz / hl;
  float tanE = uSun.y / hl;
  float best = -1e4, bestT = 0.0;
  float t = d * 0.75;
  for (int i = 0; i < 128; i++) {
    if (float(i) >= uSteps) break;
    vec2 p = xz + dir * t;
    if (abs(p.x) > S * 0.5 || abs(p.y) > S * 0.5) break;
    int lvl = int(clamp(log2(max(t * 0.05, d) / d), 0.0, vdTerrain.w));
    float v = vdHeightLvl(p, lvl) - t * tanE;
    if (v > best) { best = v; bestT = t; }
    t = t * 1.055 + d * 0.25;
  }
  fragColor = vec4(clamp(best - h0, -2000.0, 2000.0), bestT, 0.0, 1.0);
}`;

export class Shadows {
  readonly horizon: [WebGLRenderTarget, WebGLRenderTarget];
  private front = 0;
  private strip = -1;
  private readonly strips = 4;
  private readonly pass: FullscreenPass;
  private readonly bakedSun = new Vector3(0, -1, 0);
  private readonly pendingSun = new Vector3();
  shadowTarget: WebGLRenderTarget | null;
  private pendingResize: WebGLRenderTarget | null = null;
  readonly shadowCamera = new OrthographicCamera(-1, 1, 1, -1, 1, 6000);
  private readonly lastCenter = new Vector3(1e9, 0, 0);
  private readonly lastSun = new Vector3();
  private readonly center = new Vector3();
  private readonly fwd = new Vector3();
  private readonly toLight = new Matrix4();
  horizonEnabled = true;
  vegetationEnabled = true;
  /** penumbra softness multiplier */
  softness = 1;
  stats = { horizonBakes: 0, shadowMs: 0 };

  constructor(private shared: SharedUniforms, private q: QualitySettings, private terrain: TerrainMesh) {
    this.horizon = [this.mkHorizon(q.horizonRes), this.mkHorizon(q.horizonRes)];
    this.pass = new FullscreenPass({ fragmentShader: HORIZON_FRAG, uniforms: { ...shared.u, uSun: { value: new Vector3() }, uSteps: { value: q.horizonRes >= 1024 ? 112 : 80 } } });
    this.shadowTarget = this.mkShadow(q.shadowRes);
  }

  private mkHorizon(hr: number): WebGLRenderTarget {
    return new WebGLRenderTarget(hr, hr, { type: HalfFloatType, format: RGFormat, depthBuffer: false, generateMipmaps: false, minFilter: LinearFilter, magFilter: LinearFilter, wrapS: MirroredRepeatWrapping, wrapT: MirroredRepeatWrapping });
  }

  private mkShadow(res: number): WebGLRenderTarget | null {
    if (res <= 0) { this.shared.u.vdShadowMap.value = null; return null; }
    const dt = new DepthTexture(res, res, FloatType);
    dt.compareFunction = LessEqualCompare;
    dt.minFilter = dt.magFilter = LinearFilter;
    const t = new WebGLRenderTarget(res, res, { depthBuffer: true, depthTexture: dt, generateMipmaps: false, minFilter: NearestFilter, magFilter: NearestFilter });
    this.shared.u.vdShadowMap.value = dt;
    return t;
  }

  /** Reallocate targets after a quality change (horizon map is rebuilt progressively). */
  applyQuality(): void {
    const q = this.q;
    if (this.horizon[0].width !== q.horizonRes) {
      // keep showing the old map until the new one is complete
      const keep = this.horizon[this.front];
      this.horizon[1 - this.front].dispose();
      this.horizon[1 - this.front] = this.mkHorizon(q.horizonRes);
      this.pendingResize = keep;
      this.strip = -1;
      this.bakedSun.set(0, -1, 0);
      this.pass.uniforms.uSteps.value = q.horizonRes >= 1024 ? 112 : 80;
    }
    const cur = this.shadowTarget?.width ?? 0;
    if (cur !== q.shadowRes) {
      this.shadowTarget?.depthTexture?.dispose();
      this.shadowTarget?.dispose();
      this.shadowTarget = this.mkShadow(q.shadowRes);
      this.lastCenter.set(1e9, 0, 0);
    }
  }

  /** Progressive horizon rebuild; call once per frame with the current sun direction. */
  updateHorizon(renderer: WebGLRenderer, sun: Vector3): void {
    const info = this.shared.u.vdShadowInfo.value as Vector4;
    info.x = this.horizonEnabled ? 1 : 0;
    (this.shared.u.vdShadowInfo2.value as Vector4).w = this.softness;
    if (!this.horizonEnabled) return;
    if (this.strip < 0) {
      if (sun.angleTo(this.bakedSun) < 0.0015 && this.stats.horizonBakes > 0) return;
      this.pendingSun.copy(sun);
      this.strip = 0;
    }
    const back = this.horizon[1 - this.front];
    const hr = this.q.horizonRes;
    const h = hr / this.strips;
    (this.pass.uniforms.uSun.value as Vector3).copy(this.pendingSun);
    back.viewport.set(0, this.strip * h, hr, h);
    back.scissor.set(0, this.strip * h, hr, h);
    back.scissorTest = true;
    this.pass.render(renderer, back);
    back.scissorTest = false;
    back.viewport.set(0, 0, hr, hr);
    this.strip++;
    if (this.strip >= this.strips) {
      this.strip = -1;
      this.front = 1 - this.front;
      this.bakedSun.copy(this.pendingSun);
      this.shared.u.vdHorizonTex.value = this.horizon[this.front].texture;
      if (this.pendingResize) {
        // finish a resolution change: the other buffer still has the old size
        const i = 1 - this.front;
        if (this.horizon[i] === this.pendingResize) { this.horizon[i].dispose(); this.horizon[i] = this.mkHorizon(this.q.horizonRes); }
        this.pendingResize = null;
        this.strip = -1;
        this.bakedSun.set(0, -1, 0);
      }
      this.stats.horizonBakes++;
      if (this.stats.horizonBakes === 1) {
        // first bake: fill the other buffer too so the first swap is seamless
        this.strip = -1;
      }
    }
  }

  /** Force a complete horizon rebuild now (e.g. after a sun jump). */
  bakeHorizonNow(renderer: WebGLRenderer, sun: Vector3): void {
    this.strip = -1;
    this.bakedSun.set(0, -1, 0);
    for (let i = 0; i < this.strips; i++) this.updateHorizon(renderer, sun);
  }

  /** Vegetation shadow map around the camera. */
  updateVegetation(renderer: WebGLRenderer, forest: Forest | null, camPos: Vector3, camDir: Vector3, sun: Vector3): void {
    const info = this.shared.u.vdShadowInfo.value as Vector4;
    const on = !!(this.shadowTarget && this.vegetationEnabled && forest && forest.enabled && sun.y > 0.01);
    info.y = on ? 1 : 0;
    if (!on || !this.shadowTarget || !forest) return;
    const t0 = performance.now();
    const R = this.q.shadowRadius;
    const texel = (2 * R) / this.q.shadowRes;
    this.fwd.set(camDir.x, 0, camDir.z);
    if (this.fwd.lengthSq() > 1e-6) this.fwd.normalize();
    this.center.copy(camPos).addScaledVector(this.fwd, R * 0.35);
    this.center.y = this.terrain.heightAt(this.center.x, this.center.z);
    const cam = this.shadowCamera;
    // light basis and texel snapping (stable shadows while moving)
    cam.position.copy(this.center).addScaledVector(sun, 3000);
    cam.up.set(0, 1, 0);
    if (Math.abs(sun.y) > 0.99) cam.up.set(0, 0, 1);
    cam.lookAt(this.center);
    cam.updateMatrixWorld();
    const inv = cam.matrixWorldInverse;
    const lc = this.center.clone().applyMatrix4(inv);
    lc.x = Math.round(lc.x / texel) * texel;
    lc.y = Math.round(lc.y / texel) * texel;
    cam.left = lc.x - R; cam.right = lc.x + R; cam.bottom = lc.y - R; cam.top = lc.y + R;
    cam.near = 1; cam.far = 6000;
    cam.updateProjectionMatrix();
    const moved = this.center.distanceTo(this.lastCenter) > R * 0.04 || sun.angleTo(this.lastSun) > 0.002;
    if (moved) {
      this.toLight.copy(inv);
      // light-space x/y relative to the snapped box centre
      const e = this.toLight.elements;
      e[12] -= lc.x; e[13] -= lc.y;
      forest.updateShadowCasters(this.toLight, R, camPos, this.q.lod1Distance * 1.6);
      this.lastCenter.copy(this.center);
      this.lastSun.copy(sun);
    }
    const prev = renderer.getRenderTarget();
    const prevAuto = renderer.autoClear;
    renderer.autoClear = true;
    renderer.setRenderTarget(this.shadowTarget);
    renderer.clear(false, true, false);
    forest.shadowScene.updateMatrixWorld();
    renderer.render(forest.shadowScene, cam);
    renderer.setRenderTarget(prev);
    renderer.autoClear = prevAuto;
    (this.shared.u.vdShadowMatrix.value as Matrix4).multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
    info.z = 1 / this.q.shadowRes;
    info.w = R * 0.97;
    (this.shared.u.vdShadowInfo2.value as Vector4).set(this.center.x, this.center.z, R * 0.75, this.softness);
    this.stats.shadowMs = performance.now() - t0;
  }

  dispose(): void {
    this.horizon.forEach((t) => t.dispose());
    this.shadowTarget?.dispose();
    this.pass.dispose();
  }
}
