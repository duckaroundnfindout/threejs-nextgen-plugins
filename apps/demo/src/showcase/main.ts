import { BoxGeometry, Color, DirectionalLight, HemisphereLight, Mesh, MeshStandardMaterial, MeshBasicMaterial, PlaneGeometry, SphereGeometry, type Texture, type WebGLRenderTarget } from 'three';
import { FullscreenPass, GLSL_COMMON, NextGenPipeline, type Effect, type FrameContext } from '@threejs-nextgen/core';
import { createDemo } from '../shared/demo';

const demo = createDemo({ title: 'Showcase', subtitle: 'Coming together…' });
const { scene, camera, renderer } = demo;
scene.background = new Color(0x223344);
scene.add(new HemisphereLight(0x8899ff, 0x221100, 1));
const sun = new DirectionalLight(0xffffff, 3); sun.position.set(3, 5, 2); scene.add(sun);
const floor = new Mesh(new PlaneGeometry(30, 30), new MeshStandardMaterial({ color: 0x555555, roughness: 0.3 })); floor.rotation.x = -Math.PI / 2; scene.add(floor);
const box = new Mesh(new BoxGeometry(2, 2, 2), new MeshStandardMaterial({ color: 0xcc3322, roughness: 0.6, metalness: 0.2 })); box.position.y = 1; scene.add(box);
const ball = new Mesh(new SphereGeometry(1, 48, 24), new MeshStandardMaterial({ color: 0x2266dd, roughness: 0.15, metalness: 1 })); ball.position.set(3, 1, 0); scene.add(ball);
const glow = new Mesh(new SphereGeometry(0.5), new MeshBasicMaterial({ color: 0xffaa33 })); glow.position.set(-3, 0.5, 0); scene.add(glow);

const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx' });
// debug effect: view G-buffer channels
class DebugView implements Effect {
  name = 'debug'; enabled = true; mode = Number(new URLSearchParams(location.search).get('view') ?? 0);
  pass = new FullscreenPass({
    uniforms: { tInput: { value: null }, tDepth: { value: null }, tNormal: { value: null }, tAlbedo: { value: null }, uMode: { value: 0 }, uNear: { value: 0 }, uFar: { value: 0 } },
    fragmentShader: `${GLSL_COMMON}
      uniform sampler2D tInput, tDepth, tNormal, tAlbedo; uniform int uMode; uniform float uNear, uFar; out vec4 fragColor;
      void main() {
        vec3 c = texture(tInput, vUv).rgb;
        if (uMode == 1) c = texture(tNormal, vUv).xyz * 0.5 + 0.5;
        if (uMode == 2) c = vec3(texture(tNormal, vUv).a);
        if (uMode == 3) c = texture(tAlbedo, vUv).rgb;
        if (uMode == 4) c = vec3(texture(tAlbedo, vUv).a);
        if (uMode == 5) c = vec3(linearizeDepth(texture(tDepth, vUv).x, uNear, uFar) / 30.0);
        fragColor = vec4(c, 1.0);
      }`,
  });
  render(ctx: FrameContext, input: Texture, output: WebGLRenderTarget) {
    const u = this.pass.uniforms;
    u.tInput.value = input; u.tDepth.value = ctx.depthTexture; u.tNormal.value = ctx.normalTexture; u.tAlbedo.value = ctx.albedoTexture;
    u.uMode.value = this.mode; u.uNear.value = ctx.near; u.uFar.value = ctx.far;
    this.pass.render(ctx.renderer, output);
  }
  dispose() { this.pass.dispose(); }
}
const dbg = pipeline.addEffect(new DebugView());
demo.gui.add(dbg, 'mode', { final: 0, normal: 1, roughness: 2, albedo: 3, metalness: 4, depth: 5 });
demo.gui.add(pipeline, 'enabled').name('pipeline');
demo.start(() => pipeline.render(scene, camera));
