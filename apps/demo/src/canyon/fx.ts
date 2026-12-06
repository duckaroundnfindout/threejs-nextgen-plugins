/** Driving effects: dust / tyre smoke particles, skid-mark trails, and a small WebAudio car synth. */
import {
  BufferAttribute, BufferGeometry, Color, DynamicDrawUsage, GLSL3, Mesh, MeshBasicMaterial, NormalBlending,
  Points, ShaderMaterial, Vector3, type PerspectiveCamera,
} from 'three';
import { GBUFFER_FRAG_DECL } from '@threejs-nextgen/core';

// ------------------------------------------------------------------ particles
export class Dust {
  readonly points: Points;
  private cap: number;
  private pos: Float32Array; private vel: Float32Array; private life: Float32Array; private max: Float32Array;
  private size: Float32Array; private alpha: Float32Array; private a0: Float32Array; private col: Float32Array; private grow: Float32Array;
  private next = 0;
  private mat: ShaderMaterial;

  constructor(cap = 3000) {
    this.cap = cap;
    this.pos = new Float32Array(cap * 3); this.vel = new Float32Array(cap * 3); this.life = new Float32Array(cap); this.max = new Float32Array(cap).fill(1);
    this.size = new Float32Array(cap); this.alpha = new Float32Array(cap); this.col = new Float32Array(cap * 3); this.grow = new Float32Array(cap); this.a0 = new Float32Array(cap);
    const g = new BufferGeometry();
    const attr = (a: Float32Array, n: number) => new BufferAttribute(a, n).setUsage(DynamicDrawUsage);
    g.setAttribute('position', attr(this.pos, 3)); g.setAttribute('aSize', attr(this.size, 1)); g.setAttribute('aAlpha', attr(this.alpha, 1)); g.setAttribute('aColor', attr(this.col, 3));
    g.boundingSphere = null;
    this.mat = new ShaderMaterial({
      glslVersion: GLSL3,
      transparent: true, depthWrite: false, blending: NormalBlending,
      uniforms: { uScale: { value: 400 }, uLight: { value: new Color(1, 1, 1) } },
      vertexShader: /* glsl */ `
        uniform float uScale;
        in float aSize; in float aAlpha; in vec3 aColor;
        out float vAlpha; out vec3 vColor; out float vSeed;
        void main() {
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mv;
          gl_PointSize = min(512.0, aSize * uScale / max(0.1, -mv.z));
          vAlpha = aAlpha; vColor = aColor; vSeed = fract(position.x * 1.7 + position.z * 3.1);
        }`,
      fragmentShader: /* glsl */ `
        layout(location = 0) out highp vec4 fragColor;
        ${GBUFFER_FRAG_DECL}
        uniform vec3 uLight;
        in float vAlpha; in vec3 vColor; in float vSeed;
        float h(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float n(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
          return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
        void main() {
          vec2 q = gl_PointCoord * 2.0 - 1.0;
          float r = dot(q, q);
          if (r > 1.0) discard;
          float puff = 0.55 + 0.45 * n(q * 2.5 + vSeed * 17.0) ;
          float a = (1.0 - r) * (1.0 - r) * puff * vAlpha;
          // lit from above: a little brighter at the top of each puff
          vec3 c = vColor * uLight * (0.85 + 0.3 * (-q.y));
          fragColor = vec4(c, a);
          gNormalRoughness = vec4(0.0); gAlbedoMetal = vec4(0.0);
        }`,
    });
    this.points = new Points(g, this.mat);
    this.points.frustumCulled = false;
    this.points.name = 'dust';
    this.points.userData.luminaIgnore = true; this.points.userData.atmosNoWet = true; this.points.userData.nextgenNoPrepass = true;
  }

  emit(p: Vector3, v: Vector3, size: number, grow: number, life: number, alpha: number, c: Color) {
    const i = this.next; this.next = (this.next + 1) % this.cap;
    this.pos.set([p.x, p.y, p.z], i * 3); this.vel.set([v.x, v.y, v.z], i * 3);
    this.life[i] = 0; this.max[i] = life; this.size[i] = size; this.grow[i] = grow; this.alpha[i] = 0;
    this.col.set([c.r, c.g, c.b], i * 3);
    this.a0[i] = alpha;
  }

  update(dt: number, camera: PerspectiveCamera, viewHeight: number, light: Color) {
    const a0 = this.a0;
    for (let i = 0; i < this.cap; i++) {
      if (this.life[i] >= this.max[i]) { this.alpha[i] = 0; continue; }
      this.life[i] += dt;
      const t = this.life[i] / this.max[i];
      const k = i * 3, drag = Math.exp(-dt * 1.6);
      this.vel[k] *= drag; this.vel[k + 1] = this.vel[k + 1] * drag + dt * 0.25; this.vel[k + 2] *= drag;
      this.pos[k] += this.vel[k] * dt; this.pos[k + 1] += this.vel[k + 1] * dt; this.pos[k + 2] += this.vel[k + 2] * dt;
      this.size[i] += this.grow[i] * dt * (1 - t * 0.5);
      this.alpha[i] = a0[i] * Math.min(1, t * 8) * (1 - t) * (1 - t);
    }
    const g = this.points.geometry;
    for (const n of ['position', 'aSize', 'aAlpha', 'aColor']) (g.getAttribute(n) as BufferAttribute).needsUpdate = true;
    this.mat.uniforms.uScale.value = (viewHeight * 0.5) / Math.tan((camera.fov * Math.PI) / 360);
    (this.mat.uniforms.uLight.value as Color).copy(light);
  }
}

// ------------------------------------------------------------------ skid marks
export class Skids {
  readonly mesh: Mesh;
  private cap: number;
  private pos: Float32Array; private col: Float32Array;
  private quads = 0; private last: Array<Vector3 | null> = [null, null]; private lastSide: Vector3[] = [new Vector3(), new Vector3()];
  constructor(cap = 2400) {
    this.cap = cap;
    this.pos = new Float32Array(cap * 4 * 3); this.col = new Float32Array(cap * 4 * 4);
    const idx = new Uint32Array(cap * 6);
    for (let q = 0; q < cap; q++) idx.set([q * 4, q * 4 + 2, q * 4 + 1, q * 4 + 1, q * 4 + 2, q * 4 + 3], q * 6);
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(this.pos, 3).setUsage(DynamicDrawUsage));
    g.setAttribute('color', new BufferAttribute(this.col, 4).setUsage(DynamicDrawUsage));
    g.setIndex(new BufferAttribute(idx, 1));
    const m = new MeshBasicMaterial({ color: 0xffffff, vertexColors: true, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
    m.userData.atmosNoWet = true;
    this.mesh = new Mesh(g, m);
    this.mesh.frustumCulled = false; this.mesh.name = 'skids';
    this.mesh.userData.luminaIgnore = true; this.mesh.userData.nextgenNoPrepass = true;
  }
  /** Add a segment for wheel `w` at p (ground point) with strength 0..1; null breaks the trail. */
  mark(w: number, p: Vector3 | null, side: Vector3, strength: number) {
    const prev = this.last[w];
    if (!p || strength <= 0.02) { this.last[w] = null; return; }
    if (prev && prev.distanceToSquared(p) < 0.09) return;
    if (prev && prev.distanceToSquared(p) < 9) {
      const q = this.quads % this.cap, k = q * 12, hw = 0.11;
      const s0 = this.lastSide[w], s1 = side;
      this.pos.set([prev.x - s0.x * hw, prev.y + 0.015, prev.z - s0.z * hw, prev.x + s0.x * hw, prev.y + 0.015, prev.z + s0.z * hw,
        p.x - s1.x * hw, p.y + 0.015, p.z - s1.z * hw, p.x + s1.x * hw, p.y + 0.015, p.z + s1.z * hw], k);
      for (let v = 0; v < 4; v++) this.col.set([0.015, 0.013, 0.012, 0.55 * strength], q * 16 + v * 4);
      this.quads++;
      const g = this.mesh.geometry;
      (g.getAttribute('position') as BufferAttribute).needsUpdate = true; (g.getAttribute('color') as BufferAttribute).needsUpdate = true;
      g.setDrawRange(0, Math.min(this.quads, this.cap) * 6);
    }
    this.last[w] = p.clone(); this.lastSide[w].copy(side);
  }
  clear() { this.quads = 0; this.mesh.geometry.setDrawRange(0, 0); this.last = [null, null]; }
}

// ------------------------------------------------------------------ audio
export class CarAudio {
  ctx: AudioContext | null = null;
  muted = false;
  private master!: GainNode; private eng!: OscillatorNode; private eng2!: OscillatorNode; private engF!: BiquadFilterNode; private engG!: GainNode;
  private windG!: GainNode; private skidG!: GainNode; private rumbleG!: GainNode; private windF!: BiquadFilterNode;

  /** Must be called from a user gesture. */
  start() {
    if (this.ctx) { void this.ctx.resume(); return; }
    const C = (window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext);
    if (!C) return;
    const ctx = (this.ctx = new C());
    this.master = ctx.createGain(); this.master.gain.value = this.muted ? 0 : 0.5; this.master.connect(ctx.destination);
    const comp = ctx.createDynamicsCompressor(); comp.connect(this.master);
    this.eng = ctx.createOscillator(); this.eng.type = 'sawtooth';
    this.eng2 = ctx.createOscillator(); this.eng2.type = 'square';
    this.engF = ctx.createBiquadFilter(); this.engF.type = 'lowpass'; this.engF.Q.value = 4;
    this.engG = ctx.createGain(); this.engG.gain.value = 0;
    const g2 = ctx.createGain(); g2.gain.value = 0.5;
    this.eng.connect(this.engF); this.eng2.connect(g2); g2.connect(this.engF); this.engF.connect(this.engG); this.engG.connect(comp);
    this.eng.start(); this.eng2.start();
    const noise = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
    const d = noise.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    const src = (f: BiquadFilterType, freq: number, q: number) => {
      const s = ctx.createBufferSource(); s.buffer = noise; s.loop = true;
      const fl = ctx.createBiquadFilter(); fl.type = f; fl.frequency.value = freq; fl.Q.value = q;
      const g = ctx.createGain(); g.gain.value = 0; s.connect(fl); fl.connect(g); g.connect(comp); s.start();
      return { g, fl };
    };
    const w = src('bandpass', 700, 0.6); this.windG = w.g; this.windF = w.fl;
    this.skidG = src('bandpass', 1700, 4).g;
    this.rumbleG = src('lowpass', 220, 0.8).g;
  }
  setMuted(m: boolean) { this.muted = m; if (this.ctx) this.master.gain.setTargetAtTime(m ? 0 : 0.5, this.ctx.currentTime, 0.05); }
  update(rpm: number, throttle: number, speed: number, skid: number, offroad: number) {
    if (!this.ctx) return;
    const t = this.ctx.currentTime, k = 0.05;
    const f = (rpm / 60) * 2;
    this.eng.frequency.setTargetAtTime(f, t, k); this.eng2.frequency.setTargetAtTime(f * 0.5, t, k);
    this.engF.frequency.setTargetAtTime(300 + f * 4 + throttle * 1200, t, k);
    this.engG.gain.setTargetAtTime(0.06 + throttle * 0.1, t, k);
    const sp = Math.min(1, speed / 60);
    this.windG.gain.setTargetAtTime(sp * sp * 0.35, t, 0.1); this.windF.frequency.setTargetAtTime(500 + sp * 900, t, 0.1);
    this.skidG.gain.setTargetAtTime(Math.min(1, skid) * 0.22, t, 0.04);
    this.rumbleG.gain.setTargetAtTime(offroad * Math.min(1, speed / 15) * 0.5, t, 0.08);
  }
}
