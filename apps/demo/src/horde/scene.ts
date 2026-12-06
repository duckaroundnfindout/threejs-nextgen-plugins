/**
 * Plaza environment for the Horde demo: procedural stone ground, sky dome, fountain, stage,
 * food trucks, performers' totems, lamps — plus foliage/grass on the generic HordeInstances path.
 * Returns the obstacle / POI layout so main.ts can register it with the crowd.
 */
import {
  BackSide,
  BoxGeometry,
  BufferGeometry,
  CanvasTexture,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DirectionalLight,
  Float32BufferAttribute,
  FogExp2,
  GLSL3,
  Group,
  HemisphereLight,
  IcosahedronGeometry,
  Mesh,
  MeshStandardMaterial,
  PlaneGeometry,
  RepeatWrapping,
  SRGBColorSpace,
  ShaderMaterial,
  SphereGeometry,
  TorusGeometry,
  Vector3,
  type Scene,
} from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { GBUFFER_FRAG_DECL } from '@threejs-nextgen/core';
import type { Horde, HordeInstances, ObstacleDesc, PointOfInterestDesc } from '@threejs-nextgen/horde';

export const PLAZA_R = 150;

export interface PlazaLayout {
  obstacles: ObstacleDesc[];
  pois: Array<PointOfInterestDesc & { label: string }>;
  gates: Vector3[];
  stagePerformers: Vector3[];
  sun: DirectionalLight;
  instances: HordeInstances[];
}

function stoneTexture(): CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const g = c.getContext('2d')!;
  g.fillStyle = '#8d8478';
  g.fillRect(0, 0, 512, 512);
  // irregular flagstones
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const n = 8;
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const off = (y % 2) * 32;
      const v = 118 + rnd() * 40;
      g.fillStyle = `rgb(${v + 8},${v},${v - 12})`;
      g.fillRect(x * 64 + off + 2, y * 64 + 2, 60, 60);
      for (let k = 0; k < 40; k++) {
        const w = v - 20 + rnd() * 40;
        g.fillStyle = `rgba(${w},${w - 4},${w - 10},0.35)`;
        g.fillRect(x * 64 + off + rnd() * 60, y * 64 + rnd() * 60, 2 + rnd() * 6, 2 + rnd() * 6);
      }
    }
  }
  const t = new CanvasTexture(c);
  t.wrapS = t.wrapT = RepeatWrapping;
  t.colorSpace = SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

function skyDome(): Mesh {
  const m = new ShaderMaterial({
    glslVersion: GLSL3,
    side: BackSide,
    depthWrite: false,
    fog: false,
    uniforms: { uSun: { value: new Vector3(0.5, 0.35, -0.6).normalize() } },
    vertexShader: /* glsl */ `
      out vec3 vDir;
      void main() {
        vDir = normalize((modelMatrix * vec4(position, 0.0)).xyz);
        vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_Position = p.xyww;
      }`,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec3 vDir;
      uniform vec3 uSun;
      layout(location = 0) out vec4 fragColor;
      ${GBUFFER_FRAG_DECL}
      void main() {
        vec3 d = normalize(vDir);
        float h = clamp(d.y, -0.2, 1.0);
        vec3 zenith = vec3(0.10, 0.22, 0.55);
        vec3 horizon = vec3(1.0, 0.62, 0.38);
        vec3 c = mix(horizon, zenith, pow(max(h, 0.0), 0.45));
        c = mix(c, vec3(0.35, 0.28, 0.25), smoothstep(0.0, -0.2, d.y));
        float s = max(dot(d, uSun), 0.0);
        c += vec3(1.0, 0.7, 0.4) * (pow(s, 900.0) * 30.0 + pow(s, 12.0) * 0.6);
        fragColor = vec4(c * 1.4, 1.0);
        gNormalRoughness = vec4(0.0, 0.0, 0.0, 1.0);
        gAlbedoMetal = vec4(0.0);
      }`,
  });
  const mesh = new Mesh(new SphereGeometry(1500, 32, 16), m);
  mesh.frustumCulled = false;
  mesh.renderOrder = -1;
  mesh.userData.nextgenNoPrepass = true;
  return mesh;
}

function treeGeometry(): BufferGeometry {
  const trunk = new CylinderGeometry(0.18, 0.28, 2.2, 6).translate(0, 1.1, 0);
  const c1 = new ConeGeometry(1.8, 3.2, 8).translate(0, 3.4, 0);
  const c2 = new ConeGeometry(1.35, 2.6, 8).translate(0, 4.7, 0);
  const c3 = new IcosahedronGeometry(0.6, 0).translate(0, 6.1, 0);
  const paint = (g: BufferGeometry, col: Color) => {
    const n = g.getAttribute('position').count;
    const a = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) col.toArray(a, i * 3);
    g.setAttribute('color', new Float32BufferAttribute(a, 3));
    g.deleteAttribute('uv');
    return g.index ? g.toNonIndexed() : g;
  };
  const leaf = new Color(0.12, 0.32, 0.1);
  const g = mergeGeometries([paint(trunk, new Color(0.25, 0.15, 0.08)), paint(c1, leaf), paint(c2, leaf.clone().multiplyScalar(1.15)), paint(c3, leaf.clone().multiplyScalar(1.3))]);
  g.computeVertexNormals();
  return g;
}

function grassGeometry(): BufferGeometry {
  // a tuft of 5 crossed blades
  const pos: number[] = [];
  for (let k = 0; k < 5; k++) {
    const a = (k / 5) * Math.PI;
    const ca = Math.cos(a) * 0.12, sa = Math.sin(a) * 0.12;
    const h = 0.45 + (k % 3) * 0.12;
    const lean = 0.08 * (k - 2);
    pos.push(-ca, 0, -sa, ca, 0, sa, lean, h, lean * 0.5);
    pos.push(ca, 0, sa, -ca, 0, -sa, lean, h, lean * 0.5);
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.computeVertexNormals();
  return g;
}

export function buildPlaza(scene: Scene, horde: Horde, quality: { grass: number; trees: number }): PlazaLayout {
  scene.background = new Color(0x8aa0c8);
  scene.fog = new FogExp2(0xb7a99a, 0.0019);
  scene.add(skyDome());

  const hemi = new HemisphereLight(0xa9c2ff, 0x5a4636, 1.25);
  scene.add(hemi);
  const sun = new DirectionalLight(0xffd2a1, 4.2);
  sun.position.set(50, 35, -60);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  const sc = sun.shadow.camera;
  sc.left = -48; sc.right = 48; sc.top = 48; sc.bottom = -48; sc.near = 1; sc.far = 260;
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.02;
  scene.add(sun, sun.target);

  // ---- ground: stone plaza + darker surroundings
  const stone = stoneTexture();
  stone.repeat.set(70, 70);
  const plaza = new Mesh(new CylinderGeometry(PLAZA_R + 2, PLAZA_R + 2, 0.6, 96), new MeshStandardMaterial({ map: stone, roughness: 0.82, metalness: 0 }));
  plaza.position.y = -0.3;
  plaza.receiveShadow = true;
  scene.add(plaza);
  const grassMat = new MeshStandardMaterial({ color: 0x3b4a26, roughness: 1 });
  const field = new Mesh(new PlaneGeometry(1400, 1400), grassMat);
  field.rotation.x = -Math.PI / 2;
  field.position.y = -0.3;
  field.receiveShadow = true;
  scene.add(field);
  // inlaid rings
  const ringMat = new MeshStandardMaterial({ color: 0x5b4f44, roughness: 0.6 });
  for (const r of [24, 60, 100]) {
    const ring = new Mesh(new TorusGeometry(r, 0.35, 4, 160), ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.scale.z = 0.15;
    ring.position.y = 0.01;
    ring.receiveShadow = true;
    scene.add(ring);
  }

  const obstacles: ObstacleDesc[] = [];
  const pois: PlazaLayout['pois'] = [];
  const env = new Group();
  scene.add(env);
  const stoneMat = new MeshStandardMaterial({ color: 0xb8ab98, roughness: 0.7 });
  const darkMat = new MeshStandardMaterial({ color: 0x3a3632, roughness: 0.5, metalness: 0.4 });
  const add = (m: Mesh) => {
    m.castShadow = m.receiveShadow = true;
    env.add(m);
    return m;
  };

  // ---- fountain
  add(new Mesh(new CylinderGeometry(9, 9.4, 0.9, 48), stoneMat)).position.y = 0.45;
  const water = add(new Mesh(new CylinderGeometry(8.4, 8.4, 0.1, 48), new MeshStandardMaterial({ color: 0x2b5d78, roughness: 0.05, metalness: 0.2 })));
  water.position.y = 0.93;
  add(new Mesh(new CylinderGeometry(0.8, 1.2, 3.2, 16), stoneMat)).position.y = 1.6;
  add(new Mesh(new CylinderGeometry(2.6, 1.2, 0.5, 24), stoneMat)).position.y = 3.3;
  add(new Mesh(new SphereGeometry(0.6, 16, 8), new MeshStandardMaterial({ color: 0xffd27a, emissive: 0xffa040, emissiveIntensity: 2.5 }))).position.y = 4.1;
  obstacles.push({ type: 'circle', x: 0, z: 0, radius: 9.4 });
  pois.push({ label: 'fountain', position: { x: 0, z: 0 }, radius: 9.9, ring: 3.5, capacity: 520, weight: 1.2 });

  // ---- stage (north)
  const stage = add(new Mesh(new BoxGeometry(26, 1.4, 11), new MeshStandardMaterial({ color: 0x2c2a33, roughness: 0.6 })));
  stage.position.set(0, 0.7, -92);
  const back = add(new Mesh(new BoxGeometry(26, 9, 0.8), new MeshStandardMaterial({ color: 0x15141a, roughness: 0.4, emissive: 0x401060, emissiveIntensity: 0.6 })));
  back.position.set(0, 4.5, -97.2);
  for (const x of [-12.5, 12.5]) {
    const tower = add(new Mesh(new BoxGeometry(1, 11, 1), darkMat));
    tower.position.set(x, 5.5, -88);
    const lamp = add(new Mesh(new BoxGeometry(1.6, 0.6, 0.6), new MeshStandardMaterial({ color: 0xffffff, emissive: 0xff60c0, emissiveIntensity: 4 })));
    lamp.position.set(x, 10.8, -87.6);
  }
  obstacles.push({ type: 'box', x: 0, z: -92.5, halfX: 13.2, halfZ: 6 });
  pois.push({ label: 'stage', position: { x: 0, z: -92.5 }, halfExtents: { x: 15, z: 7.5 }, ring: 16, capacity: 4200, weight: 3.2 });
  const stagePerformers = [new Vector3(-5, 1.4, -91), new Vector3(0, 1.4, -90), new Vector3(5, 1.4, -91)];

  // ---- food trucks / vans (the "car meet" pattern: gather around a vehicle, face it)
  const truckCols = [0xd94f3d, 0x2f7fd0, 0xe8b730, 0x4fae6a];
  const trucks = [
    { x: -62, z: 18, a: 0.4 },
    { x: 58, z: 30, a: -0.9 },
    { x: 38, z: 72, a: 1.9 },
    { x: -40, z: 78, a: 2.6 },
  ];
  trucks.forEach((t, i) => {
    const g = new Group();
    const body = new Mesh(new BoxGeometry(2.4, 2.3, 5.4), new MeshStandardMaterial({ color: truckCols[i], roughness: 0.35, metalness: 0.3 }));
    body.position.y = 1.55;
    const cab = new Mesh(new BoxGeometry(2.3, 1.6, 1.6), new MeshStandardMaterial({ color: 0x222831, roughness: 0.15, metalness: 0.6 }));
    cab.position.set(0, 1.25, 3.3);
    const awning = new Mesh(new BoxGeometry(0.15, 0.1, 4.6), new MeshStandardMaterial({ color: 0xfff3d6, emissive: 0xffc070, emissiveIntensity: 1.2 }));
    awning.position.set(1.35, 2.5, -0.2);
    for (const m of [body, cab, awning]) {
      m.castShadow = m.receiveShadow = true;
      g.add(m);
    }
    for (const [wx, wz] of [[-1.1, -1.8], [1.1, -1.8], [-1.1, 2.6], [1.1, 2.6]]) {
      const w = new Mesh(new CylinderGeometry(0.45, 0.45, 0.3, 14), darkMat);
      w.rotation.z = Math.PI / 2;
      w.position.set(wx, 0.45, wz);
      w.castShadow = true;
      g.add(w);
    }
    g.position.set(t.x, 0, t.z);
    g.rotation.y = t.a;
    env.add(g);
    obstacles.push({ type: 'box', x: t.x, z: t.z, halfX: 1.25, halfZ: 3.4, angle: t.a });
    pois.push({ label: `truck${i}`, position: { x: t.x, z: t.z }, halfExtents: { x: 2.2, z: 4.4 }, angle: t.a, ring: 4, capacity: 220, weight: 1 });
  });

  // ---- street performers: glowing totems
  const totems = [
    { x: 70, z: -45, c: 0x40d0ff },
    { x: -78, z: -40, c: 0xff5a90 },
    { x: 95, z: 75, c: 0xa0ff60 },
    { x: -100, z: 60, c: 0xffb040 },
  ];
  for (const t of totems) {
    const base = add(new Mesh(new CylinderGeometry(1.0, 1.2, 0.6, 12), stoneMat));
    base.position.set(t.x, 0.3, t.z);
    const glow = add(new Mesh(new CylinderGeometry(0.35, 0.35, 4, 10), new MeshStandardMaterial({ color: 0xffffff, emissive: t.c, emissiveIntensity: 3 })));
    glow.position.set(t.x, 2.6, t.z);
    obstacles.push({ type: 'circle', x: t.x, z: t.z, radius: 1.2 });
    pois.push({ label: 'performer', position: { x: t.x, z: t.z }, radius: 2.4, ring: 6, capacity: 380, weight: 1.3 });
  }

  // ---- benches + lamp posts on rings
  const benchGeo = new BoxGeometry(2.6, 0.5, 0.7);
  const benchMat = new MeshStandardMaterial({ color: 0x6b4a2e, roughness: 0.8 });
  for (let i = 0; i < 14; i++) {
    const a = (i / 14) * Math.PI * 2 + 0.11;
    const r = 30;
    const b = add(new Mesh(benchGeo, benchMat));
    b.position.set(Math.cos(a) * r, 0.25, Math.sin(a) * r);
    b.rotation.y = -a + Math.PI / 2;
    obstacles.push({ type: 'box', x: b.position.x, z: b.position.z, halfX: 1.3, halfZ: 0.35, angle: b.rotation.y });
  }
  const lampGeo = mergeGeometries([new CylinderGeometry(0.09, 0.14, 5, 6).translate(0, 2.5, 0), new BoxGeometry(0.9, 0.08, 0.08).translate(0.3, 4.9, 0)]);
  const lampMat = new MeshStandardMaterial({ color: 0x222222, roughness: 0.4, metalness: 0.8 });
  const bulbMat = new MeshStandardMaterial({ color: 0xffffff, emissive: 0xffc27a, emissiveIntensity: 5 });
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2;
    for (const r of [44, 116]) {
      const x = Math.cos(a) * r, z = Math.sin(a) * r;
      const l = add(new Mesh(lampGeo, lampMat));
      l.position.set(x, 0, z);
      l.rotation.y = -a;
      const bulb = add(new Mesh(new SphereGeometry(0.22, 8, 6), bulbMat));
      bulb.position.set(x + Math.cos(a) * 0.55, 4.75, z + Math.sin(a) * 0.55);
      bulb.castShadow = false;
      obstacles.push({ type: 'circle', x, z, radius: 0.3 });
    }
  }

  // ---- gates (flow destinations) at the plaza edge
  const gates = [0, 1, 2, 3, 4, 5].map((k) => {
    const a = (k / 6) * Math.PI * 2 + Math.PI / 6;
    return new Vector3(Math.cos(a) * (PLAZA_R - 8), 0, Math.sin(a) * (PLAZA_R - 8));
  });
  for (const g of gates) {
    for (const s of [-1, 1]) {
      const a = Math.atan2(g.z, g.x) + Math.PI / 2;
      const p = add(new Mesh(new BoxGeometry(1.2, 7, 1.2), stoneMat));
      p.position.set(g.x * 1.04 + Math.cos(a) * 5 * s, 3.5, g.z * 1.04 + Math.sin(a) * 5 * s);
      obstacles.push({ type: 'circle', x: p.position.x, z: p.position.z, radius: 0.9 });
    }
  }

  // ---- foliage on the generic HordeInstances path (culled + LOD'd in WASM, wind in VS)
  const instances: HordeInstances[] = [];
  const treeMat = new MeshStandardMaterial({ vertexColors: true, roughness: 0.9, flatShading: true });
  const trees = horde.createInstances(treeGeometry(), treeMat, {
    capacity: 4000,
    lods: 3,
    lodDistances: [60, 160],
    maxDistance: 900,
    wind: { strength: 0.05, frequency: 1.2 },
    castShadow: [true, true, false],
    name: 'trees',
  });
  let seed = 11;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < quality.trees; i++) {
    const a = rnd() * Math.PI * 2;
    const r = PLAZA_R + 8 + Math.pow(rnd(), 0.7) * 420;
    trees.add({ position: { x: Math.cos(a) * r, y: -0.3, z: Math.sin(a) * r }, yaw: rnd() * 6.28, scale: 0.7 + rnd() * 0.9, tint: new Color().setHSL(0.22 + rnd() * 0.12, 0.5, 0.45 + rnd() * 0.25) });
  }
  // a ring of planted trees inside the plaza
  for (let i = 0; i < 20; i++) {
    const a = (i / 20) * Math.PI * 2 + 0.07;
    const x = Math.cos(a) * 128, z = Math.sin(a) * 128;
    if (gates.some((g) => Math.hypot(g.x - x, g.z - z) < 14)) continue;
    trees.add({ position: { x, z }, yaw: rnd() * 6.28, scale: 1.1 });
    obstacles.push({ type: 'circle', x, z, radius: 1.4 });
    const planter = add(new Mesh(new CylinderGeometry(1.4, 1.5, 0.5, 12), stoneMat));
    planter.position.set(x, 0.25, z);
  }
  scene.add(trees.object3d);
  instances.push(trees);

  const grass = horde.createInstances(grassGeometry(), new MeshStandardMaterial({ color: 0x6f8f3a, roughness: 1, side: 2 }), {
    capacity: Math.max(1, quality.grass),
    lodDistances: [1e9],
    maxDistance: 110,
    wind: { strength: 0.25, frequency: 2.2 },
    castShadow: false,
    name: 'grass',
  });
  for (let i = 0; i < quality.grass; i++) {
    const a = rnd() * Math.PI * 2;
    const r = PLAZA_R + 3 + rnd() * 120;
    grass.add({ position: { x: Math.cos(a) * r, y: -0.3, z: Math.sin(a) * r }, yaw: rnd() * 6.28, scale: 0.6 + rnd() * 0.9, tint: new Color().setHSL(0.2 + rnd() * 0.1, 0.6, 0.35 + rnd() * 0.3) });
  }
  scene.add(grass.object3d);
  instances.push(grass);

  return { obstacles, pois, gates, stagePerformers, sun, instances };
}
