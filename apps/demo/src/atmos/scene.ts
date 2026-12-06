/**
 * Procedural demo set for Atmos: a small wet-able plaza with buildings, a canopy (rain occlusion
 * proof), neon signs, street lamps, a couple of car-like shapes, metal + rough props and distant
 * hills for aerial perspective. All textures are generated on a canvas (no external assets).
 */
import {
  BoxGeometry,
  CanvasTexture,
  Color,
  CylinderGeometry,
  Group,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PlaneGeometry,
  PointLight,
  RepeatWrapping,
  SphereGeometry,
  SpotLight,
  SRGBColorSpace,
  TorusKnotGeometry,
  CapsuleGeometry,
  type Scene,
  type Texture,
} from 'three';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function canvasTex(size: number, draw: (g: CanvasRenderingContext2D, s: number) => void, srgb: boolean, repeat = 1): Texture {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d')!;
  draw(g, size);
  const t = new CanvasTexture(c);
  t.wrapS = t.wrapT = RepeatWrapping;
  t.repeat.set(repeat, repeat);
  t.anisotropy = 8;
  if (srgb) t.colorSpace = SRGBColorSpace;
  return t;
}

function asphalt(): { map: Texture; rough: Texture } {
  const r = rng(7);
  const size = 1024;
  const map = canvasTex(size, (g, s) => {
    g.fillStyle = '#4c4c4e';
    g.fillRect(0, 0, s, s);
    // aggregate speckle
    for (let i = 0; i < 90000; i++) {
      const v = 56 + r() * 52;
      g.fillStyle = `rgb(${v},${v},${v + 2})`;
      g.fillRect(r() * s, r() * s, 1 + r() * 2, 1 + r() * 2);
    }
    // patches / repairs
    for (let i = 0; i < 26; i++) {
      const v = r() < 0.5 ? 30 : 95;
      g.fillStyle = `rgba(${v},${v},${v + 2},0.18)`;
      g.beginPath();
      g.ellipse(r() * s, r() * s, 40 + r() * 140, 30 + r() * 90, r() * 3, 0, Math.PI * 2);
      g.fill();
    }
    // cracks
    g.strokeStyle = 'rgba(20,20,20,0.5)';
    for (let i = 0; i < 40; i++) {
      g.lineWidth = 0.6 + r();
      g.beginPath();
      let x = r() * s, y = r() * s;
      g.moveTo(x, y);
      for (let k = 0; k < 12; k++) { x += (r() - 0.5) * 30; y += (r() - 0.5) * 30; g.lineTo(x, y); }
      g.stroke();
    }
  }, true, 14);
  const rough = canvasTex(size, (g, s) => {
    g.fillStyle = 'rgb(200,200,200)';
    g.fillRect(0, 0, s, s);
    for (let i = 0; i < 60000; i++) {
      const v = 150 + r() * 105;
      g.fillStyle = `rgb(${v},${v},${v})`;
      g.fillRect(r() * s, r() * s, 2, 2);
    }
  }, false, 14);
  return { map, rough };
}

function facade(seed: number, lit: boolean): { map: Texture; emissive: Texture } {
  const r = rng(seed);
  const size = 512;
  const cols = 8, rows = 12;
  const lightsOn: boolean[] = [];
  for (let i = 0; i < cols * rows; i++) lightsOn.push(r() < (lit ? 0.45 : 0));
  const map = canvasTex(size, (g, s) => {
    const base = 70 + r() * 70;
    g.fillStyle = `rgb(${base},${base * 0.95},${base * 0.9})`;
    g.fillRect(0, 0, s, s);
    const cw = s / cols, ch = s / rows;
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      g.fillStyle = '#1b2228';
      g.fillRect(x * cw + cw * 0.18, y * ch + ch * 0.2, cw * 0.64, ch * 0.6);
    }
  }, true);
  const emissive = canvasTex(size, (g, s) => {
    g.fillStyle = '#000';
    g.fillRect(0, 0, s, s);
    const cw = s / cols, ch = s / rows;
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      if (!lightsOn[y * cols + x]) continue;
      const warm = r() < 0.7;
      g.fillStyle = warm ? `rgb(255,${180 + r() * 40},${110 + r() * 40})` : `rgb(${170 + r() * 40},${200 + r() * 30},255)`;
      g.fillRect(x * cw + cw * 0.18, y * ch + ch * 0.2, cw * 0.64, ch * 0.6);
    }
  }, true);
  return { map, emissive };
}

export interface DemoSet {
  group: Group;
  lamps: PointLight[];
  neon: MeshStandardMaterial[];
  windows: MeshStandardMaterial[];
  canopyRoof: Mesh;
  setNight(n: number): void;
}

export function buildScene(scene: Scene): DemoSet {
  const group = new Group();
  scene.add(group);
  const r = rng(42);
  const lamps: PointLight[] = [];
  const neon: MeshStandardMaterial[] = [];
  const windows: MeshStandardMaterial[] = [];

  // ground
  const a = asphalt();
  const ground = new Mesh(
    new PlaneGeometry(240, 240, 1, 1),
    new MeshStandardMaterial({ map: a.map, roughnessMap: a.rough, roughness: 0.92, metalness: 0 }),
  );
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  group.add(ground);

  // lane markings
  const paint = new MeshStandardMaterial({ color: 0xd8d2c0, roughness: 0.6 });
  for (let i = -5; i <= 5; i++) {
    const m = new Mesh(new BoxGeometry(0.15, 0.01, 2.4), paint);
    m.position.set(-6, 0.005, i * 5.5);
    m.receiveShadow = true;
    group.add(m);
  }
  // parking bays
  for (let i = 0; i < 6; i++) {
    const m = new Mesh(new BoxGeometry(0.12, 0.01, 5), paint);
    m.position.set(4 + i * 3, 0.005, -9);
    group.add(m);
  }

  // kerb / sidewalk (concrete)
  const concrete = new MeshStandardMaterial({ color: 0x9a978f, roughness: 0.85 });
  const walk = new Mesh(new BoxGeometry(60, 0.15, 6), concrete);
  walk.position.set(0, 0.075, -17);
  walk.receiveShadow = walk.castShadow = true;
  group.add(walk);

  // buildings
  const bmats: MeshStandardMaterial[] = [];
  const addBuilding = (x: number, z: number, w: number, d: number, h: number, seed: number) => {
    const f = facade(seed, true);
    f.map.repeat.set(w / 10, h / 15);
    f.emissive.repeat.set(w / 10, h / 15);
    const m = new MeshStandardMaterial({ map: f.map, emissiveMap: f.emissive, emissive: new Color(1, 1, 1), emissiveIntensity: 0, roughness: 0.75, metalness: 0.05 });
    windows.push(m);
    bmats.push(m);
    const b = new Mesh(new BoxGeometry(w, h, d), m);
    b.position.set(x, h / 2, z);
    b.castShadow = b.receiveShadow = true;
    group.add(b);
  };
  addBuilding(-16, -28, 18, 14, 34, 1);
  addBuilding(4, -30, 16, 12, 22, 2);
  addBuilding(22, -27, 14, 14, 46, 3);
  addBuilding(-34, -8, 12, 22, 18, 4);
  addBuilding(38, -4, 12, 18, 28, 5);
  addBuilding(-30, 26, 16, 12, 14, 6);

  // canopy: roof on four pillars (rain occlusion test)
  const steel = new MeshStandardMaterial({ color: 0x6c7075, roughness: 0.35, metalness: 0.9 });
  const roofMat = new MeshStandardMaterial({ color: 0x2b2e33, roughness: 0.6, metalness: 0.4 });
  const canopy = new Group();
  const roof = new Mesh(new BoxGeometry(10, 0.25, 7), roofMat);
  roof.position.y = 4.2;
  roof.castShadow = roof.receiveShadow = true;
  canopy.add(roof);
  for (const [x, z] of [[-4.6, -3.1], [4.6, -3.1], [-4.6, 3.1], [4.6, 3.1]]) {
    const p = new Mesh(new CylinderGeometry(0.12, 0.12, 4.2, 12), steel);
    p.position.set(x, 2.1, z);
    p.castShadow = true;
    canopy.add(p);
  }
  // neon strip under the canopy edge
  const neonPink = new MeshStandardMaterial({ color: 0x000000, emissive: new Color(1.0, 0.1, 0.55), emissiveIntensity: 5 });
  neon.push(neonPink);
  const strip = new Mesh(new BoxGeometry(10, 0.06, 0.06), neonPink);
  strip.position.set(0, 4.0, 3.5);
  canopy.add(strip);
  canopy.position.set(8, 0, 2);
  group.add(canopy);
  const canopyLight = new PointLight(0xff3a8c, 30, 14, 2);
  canopyLight.position.set(8, 3.6, 5.2);
  group.add(canopyLight);
  lamps.push(canopyLight);

  // neon signs on buildings
  const signs: Array<[number, number, number, number, number, Color]> = [
    [-10, 9, -20.9, 7, 1.4, new Color(0.1, 0.9, 1.0)],
    [8, 7, -23.9, 5, 1.1, new Color(1.0, 0.25, 0.1)],
    [26, 12, -19.9, 4, 2.4, new Color(0.6, 0.2, 1.0)],
  ];
  for (const [x, y, z, w, h, c] of signs) {
    const m = new MeshStandardMaterial({ color: 0x000000, emissive: c, emissiveIntensity: 7 });
    neon.push(m);
    const frame = new Mesh(new BoxGeometry(w + 0.3, h + 0.3, 0.2), new MeshStandardMaterial({ color: 0x111111, roughness: 0.4, metalness: 0.6 }));
    frame.position.set(x, y, z);
    group.add(frame);
    const panel = new Mesh(new BoxGeometry(w, h, 0.05), m);
    panel.position.set(x, y, z + 0.12);
    group.add(panel);
    const l = new PointLight(c, 40, 24, 2);
    l.position.set(x, y - 0.5, z + 2.2);
    group.add(l);
    lamps.push(l);
  }

  // street lamps (spot lights)
  const lampMat = new MeshStandardMaterial({ color: 0x000000, emissive: new Color(1.0, 0.78, 0.5), emissiveIntensity: 12 });
  neon.push(lampMat);
  for (const [x, z] of [[-9, 6], [-9, -10], [18, 8]] as Array<[number, number]>) {
    const pole = new Mesh(new CylinderGeometry(0.08, 0.1, 6, 10), steel);
    pole.position.set(x, 3, z);
    pole.castShadow = true;
    group.add(pole);
    const arm = new Mesh(new BoxGeometry(1.2, 0.08, 0.08), steel);
    arm.position.set(x + 0.55, 6, z);
    group.add(arm);
    const bulb = new Mesh(new BoxGeometry(0.5, 0.08, 0.25), lampMat);
    bulb.position.set(x + 1.0, 5.94, z);
    group.add(bulb);
    const s = new SpotLight(0xffc890, 160, 28, Math.PI * 0.36, 0.5, 2);
    s.position.set(x + 1.0, 5.85, z);
    s.target.position.set(x + 1.3, 0, z);
    group.add(s, s.target);
    lamps.push(s as unknown as PointLight);
  }

  // cars: rounded body + cabin, clearcoated paint
  const addCar = (x: number, z: number, ry: number, color: number) => {
    const car = new Group();
    const paintM = new MeshPhysicalMaterial({ color, roughness: 0.38, metalness: 0.6, clearcoat: 1, clearcoatRoughness: 0.08 });
    const body = new Mesh(new CapsuleGeometry(0.75, 3.0, 6, 16), paintM);
    body.rotation.z = Math.PI / 2;
    body.scale.set(0.62, 1, 1.15);
    body.position.y = 0.62;
    const cabin = new Mesh(new CapsuleGeometry(0.62, 1.3, 6, 16), new MeshPhysicalMaterial({ color: 0x0b0d10, roughness: 0.05, metalness: 0.2, clearcoat: 1 }));
    cabin.rotation.z = Math.PI / 2;
    cabin.scale.set(0.75, 1, 1.05);
    cabin.position.set(-0.15, 1.08, 0);
    const tyre = new MeshStandardMaterial({ color: 0x111111, roughness: 0.9 });
    for (const [wx, wz] of [[-1.35, 0.78], [1.35, 0.78], [-1.35, -0.78], [1.35, -0.78]]) {
      const w = new Mesh(new CylinderGeometry(0.36, 0.36, 0.28, 18), tyre);
      w.rotation.x = Math.PI / 2;
      w.position.set(wx, 0.36, wz);
      car.add(w);
    }
    const tail = new MeshStandardMaterial({ color: 0x000000, emissive: new Color(1, 0.02, 0.02), emissiveIntensity: 4 });
    neon.push(tail);
    for (const tz of [0.55, -0.55]) {
      const tl = new Mesh(new BoxGeometry(0.05, 0.1, 0.35), tail);
      tl.position.set(-2.2, 0.75, tz);
      car.add(tl);
    }
    car.add(body, cabin);
    car.traverse((o) => { if ((o as Mesh).isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    car.position.set(x, 0, z);
    car.rotation.y = ry;
    group.add(car);
  };
  addCar(5.5, -6.5, Math.PI / 2, 0xb01818);
  addCar(11.5, -6.8, Math.PI / 2 + 0.05, 0x1d3f8f);
  addCar(8, 1.5, 0.1, 0xd9d9d9);
  addCar(-3, 7, -0.4, 0x202020);

  // props: chrome sphere, rough sphere, torus knot, crates
  const chrome = new Mesh(new SphereGeometry(0.9, 48, 32), new MeshStandardMaterial({ color: 0xffffff, roughness: 0.05, metalness: 1 }));
  chrome.position.set(-3, 0.9, -3);
  chrome.castShadow = true;
  group.add(chrome);
  const roughBall = new Mesh(new SphereGeometry(0.9, 48, 32), new MeshStandardMaterial({ color: 0xc8a27a, roughness: 0.9 }));
  roughBall.position.set(-0.6, 0.9, -3.8);
  roughBall.castShadow = true;
  group.add(roughBall);
  const knot = new Mesh(new TorusKnotGeometry(0.7, 0.24, 160, 24), new MeshStandardMaterial({ color: 0xd4a73a, roughness: 0.25, metalness: 1 }));
  knot.position.set(-5.6, 1.4, -1.0);
  knot.castShadow = true;
  group.add(knot);
  const wood = new MeshStandardMaterial({ color: 0x7a5a3a, roughness: 0.85 });
  for (let i = 0; i < 4; i++) {
    const c = new Mesh(new BoxGeometry(1, 1, 1), wood);
    c.position.set(14 + (i % 2) * 1.05, 0.5 + Math.floor(i / 2) * 1.0, 6 + r() * 0.2);
    c.rotation.y = r() * 0.3;
    c.castShadow = c.receiveShadow = true;
    group.add(c);
  }
  // benches under the canopy (should stay dry)
  const bench = new Mesh(new BoxGeometry(3, 0.45, 0.6), wood);
  bench.position.set(8, 0.45, 1);
  bench.castShadow = bench.receiveShadow = true;
  group.add(bench);

  // distant hills (aerial perspective)
  const hillMat = new MeshStandardMaterial({ color: 0x4d5a3a, roughness: 0.95 });
  for (let i = 0; i < 16; i++) {
    const ang = (i / 16) * Math.PI * 2 + r() * 0.2;
    const d = 700 + r() * 900;
    const h = 60 + r() * 220;
    const m = new Mesh(new SphereGeometry(1, 24, 12), hillMat);
    m.scale.set(220 + r() * 300, h, 160 + r() * 200);
    m.position.set(Math.cos(ang) * d, -h * 0.25, Math.sin(ang) * d);
    group.add(m);
  }
  const farGround = new Mesh(new PlaneGeometry(6000, 6000), new MeshStandardMaterial({ color: 0x3a4030, roughness: 1 }));
  farGround.rotation.x = -Math.PI / 2;
  farGround.position.y = -0.05;
  group.add(farGround);

  return {
    group, lamps, neon, windows, canopyRoof: roof,
    setNight(n: number) {
      for (const l of lamps) l.visible = n > 0.05;
      for (const l of lamps) l.userData.base ??= l.intensity;
      for (const l of lamps) l.intensity = (l.userData.base as number) * n;
      for (const m of neon) { m.userData.base ??= m.emissiveIntensity; m.emissiveIntensity = (m.userData.base as number) * (0.15 + 0.85 * n); }
      for (const m of windows) m.emissiveIntensity = 0.5 * n;
    },
  };
}
