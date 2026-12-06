/**
 * Lens demo scene: everything that aliases. Power lines against a bright sky, a picket fence, an
 * alpha-tested chain-link fence, alpha-tested foliage cards, grass blades, corrugated metal,
 * chrome / gold / clear-coat speculars, thin neon tubes, and moving objects (windmill rotor, a
 * car driving along the road, a desk fan) so object motion vectors and ghosting can be judged.
 * All procedural.
 */
import {
  BackSide,
  BoxGeometry,
  CanvasTexture,
  CatmullRomCurve3,
  Color,
  CylinderGeometry,
  DirectionalLight,
  DoubleSide,
  Float32BufferAttribute,
  BufferGeometry,
  Group,
  HemisphereLight,
  InstancedMesh,
  MathUtils,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  Object3D,
  PlaneGeometry,
  PMREMGenerator,
  PointLight,
  Quaternion,
  RepeatWrapping,
  SRGBColorSpace,
  Scene,
  SphereGeometry,
  TorusKnotGeometry,
  TubeGeometry,
  Vector3,
} from 'three';
import type { WebGLRenderer } from 'three';

export interface LensWorld {
  update(t: number, dt: number): void;
  sun: DirectionalLight;
  movers: Object3D[];
}

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function canvasTexture(size: number, draw: (g: CanvasRenderingContext2D, s: number) => void, srgb = true): CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  draw(c.getContext('2d')!, size);
  const t = new CanvasTexture(c);
  t.wrapS = t.wrapT = RepeatWrapping;
  t.anisotropy = 8;
  if (srgb) t.colorSpace = SRGBColorSpace;
  return t;
}

export function buildLensWorld(scene: Scene, night: boolean, externalSky = false, renderer?: WebGLRenderer): LensWorld {
  const rand = rng(7);
  const movers: Object3D[] = [];

  // ---------------- sky + lights ----------------
  const skyGeo = new SphereGeometry(450, 32, 16);
  const top = night ? new Color(0x02040c) : new Color(0x3f78c8);
  const hor = night ? new Color(0x0b1024) : new Color(0xd6e6f5);
  const cols: number[] = [];
  const pos = skyGeo.getAttribute('position');
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i) / 450;
    const c = hor.clone().lerp(top, Math.pow(Math.max(y, 0), 0.6));
    const k = night ? 1 : 2.2;
    cols.push(c.r * k, c.g * k, c.b * k);
  }
  skyGeo.setAttribute('color', new Float32BufferAttribute(cols, 3));
  const sky = new Mesh(skyGeo, new MeshBasicMaterial({ vertexColors: true, side: BackSide, depthWrite: false, fog: false }));
  sky.renderOrder = -1;
  sky.userData.lensVelocity = false;
  if (!externalSky) {
    scene.add(sky);
    if (renderer) {
      // image-based lighting from the same gradient sky (metals need something to reflect)
      const envScene = new Scene();
      const envSky = sky.clone();
      envScene.add(envSky);
      const ground = new Mesh(new PlaneGeometry(2000, 2000), new MeshBasicMaterial({ color: night ? 0x050505 : 0x3a4030 }));
      ground.rotation.x = -Math.PI / 2;
      ground.position.y = -2;
      envScene.add(ground);
      const pmrem = new PMREMGenerator(renderer);
      scene.environment = pmrem.fromScene(envScene, 0.02, 0.1, 1000).texture;
      scene.environmentIntensity = night ? 0.3 : 0.6;
      pmrem.dispose();
    }
  }

  const hemi = new HemisphereLight(night ? 0x223355 : 0xbfd8ff, night ? 0x080808 : 0x50483a, night ? 0.15 : 1.1);
  if (!externalSky) scene.add(hemi);
  const sun = new DirectionalLight(night ? 0x8899cc : 0xfff1dc, night ? 0.25 : 3.2);
  sun.position.set(30, 40, 18);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  const sc = sun.shadow.camera;
  sc.left = -40; sc.right = 40; sc.top = 40; sc.bottom = -40; sc.near = 1; sc.far = 140;
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.03;
  scene.add(sun, sun.target);

  // ---------------- ground ----------------
  const groundTex = canvasTexture(512, (g, s) => {
    g.fillStyle = '#4b5a33'; g.fillRect(0, 0, s, s);
    for (let i = 0; i < 9000; i++) {
      const v = 60 + Math.floor(rand() * 60);
      g.fillStyle = `rgb(${v * 0.75},${v},${v * 0.5})`;
      g.fillRect(rand() * s, rand() * s, 1 + rand() * 2, 1 + rand() * 3);
    }
  });
  groundTex.repeat.set(60, 60);
  const ground = new Mesh(new PlaneGeometry(400, 400), new MeshStandardMaterial({ map: groundTex, roughness: 0.95 }));
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  // road with lane markings (fine high-contrast lines at grazing angles)
  const roadTex = canvasTexture(512, (g, s) => {
    g.fillStyle = '#2a2a2c'; g.fillRect(0, 0, s, s);
    for (let i = 0; i < 6000; i++) { const v = 30 + rand() * 40; g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(rand() * s, rand() * s, 1, 1); }
    g.fillStyle = '#e8e2d0';
    g.fillRect(s * 0.49, 0, s * 0.02, s * 0.5);
    g.fillRect(s * 0.02, 0, s * 0.012, s); g.fillRect(s * 0.966, 0, s * 0.012, s);
  });
  roadTex.repeat.set(1, 30);
  const road = new Mesh(new PlaneGeometry(8, 240), new MeshStandardMaterial({ map: roadTex, roughness: night ? 0.35 : 0.7, metalness: 0 }));
  road.rotation.x = -Math.PI / 2;
  road.position.set(0, 0.01, -60);
  road.receiveShadow = true;
  scene.add(road);

  const poleMat = new MeshStandardMaterial({ color: 0x5a4a3a, roughness: 0.8 });
  const wireMat = new MeshStandardMaterial({ color: 0x111111, roughness: 0.4, metalness: 0.6 });
  const metal = new MeshStandardMaterial({ color: 0x9aa0a8, roughness: 0.25, metalness: 1 });

  // ---------------- power lines ----------------
  const poles: Vector3[] = [];
  for (let i = 0; i < 8; i++) {
    const p = new Vector3(6.5, 0, 12 - i * 22);
    poles.push(p);
    const pole = new Mesh(new CylinderGeometry(0.12, 0.16, 10, 10), poleMat);
    pole.position.set(p.x, 5, p.z);
    pole.castShadow = true;
    scene.add(pole);
    const arm = new Mesh(new BoxGeometry(3.2, 0.12, 0.12), poleMat);
    arm.position.set(p.x, 9.3, p.z);
    arm.castShadow = true;
    scene.add(arm);
    for (const dx of [-1.4, -0.5, 0.5, 1.4]) {
      const ins = new Mesh(new CylinderGeometry(0.05, 0.05, 0.25, 6), new MeshStandardMaterial({ color: 0x334455, roughness: 0.2 }));
      ins.position.set(p.x + dx, 9.5, p.z);
      scene.add(ins);
    }
  }
  for (let i = 0; i + 1 < poles.length; i++) {
    for (const dx of [-1.4, -0.5, 0.5, 1.4]) {
      const a = new Vector3(poles[i].x + dx, 9.6, poles[i].z);
      const b = new Vector3(poles[i + 1].x + dx, 9.6, poles[i + 1].z);
      const pts: Vector3[] = [];
      for (let k = 0; k <= 16; k++) {
        const t = k / 16;
        const p = a.clone().lerp(b, t);
        p.y -= Math.sin(t * Math.PI) * 0.9;
        pts.push(p);
      }
      const wire = new Mesh(new TubeGeometry(new CatmullRomCurve3(pts), 48, 0.012, 4, false), wireMat);
      scene.add(wire);
    }
  }
  // cross wires to a house in the distance, nearly horizontal against the sky
  for (let k = 0; k < 3; k++) {
    const a = new Vector3(6.5 - 1.4 + k * 0.9, 9.6, 12);
    const b = new Vector3(-30, 6 + k * 0.4, -10);
    const pts: Vector3[] = [];
    for (let j = 0; j <= 16; j++) { const t = j / 16; const p = a.clone().lerp(b, t); p.y -= Math.sin(t * Math.PI) * 1.2; pts.push(p); }
    scene.add(new Mesh(new TubeGeometry(new CatmullRomCurve3(pts), 64, 0.01, 4, false), wireMat));
  }

  // ---------------- picket fence (instanced thin boxes) ----------------
  const pickets = 260;
  const picketMat = new MeshStandardMaterial({ color: 0xeeeae0, roughness: 0.6 });
  const pk = new InstancedMesh(new BoxGeometry(0.045, 1.1, 0.03), picketMat, pickets);
  const m4 = new Matrix4();
  for (let i = 0; i < pickets; i++) {
    m4.makeTranslation(-4.6, 0.55, 14 - i * 0.13);
    pk.setMatrixAt(i, m4);
  }
  pk.castShadow = true;
  scene.add(pk);
  for (const y of [0.3, 0.85]) {
    const rail = new Mesh(new BoxGeometry(0.05, 0.06, pickets * 0.13), picketMat);
    rail.position.set(-4.62, y, 14 - (pickets * 0.13) / 2);
    rail.castShadow = true;
    scene.add(rail);
  }

  // ---------------- chain-link fence (alpha tested) ----------------
  const chainTex = canvasTexture(128, (g, s) => {
    g.clearRect(0, 0, s, s);
    g.strokeStyle = '#c8ccd0';
    g.lineWidth = 5;
    g.beginPath();
    g.moveTo(0, 0); g.lineTo(s, s);
    g.moveTo(s, 0); g.lineTo(0, s);
    g.moveTo(-s / 2, s / 2); g.lineTo(s / 2, -s / 2);
    g.moveTo(s / 2, s * 1.5); g.lineTo(s * 1.5, s / 2);
    g.moveTo(-s / 2, s / 2); g.lineTo(s / 2, s * 1.5);
    g.moveTo(s / 2, -s / 2); g.lineTo(s * 1.5, s / 2);
    g.stroke();
  });
  chainTex.repeat.set(70, 8);
  const chain = new Mesh(
    new PlaneGeometry(28, 3.2),
    new MeshStandardMaterial({ map: chainTex, alphaTest: 0.5, side: DoubleSide, metalness: 0.8, roughness: 0.35 }),
  );
  chain.position.set(-11, 1.6, -6);
  chain.rotation.y = 0.35;
  chain.castShadow = true;
  scene.add(chain);
  for (let i = 0; i <= 7; i++) {
    const post = new Mesh(new CylinderGeometry(0.04, 0.04, 3.3, 8), metal);
    const t = i / 7 - 0.5;
    post.position.set(chain.position.x + Math.cos(0.35) * t * 28, 1.65, chain.position.z - Math.sin(0.35) * t * 28);
    scene.add(post);
  }

  // ---------------- foliage: alpha-tested leaf cards ----------------
  const leafTex = canvasTexture(256, (g, s) => {
    g.clearRect(0, 0, s, s);
    for (let i = 0; i < 60; i++) {
      const x = rand() * s, y = rand() * s, a = rand() * Math.PI;
      g.save(); g.translate(x, y); g.rotate(a);
      const v = 70 + rand() * 80;
      g.fillStyle = `rgb(${v * 0.45},${v},${v * 0.3})`;
      g.beginPath(); g.ellipse(0, 0, 4 + rand() * 4, 12 + rand() * 10, 0, 0, Math.PI * 2); g.fill();
      g.restore();
    }
  });
  const leafMat = new MeshStandardMaterial({ map: leafTex, alphaTest: 0.5, side: DoubleSide, roughness: 0.7 });
  const trunkMat = new MeshStandardMaterial({ color: 0x4a3a2a, roughness: 0.9 });
  const cards = 260;
  const treeSpots = [[-14, 8], [-20, -4], [-9, -18], [14, -10], [18, 4], [-26, 14], [24, -26], [-16, -34]];
  const cardGeo = new PlaneGeometry(1.4, 1.4);
  const q = new Quaternion(), e = new Vector3(), sVec = new Vector3();
  for (const [x, z] of treeSpots) {
    const h = 5 + rand() * 3;
    const trunk = new Mesh(new CylinderGeometry(0.18, 0.3, h, 8), trunkMat);
    trunk.position.set(x, h / 2, z);
    trunk.castShadow = true;
    scene.add(trunk);
    const crown = new InstancedMesh(cardGeo, leafMat, cards);
    for (let i = 0; i < cards; i++) {
      const r = Math.cbrt(rand()) * 2.6;
      const th = rand() * Math.PI * 2, ph = Math.acos(2 * rand() - 1);
      e.set(x + r * Math.sin(ph) * Math.cos(th), h + 1.2 + r * Math.cos(ph) * 0.8, z + r * Math.sin(ph) * Math.sin(th));
      q.setFromAxisAngle(new Vector3(rand() - 0.5, rand() - 0.5, rand() - 0.5).normalize(), rand() * Math.PI);
      sVec.setScalar(0.6 + rand() * 0.6);
      m4.compose(e, q, sVec);
      crown.setMatrixAt(i, m4);
    }
    crown.castShadow = true;
    crown.receiveShadow = true;
    scene.add(crown);
  }

  // ---------------- grass blades (thin triangles) ----------------
  const blade = new BufferGeometry();
  blade.setAttribute('position', new Float32BufferAttribute([-0.012, 0, 0, 0.012, 0, 0, 0, 0.35, 0], 3));
  blade.setAttribute('normal', new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  const grassMat = new MeshStandardMaterial({ color: 0x5f8a2e, roughness: 0.8, side: DoubleSide });
  const grassN = 30000;
  const grass = new InstancedMesh(blade, grassMat, grassN);
  for (let i = 0; i < grassN; i++) {
    let gx = -4 + (rand() - 0.5) * 2.2 - rand() * 18;
    const gz = 16 - rand() * 40;
    if (gx > -4.2) gx -= 1.5;
    e.set(gx, 0, gz);
    q.setFromAxisAngle(new Vector3(0, 1, 0), rand() * Math.PI);
    const tilt = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), (rand() - 0.5) * 0.5);
    q.multiply(tilt);
    sVec.set(1, 0.6 + rand() * 0.9, 1);
    m4.compose(e, q, sVec);
    grass.setMatrixAt(i, m4);
  }
  grass.receiveShadow = true;
  scene.add(grass);

  // ---------------- corrugated metal shed ----------------
  const ridges = 90;
  const shed = new Group();
  const ribGeo = new CylinderGeometry(0.035, 0.035, 6, 6, 1, true);
  ribGeo.rotateZ(Math.PI / 2);
  const ribs = new InstancedMesh(ribGeo, new MeshStandardMaterial({ color: 0xb8bcc2, roughness: 0.2, metalness: 1 }), ridges);
  for (let i = 0; i < ridges; i++) {
    m4.makeTranslation(0, 0, i * 0.065);
    ribs.setMatrixAt(i, m4);
  }
  ribs.castShadow = true;
  shed.add(ribs);
  const wall = new Mesh(new BoxGeometry(6, 3, 5.8), new MeshStandardMaterial({ color: 0x8a5a3a, roughness: 0.85 }));
  wall.position.set(0, -1.6, 2.9);
  wall.castShadow = wall.receiveShadow = true;
  shed.add(wall);
  shed.position.set(12, 3.2, -2);
  shed.rotation.set(0, -0.4, 0.12);
  scene.add(shed);

  // ---------------- speculars ----------------
  const chrome = new Mesh(new SphereGeometry(0.9, 64, 32), new MeshStandardMaterial({ color: 0xffffff, roughness: 0.04, metalness: 1 }));
  chrome.position.set(2.2, 0.9, 6);
  chrome.castShadow = true;
  scene.add(chrome);
  const gold = new Mesh(new TorusKnotGeometry(0.55, 0.16, 220, 24), new MeshStandardMaterial({ color: 0xffc860, roughness: 0.12, metalness: 1 }));
  gold.position.set(-1.6, 1.3, 4.5);
  gold.castShadow = true;
  scene.add(gold);
  // a field of small glossy spheres: sub-pixel highlights = specular shimmer
  const ballGeo = new SphereGeometry(0.07, 12, 8);
  const balls = new InstancedMesh(ballGeo, new MeshStandardMaterial({ color: 0xdddddd, roughness: 0.08, metalness: 1 }), 400);
  for (let i = 0; i < 400; i++) {
    m4.makeTranslation(1 + (i % 20) * 0.22 + rand() * 0.05, 0.07, 1 - Math.floor(i / 20) * 0.22);
    balls.setMatrixAt(i, m4);
  }
  scene.add(balls);

  // ---------------- car (moving rigid object) ----------------
  const car = new Group();
  const paint = new MeshPhysicalMaterial({ color: 0x0f9db0, roughness: 0.25, metalness: 0.6, clearcoat: 1, clearcoatRoughness: 0.05 });
  const body = new Mesh(new BoxGeometry(1.8, 0.6, 4.2), paint);
  body.position.y = 0.6;
  const cabin = new Mesh(new BoxGeometry(1.6, 0.5, 2.0), new MeshPhysicalMaterial({ color: 0x111a20, roughness: 0.05, metalness: 0.2, clearcoat: 1 }));
  cabin.position.set(0, 1.12, -0.2);
  car.add(body, cabin);
  const wheelGeo = new CylinderGeometry(0.34, 0.34, 0.25, 20);
  wheelGeo.rotateZ(Math.PI / 2);
  for (const [wx, wz] of [[-0.9, 1.3], [0.9, 1.3], [-0.9, -1.3], [0.9, -1.3]]) {
    const w = new Mesh(wheelGeo, new MeshStandardMaterial({ color: 0x151515, roughness: 0.6 }));
    w.position.set(wx, 0.34, wz);
    car.add(w);
  }
  const tail = new Mesh(new BoxGeometry(1.5, 0.08, 0.04), new MeshBasicMaterial({ color: new Color(6, 0.2, 0.1) }));
  tail.position.set(0, 0.75, 2.11);
  car.add(tail);
  car.traverse((o) => { o.castShadow = true; });
  scene.add(car);
  movers.push(car);

  // ---------------- windmill (rotating thin blades) ----------------
  const mill = new Group();
  const tower = new Mesh(new CylinderGeometry(0.08, 0.14, 8, 10), metal);
  tower.position.y = 4;
  mill.add(tower);
  const rotor = new Group();
  for (let i = 0; i < 12; i++) {
    const bladeM = new Mesh(new BoxGeometry(0.06, 1.8, 0.01), new MeshStandardMaterial({ color: 0xe0e0e0, roughness: 0.3, metalness: 0.5 }));
    bladeM.position.y = 0.95;
    const arm = new Group();
    arm.rotation.z = (i / 12) * Math.PI * 2;
    arm.add(bladeM);
    rotor.add(arm);
  }
  rotor.position.set(0, 8, 0.2);
  rotor.traverse((o) => { o.castShadow = true; });
  mill.add(rotor);
  mill.position.set(-6, 0, -14);
  scene.add(mill);
  movers.push(rotor);

  // ---------------- neon sign (thin emissive tubes) ----------------
  const neon = new Group();
  const neonPaths: Array<[number, number][]> = [
    [[0, 0], [0, 1], [0.6, 0], [0.6, 1]],            // N
    [[1.4, 0], [0.9, 0], [0.9, 1], [1.4, 1]],        // C (ish)
    [[1.7, 0], [1.7, 1], [2.2, 1], [2.2, 0.5], [1.7, 0.5]], // P
  ];
  const colors = [new Color(0.2, 4, 6), new Color(8, 0.6, 3), new Color(6, 3, 0.4)];
  neonPaths.forEach((p, i) => {
    const pts = p.map(([x, y]) => new Vector3(x, y, 0));
    const tube = new Mesh(new TubeGeometry(new CatmullRomCurve3(pts, false, 'catmullrom', 0.05), 80, 0.02, 6, false), new MeshBasicMaterial({ color: colors[i] }));
    neon.add(tube);
  });
  neon.position.set(10.5, 3.4, 1.4);
  neon.rotation.y = -0.4;
  neon.scale.setScalar(1.3);
  scene.add(neon);
  const neonLight = new PointLight(0xff4fa0, night ? 6 : 2, 8, 2);
  neonLight.position.set(11, 3.5, 2.5);
  scene.add(neonLight);

  if (night) {
    for (let i = 0; i < 5; i++) {
      const l = new PointLight(0xffc27a, 25, 18, 2);
      l.position.set(3.6, 5.5, 8 - i * 14);
      scene.add(l);
      const bulb = new Mesh(new SphereGeometry(0.12, 12, 8), new MeshBasicMaterial({ color: new Color(30, 20, 10) }));
      bulb.position.copy(l.position);
      scene.add(bulb);
    }
  }

  let carT = 0;
  return {
    sun,
    movers,
    update(t, dt) {
      rotor.rotation.z = t * 1.1;
      carT += dt;
      const z = 10 - ((carT * 7) % 80);
      car.position.set(1.8, 0, z);
      car.rotation.y = Math.PI;
      gold.rotation.y = t * 0.4;
      void MathUtils;
    },
  };
}
