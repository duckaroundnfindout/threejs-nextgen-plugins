/**
 * "Midnight Meet": a late-night car meet at a filling station, built procedurally (three.js
 * primitives + canvas textures) around three Blender-generated cars (tools/blender/make_cars.py).
 * This file only builds the world; plugins are wired up in main.ts.
 */
import {
  BoxGeometry, BufferGeometry, CanvasTexture, Color, CylinderGeometry, Group, Mesh, MeshPhysicalMaterial, MeshStandardMaterial,
  Object3D, PlaneGeometry, PointLight, RepeatWrapping, SRGBColorSpace, SpotLight, Vector3,
} from 'three';
import type { Material, Scene } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { buildSkyline } from './backdrop';

/** Car models looked for in public/showcase (car_<name>.glb). */
export const CAR_NAMES = ['hatch', 'ev', 'apex', 'vandal', 'pocket'];

export interface CarInstance {
  root: Group;
  model: string;
  /** High-poly body meshes (candidates for Strata virtualization). */
  bodyMeshes: Mesh[];
  position: Vector3;
  yaw: number;
  paint: MeshPhysicalMaterial;
}

export interface World {
  cars: CarInstance[];
  /** Emissive materials that flicker / can be dimmed. */
  neon: MeshStandardMaterial[];
  /** Real three lights used as a baseline when GI is off. */
  practicalLights: Object3D[];
  /** Solid boxes for crowd avoidance: [x, z, halfW, halfD, yaw]. */
  obstacles: Array<[number, number, number, number, number]>;
  canopy: { center: Vector3; size: Vector3 };
  ground: Mesh;
}

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

function asphaltTexture(): { map: CanvasTexture; rough: CanvasTexture } {
  const S = 2048;
  const c = document.createElement('canvas'); c.width = c.height = S;
  const r = document.createElement('canvas'); r.width = r.height = S;
  const g = c.getContext('2d')!, gr = r.getContext('2d')!;
  const rand = rng(7);
  g.fillStyle = '#26262a'; g.fillRect(0, 0, S, S);
  gr.fillStyle = '#d8d8d8'; gr.fillRect(0, 0, S, S);
  // aggregate speckle
  for (let i = 0; i < 90000; i++) {
    const v = 26 + rand() * 46 | 0;
    g.fillStyle = `rgb(${v},${v},${v + 2})`;
    g.fillRect(rand() * S, rand() * S, 1 + rand() * 2, 1 + rand() * 2);
  }
  // patches of newer tarmac + stains
  for (let i = 0; i < 26; i++) {
    const x = rand() * S, y = rand() * S, w = 80 + rand() * 380, h = 60 + rand() * 260;
    g.fillStyle = `rgba(${rand() < 0.5 ? '10,10,12' : '52,52,56'},${0.12 + rand() * 0.2})`;
    g.fillRect(x, y, w, h);
  }
  for (let i = 0; i < 40; i++) {
    const x = rand() * S, y = rand() * S, rad = 10 + rand() * 46;
    const grd = g.createRadialGradient(x, y, 0, x, y, rad);
    grd.addColorStop(0, 'rgba(4,4,6,0.55)'); grd.addColorStop(1, 'rgba(4,4,6,0)');
    g.fillStyle = grd; g.beginPath(); g.arc(x, y, rad, 0, 7); g.fill();
    const g2 = gr.createRadialGradient(x, y, 0, x, y, rad);
    g2.addColorStop(0, 'rgba(60,60,60,0.9)'); g2.addColorStop(1, 'rgba(60,60,60,0)');
    gr.fillStyle = g2; gr.beginPath(); gr.arc(x, y, rad, 0, 7); gr.fill();
  }
  // cracks
  g.strokeStyle = 'rgba(6,6,8,0.7)'; g.lineWidth = 1.5;
  for (let i = 0; i < 30; i++) {
    let x = rand() * S, y = rand() * S; g.beginPath(); g.moveTo(x, y);
    for (let k = 0; k < 14; k++) { x += (rand() - 0.5) * 70; y += (rand() - 0.5) * 70; g.lineTo(x, y); }
    g.stroke();
  }
  // parking bays: texture covers 48 m x 48 m -> 42.67 px / m
  const M = S / 48;
  const line = (x0: number, z0: number, x1: number, z1: number, w = 0.12, col = '205,205,196') => {
    g.strokeStyle = `rgba(${col},0.82)`; g.lineWidth = w * M; g.beginPath();
    g.moveTo((x0 + 24) * M, (z0 + 24) * M); g.lineTo((x1 + 24) * M, (z1 + 24) * M); g.stroke();
    gr.strokeStyle = 'rgba(150,150,150,0.9)'; gr.lineWidth = w * M; gr.beginPath();
    gr.moveTo((x0 + 24) * M, (z0 + 24) * M); gr.lineTo((x1 + 24) * M, (z1 + 24) * M); gr.stroke();
  };
  for (let i = -5; i <= 5; i++) { line(i * 3.2 - 1.6, 3.2, i * 3.2 - 1.6, 8.8); line(i * 3.2 - 1.6, 14.2, i * 3.2 - 1.6, 19.8); }
  line(-17.6, 3.2, 17.6, 3.2); line(-17.6, 19.8, 17.6, 19.8);
  // hatched no-parking zone + yellow kerb line by the canopy
  for (let i = 0; i < 14; i++) line(-10 + i * 1.5, -1.2, -9 + i * 1.5, 0.4, 0.14, '214,170,40');
  line(-11, -1.4, 11, -1.4, 0.16, '214,170,40'); line(-11, 0.6, 11, 0.6, 0.16, '214,170,40');
  // wear: erase lines a little
  for (let i = 0; i < 5000; i++) { const v = 30 + rand() * 20 | 0; g.fillStyle = `rgba(${v},${v},${v},0.5)`; g.fillRect(rand() * S, rand() * S, 2 + rand() * 5, 1 + rand() * 3); }
  const map = new CanvasTexture(c); map.colorSpace = SRGBColorSpace; map.anisotropy = 8;
  const rough = new CanvasTexture(r); rough.anisotropy = 4;
  return { map, rough };
}

function neonSign(text: string, color: string, w: number, h: number, font = '900 150px "Arial Black", Impact, sans-serif'): { mesh: Mesh; material: MeshStandardMaterial } {
  const c = document.createElement('canvas'); c.width = 1024; c.height = Math.round(1024 * h / w);
  const g = c.getContext('2d')!;
  g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height);
  g.font = font; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.shadowColor = color; g.shadowBlur = 38; g.strokeStyle = color; g.lineWidth = 9; g.lineJoin = 'round';
  g.strokeText(text, c.width / 2, c.height / 2, c.width * 0.9);
  g.shadowBlur = 10; g.strokeStyle = '#fff'; g.lineWidth = 2.5; g.strokeText(text, c.width / 2, c.height / 2, c.width * 0.9);
  const tex = new CanvasTexture(c); tex.colorSpace = SRGBColorSpace; tex.anisotropy = 8;
  const material = new MeshStandardMaterial({ color: 0x050505, roughness: 0.6, emissive: 0xffffff, emissiveMap: tex, emissiveIntensity: 6 });
  material.userData.atmosNoWet = true;
  const mesh = new Mesh(new PlaneGeometry(w, h), material);
  return { mesh, material };
}

function emissive(color: number, intensity: number): MeshStandardMaterial {
  const m = new MeshStandardMaterial({ color: 0x020202, emissive: color, emissiveIntensity: intensity, roughness: 0.5 });
  m.userData.atmosNoWet = true;
  return m;
}

const PAINTS: Array<{ color: number; metalness: number; roughness: number; glow: number }> = [
  { color: 0xb3060b, metalness: 0.55, roughness: 0.26, glow: 0xff2030 },
  { color: 0x0a2a8c, metalness: 0.75, roughness: 0.22, glow: 0x2080ff },
  { color: 0xd8dade, metalness: 0.85, roughness: 0.20, glow: 0xffffff },
  { color: 0x0b0b0d, metalness: 0.60, roughness: 0.16, glow: 0xa020ff },
  { color: 0xff5a00, metalness: 0.35, roughness: 0.30, glow: 0xff8a10 },
  { color: 0x12a04a, metalness: 0.65, roughness: 0.24, glow: 0x20ff80 },
  { color: 0xe8c20c, metalness: 0.30, roughness: 0.30, glow: 0xffe040 },
  { color: 0x6b0fb3, metalness: 0.80, roughness: 0.22, glow: 0xff30d0 },
  { color: 0x0fb3b0, metalness: 0.70, roughness: 0.22, glow: 0x20ffff },
  { color: 0x7a1020, metalness: 0.85, roughness: 0.18, glow: 0xff4060 },
];

export async function buildWorld(scene: Scene, onProgress?: (msg: string) => void): Promise<World> {
  const neon: MeshStandardMaterial[] = [];
  const practicalLights: Object3D[] = [];
  const obstacles: World['obstacles'] = [];
  const add = <T extends Object3D>(o: T, x = 0, y = 0, z = 0): T => { o.position.set(x, y, z); scene.add(o); return o; };
  const solid = (geo: BufferGeometry, mat: Material, x: number, y: number, z: number): Mesh => {
    const m = add(new Mesh(geo, mat), x, y, z); m.castShadow = m.receiveShadow = true; return m;
  };

  // ---- ground ---------------------------------------------------------------------------------
  const { map, rough } = asphaltTexture();
  const groundMat = new MeshStandardMaterial({ map, roughnessMap: rough, roughness: 0.92, metalness: 0 });
  const ground = new Mesh(new PlaneGeometry(48, 48), groundMat);
  ground.rotation.x = -Math.PI / 2; ground.position.set(0, 0, 0); ground.receiveShadow = true; scene.add(ground);
  // surrounding apron (plain, tiled)
  const apronTex = map.clone(); apronTex.wrapS = apronTex.wrapT = RepeatWrapping; apronTex.repeat.set(5, 5); apronTex.needsUpdate = true;
  const apron = new Mesh(new PlaneGeometry(400, 400), new MeshStandardMaterial({ color: 0x2c2c30, roughness: 0.95 }));
  apron.rotation.x = -Math.PI / 2; apron.position.y = -0.02; apron.receiveShadow = true; scene.add(apron);

  const concrete = new MeshStandardMaterial({ color: 0x8b8b8e, roughness: 0.82 });
  const darkMetal = new MeshStandardMaterial({ color: 0x18191c, roughness: 0.45, metalness: 0.8 });
  const whitePanel = new MeshStandardMaterial({ color: 0xd9dadc, roughness: 0.5, metalness: 0.1 });
  const brick = new MeshStandardMaterial({ color: 0x4a2f28, roughness: 0.9 });

  // ---- canopy (filling-station forecourt) ------------------------------------------------------
  const C = { center: new Vector3(0, 5.2, -8), size: new Vector3(18, 0.7, 10) };
  solid(new BoxGeometry(C.size.x, C.size.y, C.size.z), whitePanel, C.center.x, C.center.y, C.center.z);
  const trimCyan = emissive(0x18e0ff, 9); neon.push(trimCyan);
  const trimMagenta = emissive(0xff2a9a, 9); neon.push(trimMagenta);
  add(new Mesh(new BoxGeometry(C.size.x + 0.1, 0.12, 0.08), trimCyan), 0, C.center.y - 0.18, C.center.z + C.size.z / 2 + 0.03);
  add(new Mesh(new BoxGeometry(C.size.x + 0.1, 0.12, 0.08), trimMagenta), 0, C.center.y + 0.12, C.center.z + C.size.z / 2 + 0.03);
  add(new Mesh(new BoxGeometry(0.08, 0.12, C.size.z + 0.1), trimCyan), C.size.x / 2 + 0.03, C.center.y - 0.18, C.center.z);
  add(new Mesh(new BoxGeometry(0.08, 0.12, C.size.z + 0.1), trimCyan), -C.size.x / 2 - 0.03, C.center.y - 0.18, C.center.z);
  const panelMat = emissive(0xfff1dc, 7); neon.push(panelMat);
  for (const px of [-6, -2, 2, 6]) for (const pz of [-10.5, -5.5]) {
    add(new Mesh(new BoxGeometry(2.4, 0.06, 1.0), panelMat), px, C.center.y - C.size.y / 2 - 0.03, pz);
  }
  for (const px of [-7.5, 7.5]) for (const pz of [-11, -5]) {
    solid(new BoxGeometry(0.5, 4.9, 0.5), whitePanel, px, 2.45, pz);
    solid(new BoxGeometry(0.9, 0.9, 0.9), concrete, px, 0.45, pz);
    obstacles.push([px, pz, 0.5, 0.5, 0]);
  }
  // pump islands
  const screenMat = emissive(0x4fd0ff, 4); neon.push(screenMat);
  for (const px of [-3.2, 3.2]) {
    solid(new BoxGeometry(1.2, 0.18, 4.2), concrete, px, 0.09, -8);
    for (const pz of [-9.2, -6.8]) {
      solid(new BoxGeometry(0.7, 1.7, 0.5), darkMetal, px, 1.03, pz);
      add(new Mesh(new BoxGeometry(0.72, 0.34, 0.3), screenMat), px, 1.5, pz);
    }
    obstacles.push([px, -8, 0.7, 2.2, 0]);
  }
  for (const px of [-4.5, 0, 4.5]) {
    const sl = new SpotLight(0xfff1dc, 260, 16, 1.05, 0.7, 1.6);
    sl.position.set(px, C.center.y - 0.5, C.center.z); sl.target.position.set(px, 0, C.center.z);
    scene.add(sl, sl.target); practicalLights.push(sl);
  }

  // ---- shop ------------------------------------------------------------------------------------
  solid(new BoxGeometry(22, 5.2, 8), brick, 0, 2.6, -19.5);
  solid(new BoxGeometry(22.6, 0.4, 8.6), darkMetal, 0, 5.4, -19.5);
  obstacles.push([0, -19.5, 11, 4, 0]);
  const windowMat = emissive(0xffd9a0, 3.2); neon.push(windowMat);
  for (const px of [-7.5, -2.5, 2.5, 7.5]) add(new Mesh(new PlaneGeometry(4.2, 2.6), windowMat), px, 1.9, -15.48);
  const sign1 = neonSign('NIGHT SHIFT', '#ff2aa0', 9, 1.7); add(sign1.mesh, 0, 6.6, -15.6); neon.push(sign1.material);
  solid(new BoxGeometry(9.4, 2.0, 0.2), darkMetal, 0, 6.6, -15.75);
  const sign2 = neonSign('OPEN 24H', '#30e8ff', 3.4, 0.9); add(sign2.mesh, -7.5, 4.2, -15.46); neon.push(sign2.material);
  const sign3 = neonSign('RAMEN · COFFEE', '#ffb020', 5.2, 0.8); add(sign3.mesh, 6.2, 4.2, -15.46); neon.push(sign3.material);

  // ---- totem price sign --------------------------------------------------------------------------
  solid(new BoxGeometry(0.5, 7.5, 0.5), darkMetal, -16, 3.75, 1.5);
  solid(new BoxGeometry(2.6, 3.6, 0.5), darkMetal, -16, 7.2, 1.5);
  const totem = neonSign('MEET', '#7dff6a', 2.3, 1.1); totem.mesh.rotation.y = Math.PI / 2; add(totem.mesh, -15.72, 8.1, 1.5); neon.push(totem.material);
  const totem2 = neonSign('TONIGHT', '#ff4040', 2.3, 0.8); totem2.mesh.rotation.y = Math.PI / 2; add(totem2.mesh, -15.72, 6.9, 1.5); neon.push(totem2.material);
  obstacles.push([-16, 1.5, 0.5, 0.5, 0]);

  // ---- light poles -------------------------------------------------------------------------------
  const lampMat = emissive(0xffc27a, 14); neon.push(lampMat);
  for (const [px, pz] of [[-18, 11], [18, 11], [-18, 23], [18, 23], [0, 24], [19, -6]] as const) {
    solid(new CylinderGeometry(0.09, 0.13, 8, 10), darkMetal, px, 4, pz);
    const dir = px === 0 ? 0 : -Math.sign(px);
    solid(new BoxGeometry(dir === 0 ? 0.3 : 1.6, 0.12, dir === 0 ? 1.6 : 0.3), darkMetal, px + dir * 0.7, 8, pz - (dir === 0 ? 0.7 : 0));
    add(new Mesh(new BoxGeometry(dir === 0 ? 0.26 : 0.8, 0.06, dir === 0 ? 0.8 : 0.26), lampMat), px + dir * 1.1, 7.92, pz - (dir === 0 ? 1.1 : 0));
    const pl = new PointLight(0xffc27a, 420, 34, 1.8); pl.position.set(px + dir * 1.1, 7.6, pz - (dir === 0 ? 1.1 : 0)); scene.add(pl); practicalLights.push(pl);
    obstacles.push([px, pz, 0.25, 0.25, 0]);
  }

  // ---- props: barriers, cones, containers -------------------------------------------------------
  const barrierMat = new MeshStandardMaterial({ color: 0xb9b9bb, roughness: 0.8 });
  for (let i = -3; i <= 3; i++) { solid(new BoxGeometry(3.6, 0.8, 0.5), barrierMat, i * 3.8, 0.4, 26.5); }
  obstacles.push([0, 26.5, 13.5, 0.4, 0]);
  const cont1 = new MeshStandardMaterial({ color: 0x1d5a8a, roughness: 0.6, metalness: 0.5 });
  const cont2 = new MeshStandardMaterial({ color: 0x9a3a16, roughness: 0.6, metalness: 0.5 });
  solid(new BoxGeometry(2.5, 2.6, 6.1), cont1, 21, 1.3, 14); solid(new BoxGeometry(2.5, 2.6, 6.1), cont2, 21, 3.9, 14.6);
  solid(new BoxGeometry(2.5, 2.6, 6.1), cont2, -21.5, 1.3, 17); obstacles.push([21, 14.3, 1.4, 3.4, 0], [-21.5, 17, 1.4, 3.2, 0]);
  const coneMat = new MeshStandardMaterial({ color: 0xff5a10, roughness: 0.6 });
  for (const [px, pz] of [[-11.5, 1.5], [11.5, 1.5], [-12.2, 9], [12.2, 9.5], [9.6, 21.5]] as const) solid(new CylinderGeometry(0.04, 0.2, 0.62, 12), coneMat, px, 0.31, pz);
  // light bars on tripods flanking the hero spot (classic meet lighting)
  const barMat = emissive(0xd8e6ff, 16); neon.push(barMat);
  for (const [px, pz, ry] of [[-6.5, 11.5, 0.5], [6.5, 11.5, -0.5]] as const) {
    solid(new CylinderGeometry(0.03, 0.03, 2.2, 8), darkMetal, px, 1.1, pz);
    const bar = add(new Mesh(new BoxGeometry(0.08, 1.5, 0.08), barMat), px, 1.9, pz); bar.rotation.y = ry;
  }

  buildSkyline(scene);

  // ---- cars --------------------------------------------------------------------------------------
  onProgress?.('loading cars');
  const draco = new DRACOLoader().setDecoderPath('./draco/');
  const loader = new GLTFLoader().setDRACOLoader(draco);
  // Any of these that exist are used; the first is the hero car.
  const loaded = await Promise.all(CAR_NAMES.map(async (n) => {
    try { return [n, (await loader.loadAsync(`./showcase/car_${n}.glb`)).scene] as const; } catch { return null; }
  }));
  const available = loaded.filter((e): e is NonNullable<typeof e> => e !== null);
  const models = Object.fromEntries(available);
  const names = available.map((e) => e[0]);
  draco.dispose();

  // [x, z, yaw (0 = facing +X), paint]; models are dealt round-robin, hero first.
  const layout: Array<[number, number, number, number]> = [
    [0, 11.2, Math.PI * 0.5 + 0.35, 0],      // hero, centre stage between the light bars
    [-6.4, 6.0, Math.PI / 2, 1], [-9.6, 6.1, Math.PI / 2 + 0.04, 4], [-12.8, 5.9, Math.PI / 2, 3],
    [6.4, 6.0, Math.PI / 2, 5], [9.6, 6.1, Math.PI / 2 - 0.05, 2], [12.8, 6.0, Math.PI / 2, 7],
    [-8.0, 17.0, -Math.PI / 2, 9], [-11.2, 17.1, -Math.PI / 2, 8], [8.0, 17.0, -Math.PI / 2 + 0.06, 6],
    [11.2, 16.9, -Math.PI / 2, 3], [-3.2, -5.6, 0.0, 2], [3.3, -10.3, Math.PI, 0],
  ];
  const cars: CarInstance[] = [];
  for (let li = 0; li < layout.length && names.length; li++) {
    const [x, z, yaw, pi] = layout[li];
    const model = names[li % names.length];
    const root = models[model].clone(true) as Group;
    const P = PAINTS[pi % PAINTS.length];
    let paint!: MeshPhysicalMaterial;
    const mats = new Map<Material, Material>();
    const bodyMeshes: Mesh[] = [];
    root.traverse((o) => {
      const m = o as Mesh;
      if (!m.isMesh) return;
      m.castShadow = m.receiveShadow = true;
      const src = m.material as MeshPhysicalMaterial;
      let mat = mats.get(src);
      if (!mat) {
        if (src.name === 'CarPaint') {
          paint = src.clone(); paint.color.setHex(P.color); paint.metalness = P.metalness; paint.roughness = P.roughness;
          paint.clearcoat = 1; paint.clearcoatRoughness = 0.04; mat = paint;
        } else if (src.name === 'CarUnderglow') {
          const g = src.clone(); g.emissive = new Color(P.glow); g.emissiveIntensity = 14; g.userData.atmosNoWet = true; neon.push(g); mat = g;
        } else if (src.name === 'CarHeadlight' || src.name === 'CarTaillight' || src.name === 'CarDRL' || src.name === 'CarIndicator') {
          const g = src.clone(); g.userData.atmosNoWet = true; mat = g;
        } else mat = src;
        mats.set(src, mat);
      }
      m.material = mat;
      if (m.name.includes('body')) bodyMeshes.push(m);
    });
    root.position.set(x, 0, z); root.rotation.y = yaw;
    scene.add(root);
    cars.push({ root, model, bodyMeshes, position: new Vector3(x, 0, z), yaw, paint });
    obstacles.push([x, z, 2.5, 1.15, yaw]);
  }
  return { cars, neon, practicalLights, obstacles, canopy: C, ground };
}
