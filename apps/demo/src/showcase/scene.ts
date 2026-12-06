/**
 * "Midnight Meet": a late-night car meet at a filling station that sells the plugins. The set is
 * Blender-modelled props (tools/blender/props -> public/props/props.glb, see props.ts) dressed with
 * canvas-textured neon, around the shared Blender-generated cars (../shared/cars.ts).
 * This file only builds the world; plugins are wired up in main.ts.
 */
import {
  BoxGeometry, CanvasTexture, Group, Mesh, MeshPhysicalMaterial, MeshStandardMaterial,
  Object3D, PlaneGeometry, SRGBColorSpace, SpotLight, Vector3,
} from 'three';
import type { Scene } from 'three';
import { CAR_NAMES, loadCars } from '../shared/cars';
import type { Car } from '../shared/cars';
import { buildSkyline } from './backdrop';
import { buildDetails, corrugationTexture } from './details';
import { loadProps } from './props';
import type { Props } from './props';

/** Car models looked for in public/showcase (car_<name>.glb). */
export { CAR_NAMES };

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
  /** Cars whose headlights are on: main.ts gives them Lumina spot lights. */
  lit: Car[];
  /** Car objects as made by the library (same order as `cars`). */
  made: Car[];
  props: Props;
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

export async function buildWorld(scene: Scene, onProgress?: (msg: string) => void): Promise<World> {
  const neon: MeshStandardMaterial[] = [];
  const practicalLights: Object3D[] = [];
  const obstacles: World['obstacles'] = [];
  const add = <T extends Object3D>(o: T, x = 0, y = 0, z = 0): T => { o.position.set(x, y, z); scene.add(o); return o; };
  const spot = (x: number, y: number, z: number, color: number, intensity: number, angle: number, range: number, radius = 0.15, tx = x, tz = z) => {
    const sl = new SpotLight(color, intensity, range, angle, 0.75, 1.8);
    sl.position.set(x, y, z); sl.target.position.set(tx, 0, tz); sl.userData.luminaRadius = radius;
    scene.add(sl, sl.target); practicalLights.push(sl); return sl;
  };

  // ---- ground ---------------------------------------------------------------------------------
  const { map, rough } = asphaltTexture();
  const groundMat = new MeshStandardMaterial({ name: 'lot', map, roughnessMap: rough, roughness: 0.92, metalness: 0 });
  const ground = new Mesh(new PlaneGeometry(48, 48), groundMat);
  ground.rotation.x = -Math.PI / 2; ground.position.set(0, 0, 0); ground.receiveShadow = true; scene.add(ground);
  const apron = new Mesh(new PlaneGeometry(400, 400), new MeshStandardMaterial({ name: 'asphalt', color: 0x2c2c30, roughness: 0.95 }));
  apron.rotation.x = -Math.PI / 2; apron.position.y = -0.02; apron.receiveShadow = true; scene.add(apron);

  onProgress?.('loading props');
  const props = await loadProps(scene, neon);

  // ---- canopy + pump islands -------------------------------------------------------------------
  const C = { center: new Vector3(0, 5.35, -8), size: new Vector3(18, 1.0, 10) };
  props.place('canopy', 0, 0);
  for (const px of [-3.2, 3.2]) { props.place('island', px, -8); obstacles.push([px, -8, 0.75, 2.6, 0]); }
  for (const px of [-7.5, 7.5]) for (const pz of [-11, -5]) obstacles.push([px, pz, 0.5, 0.5, 0]);
  // downlight pools under the canopy (the 15 emissive lenses light the GI; these give crisp pools)
  for (const px of [-6.4, 0, 6.4]) for (const pz of [-11, -5]) spot(px, 4.7, pz, 0xfff1dc, 32, 1.0, 12, 0.25);
  const brand = neonSign('NEXTGEN  FUEL', '#ffffff', 7.5, 0.62); add(brand.mesh, 0, 5.55, -2.86); neon.push(brand.material);
  brand.material.emissiveIntensity = 4;
  const brandBack = neonSign('NEXTGEN  FUEL', '#ffffff', 7.5, 0.62); brandBack.mesh.rotation.y = Math.PI; add(brandBack.mesh, 0, 5.55, -13.14); neon.push(brandBack.material);

  // ---- shop ------------------------------------------------------------------------------------
  props.place('shop', 0, 0);
  const sign1 = neonSign('NIGHT SHIFT', '#ff2aa0', 9, 1.7); add(sign1.mesh, 0, 6.6, -15.69); neon.push(sign1.material);
  const sign2 = neonSign('OPEN 24H', '#30e8ff', 3.4, 0.9); add(sign2.mesh, -7.5, 4.2, -15.24); neon.push(sign2.material);
  const sign3 = neonSign('RAMEN · COFFEE', '#ffb020', 5.2, 0.8); add(sign3.mesh, 6.2, 4.2, -15.24); neon.push(sign3.material);
  for (const px of [-9.2, -3.4, 2.4, 8.8]) spot(px, 5.2, -14.6, 0xffd9a0, 10, 0.9, 7, 0.1, px, -15.6);

  // ---- totem price sign --------------------------------------------------------------------------
  props.place('totem', -16, 1.5);
  const totem = neonSign('MEET TONIGHT', '#7dff6a', 2.4, 0.5); totem.mesh.rotation.y = Math.PI / 2; add(totem.mesh, -15.69, 8.05, 1.5); neon.push(totem.material);
  obstacles.push([-16, 1.5, 0.4, 1.5, 0]);

  // ---- containers (corrugated boxes are what containers are) --------------------------------------
  const corr = corrugationTexture();
  const cont1 = new MeshStandardMaterial({ name: 'container', color: 0x1d5a8a, roughness: 0.6, metalness: 0.5, bumpMap: corr, bumpScale: 6 });
  const cont2 = new MeshStandardMaterial({ name: 'container', color: 0x9a3a16, roughness: 0.6, metalness: 0.5, bumpMap: corr, bumpScale: 6 });
  const box = (w: number, h: number, d: number, m: MeshStandardMaterial, x: number, y: number, z: number) => { const o = add(new Mesh(new BoxGeometry(w, h, d), m), x, y, z); o.castShadow = o.receiveShadow = true; return o; };
  box(2.5, 2.6, 6.1, cont1, 21, 1.3, 14); box(2.5, 2.6, 6.1, cont2, 21, 3.9, 14.6);
  box(2.5, 2.6, 6.1, cont2, -21.5, 1.3, 17); obstacles.push([21, 14.3, 1.4, 3.4, 0], [-21.5, 17, 1.4, 3.2, 0]);

  // ---- meet lighting: LED light stands flanking the hero spot -------------------------------------
  for (const [px, pz] of [[-5.6, 12.6], [5.4, 13.4], [-4.8, 8.4]] as const) props.place('lightstand', px, pz);

  buildSkyline(scene);
  buildDetails(scene, { neon, practicalLights, obstacles, props, spot });

  // ---- cars --------------------------------------------------------------------------------------
  onProgress?.('loading cars');
  const lib = await loadCars(CAR_NAMES);
  const names = lib.names;
  const prefer = (...want: string[]) => want.find((n) => names.includes(n)) ?? names[0];
  const hero = prefer('super', 'jdm', 'ev');
  const others = names.filter((n) => n !== hero);
  // [x, z, yaw (0 = facing +X), paint, model ('' = round-robin), lights on]
  const layout: Array<[number, number, number, number, string, boolean]> = [
    [0.4, 11.0, -Math.PI * 0.5 + 0.55, 0, hero, true],              // hero, centre stage between the light stands
    [-6.4, 6.0, Math.PI / 2, 1, '', false], [-9.6, 6.1, Math.PI / 2 + 0.04, 4, '', true], [-12.8, 5.9, Math.PI / 2, 3, '', false],
    [6.4, 6.0, Math.PI / 2, 5, '', false], [9.6, 6.1, Math.PI / 2 - 0.05, 2, '', false], [12.8, 6.0, Math.PI / 2, 7, '', true],
    [-8.0, 17.0, -Math.PI / 2, 9, '', false], [-11.2, 17.1, -Math.PI / 2, 8, '', false], [8.0, 17.0, -Math.PI / 2 + 0.06, 6, '', false],
    [11.2, 16.9, -Math.PI / 2, 3, '', true], [-3.2, -5.9, 0.0, 2, '', true], [3.3, -10.3, Math.PI, 0, '', false],
  ];
  const cars: CarInstance[] = [], made: Car[] = [], lit: Car[] = [];
  let rr = 0;
  for (const [x, z, yaw, pi, model, on] of layout) {
    const name = model || others[rr++ % Math.max(1, others.length)] || hero;
    const car = lib.make(name, { paint: pi, underglow: pi % 3 !== 1 });
    if (car.underglow) neon.push(car.underglow);
    car.root.position.set(x, 0, z); car.root.rotation.y = yaw;
    scene.add(car.root);
    cars.push({ root: car.root, model: car.model, bodyMeshes: car.bodyMeshes, position: new Vector3(x, 0, z), yaw, paint: car.paint });
    made.push(car); if (on) lit.push(car);
    obstacles.push([x, z, 2.5, 1.15, yaw]);
  }
  // keep wandering spectators out of the hero camera's foreground (invisible to everything else)
  obstacles.push([-0.4, 15.0, 6.6, 2.6, 0]);
  { // ...and off the hero car's camera-facing flank (local +Z side), so the hero shot sees the whole car
    const [hx, hz, hy] = layout[0];
    obstacles.push([hx + Math.sin(hy) * 2.0, hz + Math.cos(hy) * 2.0, 3.0, 0.9, hy]);
  }
  return { cars, made, lit, neon, practicalLights, obstacles, canopy: C, ground, props };
}
