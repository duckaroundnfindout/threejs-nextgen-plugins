/**
 * Set dressing for "Midnight Meet": the shop interior, street furniture, lamps, festoons, power lines,
 * trees and the street. Hard-surface props come from props.glb (props.ts); this file places them and
 * adds the procedural bits (stock on shelves, chain-link, cables, festoon bulbs).
 */
import {
  BoxGeometry, BufferGeometry, CanvasTexture, CatmullRomCurve3, Color, DoubleSide, ExtrudeGeometry,
  InstancedMesh, Matrix4, Mesh, MeshStandardMaterial, Object3D, PlaneGeometry,
  PointLight, RepeatWrapping, SRGBColorSpace, Shape, SphereGeometry, TubeGeometry, Vector3,
} from 'three';
import type { Material, Scene, SpotLight } from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { Props } from './props';

export interface DetailContext {
  neon: MeshStandardMaterial[];
  practicalLights: Object3D[];
  obstacles: Array<[number, number, number, number, number]>;
  props: Props;
  spot: (x: number, y: number, z: number, color: number, intensity: number, angle: number, range: number, radius?: number, tx?: number, tz?: number) => SpotLight;
}

const rng = (seed: number) => { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); };

function canvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  return [c, c.getContext('2d')!];
}

/** Height texture for corrugated container sides. */
export function corrugationTexture(): CanvasTexture {
  const [c, g] = canvas(256, 8);
  for (let x = 0; x < 256; x++) { const v = 128 + 120 * Math.sin((x / 256) * Math.PI * 2 * 8) | 0; g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(x, 0, 1, 8); }
  const t = new CanvasTexture(c); t.wrapS = t.wrapT = RepeatWrapping; t.repeat.set(3, 1); return t;
}

function chainLink(): CanvasTexture {
  const S = 128; const [c, g] = canvas(S, S);
  g.clearRect(0, 0, S, S); g.strokeStyle = '#9aa0a6'; g.lineWidth = 7;
  g.beginPath(); g.moveTo(0, S / 2); g.lineTo(S / 2, 0); g.lineTo(S, S / 2); g.lineTo(S / 2, S); g.closePath(); g.stroke();
  const t = new CanvasTexture(c); t.wrapS = t.wrapT = RepeatWrapping; t.colorSpace = SRGBColorSpace; t.anisotropy = 8; return t;
}

function roadTexture(): CanvasTexture {
  const [c, g] = canvas(512, 512), rand = rng(5);
  g.fillStyle = '#1b1b1e'; g.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 30000; i++) { const v = 18 + rand() * 34 | 0; g.fillStyle = `rgb(${v},${v},${v + 1})`; g.fillRect(rand() * 512, rand() * 512, 2, 2); }
  g.fillStyle = 'rgba(210,205,190,0.85)'; g.fillRect(0, 14, 512, 7); g.fillRect(0, 491, 512, 7);
  g.fillStyle = 'rgba(215,180,60,0.85)'; g.fillRect(40, 252, 230, 8);
  const t = new CanvasTexture(c); t.colorSpace = SRGBColorSpace; t.wrapS = t.wrapT = RepeatWrapping; t.anisotropy = 8; return t;
}

export function buildDetails(scene: Scene, ctx: DetailContext): void {
  const { neon, practicalLights, obstacles, props, spot } = ctx;
  const P = props.place;
  const add = <T extends Object3D>(o: T, x = 0, y = 0, z = 0): T => { o.position.set(x, y, z); scene.add(o); return o; };
  const solid = (geo: BufferGeometry, mat: Material, x: number, y: number, z: number): Mesh => {
    const m = add(new Mesh(geo, mat), x, y, z); m.castShadow = m.receiveShadow = true; return m;
  };
  const box = (w: number, h: number, d: number, mat: Material, x: number, y: number, z: number) => solid(new BoxGeometry(w, h, d), mat, x, y, z);
  const glow = (color: number, intensity: number) => {
    const m = new MeshStandardMaterial({ color: 0x020202, emissive: color, emissiveIntensity: intensity, roughness: 0.5 });
    m.userData.atmosNoWet = true; neon.push(m); return m;
  };
  const rand = rng(404);
  const m4 = new Matrix4();
  const darkMetal = new MeshStandardMaterial({ color: 0x17181b, roughness: 0.42, metalness: 0.85 });
  const alu = new MeshStandardMaterial({ color: 0x9da2a8, roughness: 0.32, metalness: 0.9 });
  const galv = new MeshStandardMaterial({ color: 0x777c82, roughness: 0.5, metalness: 0.8 });
  const kerbMat = props.materials.get('kerb') ?? new MeshStandardMaterial({ name: 'kerb', color: 0xa6a6a4, roughness: 0.8 });
  const yellow = props.materials.get('paintYellow') ?? new MeshStandardMaterial({ color: 0xd9a514, roughness: 0.55 });

  // ---- shop interior: ceiling panels, gondola shelving with stock, fridge wall, counter ------------
  const ceil = glow(0xfff4e2, 5.5);
  for (const px of [-7.5, -2.5, 2.5, 7.5]) for (const pz of [-17.6, -21.2]) add(new Mesh(new BoxGeometry(2.6, 0.05, 0.9), ceil), px, 4.92, pz);
  for (const px of [-5, 5]) { const pl = new PointLight(0xfff0d8, 70, 14, 1.8); pl.position.set(px, 4.2, -19.4); scene.add(pl); practicalLights.push(pl); }
  const shelfMat = new MeshStandardMaterial({ color: 0x2b2d31, roughness: 0.5, metalness: 0.4 });
  const stock = new InstancedMesh(new BoxGeometry(1, 1, 1), new MeshStandardMaterial({ roughness: 0.45 }), 1400);
  const col = new Color(); let si = 0;
  const putStock = (x: number, y: number, z: number, w: number, h: number, d: number) => {
    if (si >= 1400) return;
    m4.makeScale(w, h, d).setPosition(x, y, z); stock.setMatrixAt(si, m4);
    col.setHSL(rand(), 0.55 + rand() * 0.4, 0.3 + rand() * 0.35); stock.setColorAt(si++, col);
  };
  for (const [gx, gz] of [[-6.2, -18.6], [-6.2, -21.0], [5.6, -18.6], [5.6, -21.0]] as const) {
    box(6.4, 1.6, 0.08, shelfMat, gx, 0.9, gz);
    for (let lv = 0; lv < 4; lv++) {
      const y = 0.22 + lv * 0.4;
      box(6.4, 0.03, 0.74, shelfMat, gx, y, gz);
      for (const side of [-1, 1]) for (let x = gx - 3.1; x < gx + 3.05;) {
        const w = 0.08 + rand() * 0.14, h = 0.14 + rand() * 0.2;
        if (rand() < 0.9) putStock(x + w / 2, y + 0.015 + h / 2, gz + side * 0.2, w, h, 0.22);
        x += w + 0.015;
      }
    }
  }
  stock.count = si; stock.instanceMatrix.needsUpdate = true; if (stock.instanceColor) stock.instanceColor.needsUpdate = true;
  stock.userData.luminaIgnore = true; scene.add(stock);
  const fridge = glow(0xd6f1ff, 3.2);
  for (let i = 0; i < 6; i++) {
    box(1.5, 2.3, 0.6, darkMetal, -8.4 + i * 1.55, 1.2, -22.9);
    add(new Mesh(new PlaneGeometry(1.3, 1.9), fridge), -8.4 + i * 1.55, 1.25, -22.58);
  }
  box(3.6, 1.05, 0.8, shelfMat, 8.6, 0.58, -22.4); box(3.7, 0.05, 0.9, alu, 8.6, 1.12, -22.4);
  add(new Mesh(new PlaneGeometry(3.2, 0.9), glow(0xffb020, 3)), 8.6, 3.3, -23.22); // menu board
  obstacles.push([0, -19.5, 11, 4, 0]);

  // ---- shop frontage: vending machines, ice chest, gas cage, bins, dumpster ---------------------
  P('vending', 12.2, -16.1, 0, { faces: { face_vending: props.vendingMaterial(60, '#c01820') } });
  P('vending', 13.35, -16.1, 0, { faces: { face_vending: props.vendingMaterial(61, '#1848b0') } });
  obstacles.push([12.8, -16.1, 1.2, 0.5, 0]);
  P('icebox', -12.6, -16.2); obstacles.push([-12.6, -16.2, 0.9, 0.5, 0]);
  P('gascage', -14.6, -16.4); obstacles.push([-14.6, -16.4, 0.7, 0.4, 0]);
  P('dumpster', 15.6, -20.5, 0.1); P('bin', 13.9, -20.8, 0.05); P('bin', 13.2, -20.7, -0.1);
  P('pallet', 17.4, -18.0, 0.3); P('pallet', 17.4, -18.0, 0.25, { y: 0.144 }); P('pallet', 17.3, -18.1, 0.4, { y: 0.288 });
  obstacles.push([15.4, -20, 2.2, 1.2, 0]);
  for (const px of [-10.6, -6.6, -2.2, 2.2, 6.6, 10.6]) P('bollard', px, -14.0);
  P('bench', 8.2, -14.4, 0);

  // ---- forecourt: bollards at the columns, air/water tower -------------------------------------------
  for (const px of [-7.5, 7.5]) for (const pz of [-11.7, -4.3]) P('bollard', px + (px < 0 ? -0.65 : 0.65), pz);
  P('airtower', 10.2, -2.4, -Math.PI / 2); obstacles.push([10.2, -2.4, 0.4, 0.4, 0]);

  // ---- parking: wheel stops, kerbs, drains ---------------------------------------------------------
  const stopShape = new Shape(); stopShape.moveTo(-0.11, 0); stopShape.lineTo(0.11, 0); stopShape.lineTo(0.07, 0.11); stopShape.lineTo(-0.07, 0.11); stopShape.closePath();
  const stopGeo = new ExtrudeGeometry(stopShape, { depth: 1.8, bevelEnabled: true, bevelSize: 0.012, bevelThickness: 0.012, bevelSegments: 1 }); stopGeo.translate(0, 0, -0.9); stopGeo.rotateY(Math.PI / 2);
  for (let i = -5; i <= 4; i++) for (const z of [3.55, 19.45]) solid(stopGeo, i % 3 === 0 ? yellow : kerbMat, i * 3.2, 0, z);
  for (const sx of [-24.1, 24.1]) P('kerb', sx, 0, Math.PI / 2, { scale: [48, 1, 1] });
  P('kerb', 0, -24.1, 0, { scale: [48.2, 1, 1] });
  for (const [px, pz] of [[-14, 12], [14, 12], [0, 1.6]] as const) box(0.9, 0.02, 0.5, darkMetal, px, 0.011, pz);

  // ---- chain-link fence on three sides ---------------------------------------------------------------
  const linkTex = chainLink();
  const fence = (x0: number, z0: number, x1: number, z1: number) => {
    const len = Math.hypot(x1 - x0, z1 - z0), ang = Math.atan2(z1 - z0, x1 - x0);
    const t = linkTex.clone(); t.repeat.set(len / 0.09, 2.4 / 0.09);
    const mat = new MeshStandardMaterial({ map: t, alphaTest: 0.5, side: DoubleSide, metalness: 0.7, roughness: 0.45 });
    const m = add(new Mesh(new PlaneGeometry(len, 2.4), mat), (x0 + x1) / 2, 1.3, (z0 + z1) / 2); m.rotation.y = -ang; m.userData.luminaIgnore = true;
    box(len, 0.05, 0.05, galv, (x0 + x1) / 2, 2.5, (z0 + z1) / 2).rotation.y = -ang;
    for (let d = 0; d <= len + 0.01; d += 3) P('fencepost', x0 + Math.cos(ang) * d, z0 + Math.sin(ang) * d);
  };
  fence(-24.4, -24.4, -24.4, 24.4); fence(24.4, -24.4, 24.4, 24.4); fence(-24.4, -24.4, 24.4, -24.4);

  // ---- street side: jersey barriers, crowd barriers round the hero car ---------------------------------
  for (let i = -3; i <= 3; i++) { if (i === 0) continue; P('jersey', i * 3.7, 26.5 + (rand() - 0.5) * 0.12, (rand() - 0.5) * 0.04); }
  obstacles.push([-7.4, 26.5, 5.6, 0.4, 0], [7.4, 26.5, 5.6, 0.4, 0]);
  for (const [px, pz, yaw] of [[-3.9, 10.2, 1.35], [-3.6, 12.5, 1.9], [4.8, 9.6, 1.2], [5.1, 11.9, 1.95]] as const) {
    P('pedbarrier', px, pz, yaw); obstacles.push([px, pz, 1.1, 0.3, -yaw]);
  }

  // ---- lot lamps (props) with sodium spot pools -------------------------------------------------------
  const lampPts: Vector3[] = [];
  for (const [px, pz] of [[-18, 11], [18, 11], [-18, 23], [18, 23], [0, 24.6], [19, -6], [-19, -6]] as const) {
    const yaw = px === 0 ? Math.PI / 2 : px < 0 ? 0 : Math.PI;
    const dx = Math.cos(yaw), dz = -Math.sin(yaw);
    P('streetlamp', px, pz, yaw);
    spot(px + dx * 2.05, 8.9, pz + dz * 2.05, 0xffb867, 900, 1.0, 30, 0.2, px + dx * 3.2, pz + dz * 3.2);
    obstacles.push([px, pz, 0.35, 0.35, 0]);
    lampPts.push(new Vector3(px, 7.6, pz));
  }

  // ---- festoon lights strung between the lamp poles -------------------------------------------------------
  const bulbs = new InstancedMesh(new SphereGeometry(0.055, 10, 8), glow(0xffb45a, 22), 600);
  const wire = new MeshStandardMaterial({ color: 0x0a0a0a, roughness: 0.7 });
  const wires: BufferGeometry[] = [];
  let bi = 0;
  const strings: Array<[number, number]> = [[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]];
  for (const [a, b] of strings) {
    const A = lampPts[a], B = lampPts[b], len = A.distanceTo(B), sag = 0.9 + len * 0.035;
    const pts: Vector3[] = [];
    for (let k = 0; k <= 24; k++) { const t = k / 24; pts.push(new Vector3().lerpVectors(A, B, t).setY(A.y - sag * 4 * t * (1 - t))); }
    const curve = new CatmullRomCurve3(pts);
    wires.push(new TubeGeometry(curve, 64, 0.012, 4));
    const n = Math.floor(len / 0.75);
    for (let k = 1; k < n && bi < 600; k++) { const p = curve.getPointAt(k / n); m4.makeTranslation(p.x, p.y - 0.07, p.z); bulbs.setMatrixAt(bi++, m4); }
  }
  bulbs.count = bi; bulbs.instanceMatrix.needsUpdate = true; bulbs.userData.luminaIgnore = true; bulbs.frustumCulled = false; scene.add(bulbs);

  // ---- clutter: cones, tyres, pallets, food trailer -------------------------------------------------------
  for (const [px, pz, r] of [[-11.5, 1.5, 0], [11.5, 1.5, 0.4], [-12.2, 9, 1], [12.2, 9.5, 0.2], [9.6, 21.5, 0], [-1.6, 26.0, 0.3], [1.6, 26.0, 0.8], [-10.4, 1.1, 2]] as const) P('cone', px, pz, r);
  P('tyrerack', -22.6, 9.6, Math.PI / 2); obstacles.push([-22.6, 9.6, 0.4, 1.2, 0]);
  for (const [px, pz] of [[-20.9, 12.0], [-21.5, 12.6], [20.4, 20.2], [21.1, 20.8]] as const) { P('tyrestack', px, pz, rand() * 6); obstacles.push([px, pz, 0.4, 0.4, 0]); }
  P('pallet', -21.0, 13.9, 0.1); P('pallet', -21.0, 13.9, 0.3, { y: 0.144 }); P('pallet', -20.0, 14.8, 0.5);
  P('foodcart', 19.6, 4.0, -Math.PI / 2); obstacles.push([19.4, 4, 1.4, 2.4, 0]);
  { const pl = new PointLight(0xffc27a, 40, 9, 1.8); pl.position.set(18.2, 2.1, 4.1); pl.userData.luminaRadius = 0.3; scene.add(pl); practicalLights.push(pl); }
  P('bin', 17.0, 1.6, -1.2); P('bench', 16.9, 6.6, -Math.PI / 2);

  // ---- street beyond the barriers, power lines, trees ---------------------------------------------------------
  const roadTex = roadTexture(); roadTex.repeat.set(40, 1);
  const road = add(new Mesh(new PlaneGeometry(400, 11), new MeshStandardMaterial({ map: roadTex, roughness: 0.8 })), 0, 0.004, 34);
  road.rotation.x = -Math.PI / 2; road.receiveShadow = true;
  box(400, 0.16, 3, kerbMat, 0, 0.08, 41.2); box(400, 0.16, 0.9, kerbMat, 0, 0.08, 28.0);
  for (let x = -90; x <= 90; x += 30) {
    P('streetlamp2', x, 41.6, Math.PI / 2);
    if (Math.abs(x) <= 30) spot(x, 8.9, 39.55, 0xffd9a8, 700, 1.0, 28, 0.2, x, 38);
  }
  for (let x = -105; x <= 105; x += 15) if (x % 30 !== 0 || x === 0) P(rand() < 0.5 ? 'tree_a' : 'tree_b', x + (rand() - 0.5) * 3, 43.5 + rand(), rand() * 6, { scale: 0.85 + rand() * 0.3 });
  // trees behind the side fences and the shop
  for (const [px, pz] of [[-28, -12], [-29, 2], [-27.5, 15], [28, -14], [29, 0], [27.5, 13], [-18, -29], [-6, -30], [9, -29.5], [21, -30]] as const) {
    P(rand() < 0.5 ? 'tree_a' : 'tree_b', px, pz, rand() * 6, { scale: 0.9 + rand() * 0.35 });
  }
  // power line along the back road: poles with crossarms (along Z), catenary cables between insulators
  const cable: BufferGeometry[] = [];
  const poles: number[] = [];
  for (let x = -100; x <= 100; x += 25) { P('powerpole', x, -26.5, Math.PI / 2); poles.push(x); }
  for (let k = 0; k < poles.length - 1; k++) {
    for (const [off, y] of [[-1.05, 9.94], [-0.35, 9.94], [0.35, 9.94], [1.05, 9.94], [-0.6, 9.08], [0.6, 9.08]] as const) {
      const A = new Vector3(poles[k], y, -26.5 - off), B = new Vector3(poles[k + 1], y, -26.5 - off);
      const pts: Vector3[] = [];
      for (let i = 0; i <= 16; i++) { const t = i / 16; pts.push(new Vector3().lerpVectors(A, B, t).setY(y - 1.1 * 4 * t * (1 - t))); }
      cable.push(new TubeGeometry(new CatmullRomCurve3(pts), 24, 0.013, 3));
    }
  }
  // drop cable from the nearest pole to the shop roof
  { const A = new Vector3(0, 9.08, -25.9), B = new Vector3(4, 5.6, -23.4), pts: Vector3[] = [];
    for (let i = 0; i <= 12; i++) { const t = i / 12; pts.push(new Vector3().lerpVectors(A, B, t).setY(A.y + (B.y - A.y) * t - 0.5 * 4 * t * (1 - t))); }
    cable.push(new TubeGeometry(new CatmullRomCurve3(pts), 16, 0.015, 3)); }
  const cables = add(new Mesh(mergeGeometries([...cable, ...wires]), wire)); cables.userData.luminaIgnore = true;
}
