/**
 * Set dressing for "Midnight Meet": the walk-in shop with a lit interior, pumps, lamps, fencing,
 * barriers, festoon lights and street furniture. Everything is procedural geometry.
 */
import {
  BoxGeometry, BufferGeometry, CanvasTexture, CatmullRomCurve3, Color, CylinderGeometry, DoubleSide, ExtrudeGeometry,
  InstancedMesh, LatheGeometry, Matrix4, Mesh, MeshPhysicalMaterial, MeshStandardMaterial, Object3D, PlaneGeometry,
  PointLight, RepeatWrapping, SRGBColorSpace, Shape, SphereGeometry, TorusGeometry, TubeGeometry, Vector2, Vector3,
} from 'three';
import type { Material, Scene } from 'three';

export interface DetailContext {
  neon: MeshStandardMaterial[];
  practicalLights: Object3D[];
  obstacles: Array<[number, number, number, number, number]>;
}

const rng = (seed: number) => { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); };

function canvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  return [c, c.getContext('2d')!];
}

/** Running-bond brick: colour + height (bump) + roughness, tiling every 2.56 m x 2.56 m. */
export function brickMaterial(): MeshStandardMaterial {
  const S = 1024, rand = rng(31);
  const [c, g] = canvas(S, S), [b, gb] = canvas(S, S);
  g.fillStyle = '#3b3632'; g.fillRect(0, 0, S, S); gb.fillStyle = '#404040'; gb.fillRect(0, 0, S, S);
  const bw = S / 12, bh = S / 32;
  for (let row = 0; row < 32; row++) for (let col = -1; col < 12; col++) {
    const x = col * bw + (row & 1 ? bw / 2 : 0) + 2, y = row * bh + 2;
    const t = rand(), k = 0.75 + rand() * 0.45;
    const base = t < 0.12 ? [70, 44, 40] : t < 0.3 ? [112, 58, 44] : [96, 50, 40];
    g.fillStyle = `rgb(${base.map((v) => (v * k) | 0).join(',')})`; g.fillRect(x, y, bw - 4, bh - 4);
    const hgt = 170 + rand() * 60 | 0; gb.fillStyle = `rgb(${hgt},${hgt},${hgt})`; gb.fillRect(x, y, bw - 4, bh - 4);
  }
  for (let i = 0; i < 60000; i++) {
    const x = rand() * S, y = rand() * S, d = rand() < 0.5;
    g.fillStyle = d ? 'rgba(0,0,0,0.22)' : 'rgba(255,220,200,0.07)'; g.fillRect(x, y, 1 + rand() * 2, 1 + rand() * 2);
    gb.fillStyle = d ? 'rgba(0,0,0,0.25)' : 'rgba(255,255,255,0.12)'; gb.fillRect(x, y, 2, 2);
  }
  // soot / damp streaks
  for (let i = 0; i < 40; i++) {
    const x = rand() * S, w = 10 + rand() * 50, h = 100 + rand() * 500;
    const grd = g.createLinearGradient(0, 0, 0, h); grd.addColorStop(0, 'rgba(8,8,10,0.4)'); grd.addColorStop(1, 'rgba(8,8,10,0)');
    g.fillStyle = grd; g.fillRect(x, 0, w, h);
  }
  const map = new CanvasTexture(c), bump = new CanvasTexture(b);
  for (const t of [map, bump]) { t.wrapS = t.wrapT = RepeatWrapping; t.anisotropy = 8; }
  map.colorSpace = SRGBColorSpace;
  return new MeshStandardMaterial({ map, bumpMap: bump, bumpScale: 2.2, roughness: 0.88 });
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

function vendingFront(seed: number, hue: string): CanvasTexture {
  const [c, g] = canvas(256, 512), rand = rng(seed);
  g.fillStyle = hue; g.fillRect(0, 0, 256, 512);
  g.fillStyle = '#f4f8ff'; g.fillRect(18, 24, 170, 330);
  for (let r = 0; r < 5; r++) for (let k = 0; k < 6; k++) {
    g.fillStyle = `hsl(${rand() * 360 | 0},80%,${40 + rand() * 25 | 0}%)`; g.fillRect(26 + k * 27, 36 + r * 64, 18, 46);
    g.fillStyle = 'rgba(0,0,0,0.25)'; g.fillRect(22, 86 + r * 64, 162, 4);
  }
  g.fillStyle = '#111'; g.fillRect(200, 60, 40, 150); g.fillStyle = '#39ff9a'; g.fillRect(206, 70, 28, 16);
  g.fillStyle = '#0b0b0b'; g.fillRect(40, 400, 130, 60);
  const t = new CanvasTexture(c); t.colorSpace = SRGBColorSpace; t.anisotropy = 8; return t;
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
  const { neon, practicalLights, obstacles } = ctx;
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
  /** Box with UVs in metres (texture tiles every 2.56 m), so brick stays the same size on every wall. */
  const brickBox = (w: number, h: number, d: number, mat: Material, x: number, y: number, z: number) => {
    const g = new BoxGeometry(w, h, d), uv = g.attributes.uv;
    for (let i = 0; i < uv.count; i++) {
      const f = (i / 4) | 0, su = f < 2 ? d : w, sv = f === 2 || f === 3 ? d : h;
      uv.setXY(i, (uv.getX(i) * su) / 2.56 + x * 0.37, (uv.getY(i) * sv) / 2.56);
    }
    return solid(g, mat, x, y, z);
  };

  const brick = brickMaterial(); brick.name = 'brick';
  const concrete = new MeshStandardMaterial({ name: 'concrete', color: 0x8a8a8c, roughness: 0.85 });
  const paleConcrete = new MeshStandardMaterial({ name: 'kerb', color: 0xa6a6a4, roughness: 0.8 });
  const darkMetal = new MeshStandardMaterial({ color: 0x17181b, roughness: 0.42, metalness: 0.85 });
  const alu = new MeshStandardMaterial({ color: 0x9da2a8, roughness: 0.32, metalness: 0.9 });
  const galv = new MeshStandardMaterial({ color: 0x777c82, roughness: 0.5, metalness: 0.8 });
  const yellow = new MeshStandardMaterial({ color: 0xd9a514, roughness: 0.55 });
  const rubber = new MeshStandardMaterial({ color: 0x0c0c0d, roughness: 0.85 });
  const plaster = new MeshStandardMaterial({ name: 'plaster', color: 0xcfcbc2, roughness: 0.9 });
  const tile = new MeshStandardMaterial({ color: 0xb9b6ae, roughness: 0.25 });
  const glass = new MeshPhysicalMaterial({ color: 0x9fb4c4, roughness: 0.03, metalness: 0, transparent: true, opacity: 0.16, envMapIntensity: 1.5, side: DoubleSide });
  glass.userData.atmosNoWet = true;

  // ---- shop: real walls, glazed front, lit interior ---------------------------------------------
  const SZ = -15.65; // front wall centre plane
  brickBox(22, 5.2, 0.25, brick, 0, 2.6, -23.375);
  for (const sx of [-10.875, 10.875]) brickBox(0.25, 5.2, 7.7, brick, sx, 2.6, -19.5);
  box(22, 0.25, 8, plaster, 0, 5.075, -19.5);
  box(21.5, 0.1, 7.6, tile, 0, 0.05, -19.5);
  brickBox(22, 2.0, 0.3, brick, 0, 4.2, SZ);
  brickBox(6.4, 0.6, 0.3, brick, -7.8, 0.3, SZ); brickBox(11.4, 0.6, 0.3, brick, 5.3, 0.3, SZ);
  const openings: Array<[number, number, boolean]> = [[-9.6, -5.4, false], [-4.6, -0.4, true], [0.4, 4.6, false], [5.4, 9.6, false]];
  for (const [x0, x1] of [[-11, -9.6], [-5.4, -4.6], [-0.4, 0.4], [4.6, 5.4], [9.6, 11]]) brickBox(x1 - x0, 2.6, 0.3, brick, (x0 + x1) / 2, 1.9, SZ);
  for (const [x0, x1, door] of openings) {
    const cx = (x0 + x1) / 2, w = x1 - x0, y0 = door ? 0.05 : 0.6, h = 3.2 - y0;
    add(new Mesh(new PlaneGeometry(w, h), glass), cx, y0 + h / 2, SZ + 0.02);
    box(w, 0.07, 0.12, alu, cx, 3.165, SZ); box(w, 0.07, 0.12, alu, cx, y0 + 0.035, SZ);
    for (const fx of [x0 + 0.035, cx, x1 - 0.035]) box(0.07, h, 0.12, alu, fx, y0 + h / 2, SZ);
    if (door) {
      box(w, 0.07, 0.12, alu, cx, 2.35, SZ);
      for (const s of [-1, 1]) box(0.04, 0.5, 0.05, alu, cx + s * 0.16, 1.15, SZ + 0.1);
      // awning
      const aw = box(w + 0.8, 0.08, 1.5, darkMetal, cx, 3.55, SZ + 0.85); aw.rotation.x = 0.16;
      box(w + 0.8, 0.05, 0.05, glow(0xff2aa0, 8), cx, 3.4, SZ + 1.58);
    } else {
      box(w + 0.2, 0.06, 0.42, paleConcrete, cx, 0.62, SZ + 0.05); // sill
    }
  }
  obstacles.push([0, -19.5, 11, 4, 0]);
  // interior: ceiling panels, gondola shelving with stock, fridge wall, counter
  const ceil = glow(0xfff4e2, 5.5);
  for (const px of [-7.5, -2.5, 2.5, 7.5]) for (const pz of [-17.6, -21.2]) add(new Mesh(new BoxGeometry(2.6, 0.05, 0.9), ceil), px, 4.92, pz);
  for (const px of [-5, 5]) { const pl = new PointLight(0xfff0d8, 70, 14, 1.8); pl.position.set(px, 4.2, -19.4); scene.add(pl); practicalLights.push(pl); }
  const shelfMat = new MeshStandardMaterial({ color: 0x2b2d31, roughness: 0.5, metalness: 0.4 });
  const stock = new InstancedMesh(new BoxGeometry(1, 1, 1), new MeshStandardMaterial({ roughness: 0.45 }), 1400);
  const m4 = new Matrix4(), col = new Color(); let si = 0;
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
  // exterior: pavement, wall lamps, downpipes, rooftop plant, vending machines
  box(25, 0.15, 1.7, paleConcrete, 0.5, 0.075, -14.65);
  const wallLamp = glow(0xffe2b0, 10);
  for (const px of [-10.3, -5, 5, 10.3]) { box(0.22, 0.1, 0.2, darkMetal, px, 3.62, SZ + 0.25); add(new Mesh(new BoxGeometry(0.18, 0.03, 0.16), wallLamp), px, 3.56, SZ + 0.25); }
  for (const px of [-10.9, 10.9]) solid(new CylinderGeometry(0.055, 0.055, 5.2, 10), galv, px, 2.6, SZ + 0.24);
  for (const [px, pz] of [[-6, -20], [3, -21], [7.5, -18.5]] as const) {
    box(1.8, 1.0, 1.3, galv, px, 6.1, pz); solid(new CylinderGeometry(0.42, 0.42, 0.06, 20), darkMetal, px, 6.63, pz);
    solid(new CylinderGeometry(0.06, 0.06, 2.4, 8), galv, px + 1.2, 5.68, pz).rotation.z = Math.PI / 2;
  }
  for (const [i, hue] of [[0, '#c01820'], [1, '#1848b0']] as const) {
    const vx = 12.1 + i * 1.15;
    box(1.0, 1.9, 0.8, darkMetal, vx, 0.95, -16.1);
    const front = new MeshStandardMaterial({ color: 0x080808, emissive: 0xffffff, emissiveMap: vendingFront(60 + i, hue), emissiveIntensity: 2.6, roughness: 0.2 });
    front.userData.atmosNoWet = true; neon.push(front);
    add(new Mesh(new PlaneGeometry(0.94, 1.84), front), vx, 0.95, -15.69);
  }
  obstacles.push([12.7, -16.1, 1.2, 0.5, 0]);
  box(1.6, 1.0, 0.8, alu, -12.4, 0.5, -16.2); box(1.62, 0.3, 0.82, new MeshStandardMaterial({ color: 0x1c58a8, roughness: 0.4 }), -12.4, 1.15, -16.2);

  // ---- forecourt: pump details, bollards, canopy soffit ------------------------------------------
  const hoseMat = rubber;
  for (const px of [-3.2, 3.2]) {
    for (const pz of [-9.2, -6.8]) {
      box(0.84, 0.3, 0.6, new MeshStandardMaterial({ color: 0xc41e2a, roughness: 0.35, metalness: 0.3 }), px, 2.03, pz);
      add(new Mesh(new BoxGeometry(0.86, 0.06, 0.62), glow(0xffffff, 5)), px, 1.86, pz);
      for (const s of [-1, 1]) {
        box(0.06, 0.26, 0.1, darkMetal, px + s * 0.39, 1.15, pz);
        const curve = new CatmullRomCurve3([new Vector3(px + s * 0.36, 1.75, pz + 0.1), new Vector3(px + s * 0.62, 1.2, pz + 0.16),
          new Vector3(px + s * 0.6, 0.5, pz + 0.05), new Vector3(px + s * 0.46, 0.8, pz), new Vector3(px + s * 0.42, 1.12, pz)]);
        solid(new TubeGeometry(curve, 24, 0.018, 6), hoseMat, 0, 0, 0);
      }
    }
    for (const pz of [-10.5, -5.5]) for (const s of [-0.35, 0.35]) solid(new CylinderGeometry(0.07, 0.07, 1.0, 12), yellow, px + s, 0.68, pz);
    box(0.5, 0.9, 0.5, darkMetal, px, 0.63, -8); // bin
  }
  box(17.6, 0.06, 9.6, new MeshStandardMaterial({ color: 0xeceef0, roughness: 0.35, metalness: 0.3 }), 0, 4.83, -8);

  // ---- parking: wheel stops, kerbs, drains ---------------------------------------------------------
  const stopShape = new Shape(); stopShape.moveTo(-0.11, 0); stopShape.lineTo(0.11, 0); stopShape.lineTo(0.07, 0.11); stopShape.lineTo(-0.07, 0.11); stopShape.closePath();
  const stopGeo = new ExtrudeGeometry(stopShape, { depth: 1.8, bevelEnabled: false }); stopGeo.translate(0, 0, -0.9); stopGeo.rotateY(Math.PI / 2);
  for (let i = -5; i <= 4; i++) for (const z of [3.55, 19.45]) solid(stopGeo, i % 3 === 0 ? yellow : paleConcrete, i * 3.2, 0, z);
  for (const sx of [-24.15, 24.15]) box(0.3, 0.16, 48, paleConcrete, sx, 0.08, 0);
  box(48.6, 0.16, 0.3, paleConcrete, 0, 0.08, -24.15);
  for (const [px, pz] of [[-14, 12], [14, 12], [0, 1.6]] as const) box(0.9, 0.02, 0.5, darkMetal, px, 0.011, pz);

  // ---- chain-link fence on three sides ---------------------------------------------------------------
  const linkTex = chainLink();
  const fence = (x0: number, z0: number, x1: number, z1: number) => {
    const len = Math.hypot(x1 - x0, z1 - z0), ang = Math.atan2(z1 - z0, x1 - x0);
    const t = linkTex.clone(); t.repeat.set(len / 0.09, 2.4 / 0.09);
    const mat = new MeshStandardMaterial({ map: t, alphaTest: 0.5, side: DoubleSide, metalness: 0.7, roughness: 0.45 });
    const m = add(new Mesh(new PlaneGeometry(len, 2.4), mat), (x0 + x1) / 2, 1.3, (z0 + z1) / 2); m.rotation.y = -ang; m.userData.luminaIgnore = true;
    box(len, 0.05, 0.05, galv, (x0 + x1) / 2, 2.5, (z0 + z1) / 2).rotation.y = -ang;
    for (let d = 0; d <= len + 0.01; d += 3) solid(new CylinderGeometry(0.035, 0.035, 2.6, 8), galv, x0 + Math.cos(ang) * d, 1.3, z0 + Math.sin(ang) * d);
  };
  fence(-24.4, -24.4, -24.4, 24.4); fence(24.4, -24.4, 24.4, 24.4); fence(-24.4, -24.4, 24.4, -24.4);

  // ---- jersey barriers along the street side -----------------------------------------------------------
  const jb = new Shape(); jb.moveTo(-0.3, 0); jb.lineTo(0.3, 0); jb.lineTo(0.3, 0.08); jb.lineTo(0.16, 0.3); jb.lineTo(0.1, 0.82); jb.lineTo(-0.1, 0.82); jb.lineTo(-0.16, 0.3); jb.lineTo(-0.3, 0.08); jb.closePath();
  const jbGeo = new ExtrudeGeometry(jb, { depth: 3.5, bevelEnabled: true, bevelSize: 0.02, bevelThickness: 0.02, bevelSegments: 2 }); jbGeo.translate(0, 0, -1.75); jbGeo.rotateY(Math.PI / 2);
  for (let i = -3; i <= 3; i++) { if (i === 0) continue; const m = solid(jbGeo, paleConcrete, i * 3.7, 0, 26.5 + (rand() - 0.5) * 0.12); m.rotation.y = (rand() - 0.5) * 0.04; }
  obstacles.push([-7.4, 26.5, 5.6, 0.4, 0], [7.4, 26.5, 5.6, 0.4, 0]);

  // ---- lot lamps: tapered pole, swept arm, shoebox head ---------------------------------------------------
  const lampLens = glow(0xffc27a, 16);
  const lampPts: Vector3[] = [];
  for (const [px, pz] of [[-18, 11], [18, 11], [-18, 23], [18, 23], [0, 24.6], [19, -6], [-19, -6]] as const) {
    const dx = px === 0 ? 0 : -Math.sign(px), dz = px === 0 ? -1 : 0;
    box(0.5, 0.5, 0.5, concrete, px, 0.25, pz);
    solid(new CylinderGeometry(0.07, 0.12, 8.2, 12), galv, px, 4.6, pz);
    const arm = new CatmullRomCurve3([new Vector3(px, 8.5, pz), new Vector3(px + dx * 0.25, 8.95, pz + dz * 0.25), new Vector3(px + dx * 0.9, 9.1, pz + dz * 0.9), new Vector3(px + dx * 1.7, 9.05, pz + dz * 1.7)]);
    solid(new TubeGeometry(arm, 16, 0.045, 8), galv, 0, 0, 0);
    const hx = px + dx * 2.0, hz = pz + dz * 2.0;
    box(dx ? 0.9 : 0.36, 0.12, dx ? 0.36 : 0.9, darkMetal, hx, 9.02, hz);
    add(new Mesh(new BoxGeometry(dx ? 0.7 : 0.26, 0.03, dx ? 0.26 : 0.7), lampLens), hx, 8.945, hz);
    const pl = new PointLight(0xffc27a, 420, 36, 1.8); pl.position.set(hx, 8.7, hz); scene.add(pl); practicalLights.push(pl);
    obstacles.push([px, pz, 0.3, 0.3, 0]);
    lampPts.push(new Vector3(px, 7.6, pz));
  }

  // ---- festoon lights strung between the lamp poles -------------------------------------------------------
  const bulbs = new InstancedMesh(new SphereGeometry(0.055, 10, 8), glow(0xffb45a, 22), 600);
  const wire = new MeshStandardMaterial({ color: 0x0a0a0a, roughness: 0.7 });
  let bi = 0;
  const strings: Array<[number, number]> = [[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]];
  for (const [a, b] of strings) {
    const A = lampPts[a], B = lampPts[b], len = A.distanceTo(B), sag = 0.9 + len * 0.035;
    const pts: Vector3[] = [];
    for (let k = 0; k <= 24; k++) { const t = k / 24; pts.push(new Vector3().lerpVectors(A, B, t).setY(A.y - sag * 4 * t * (1 - t))); }
    const curve = new CatmullRomCurve3(pts);
    const tube = add(new Mesh(new TubeGeometry(curve, 64, 0.012, 5), wire)); tube.userData.luminaIgnore = true;
    const n = Math.floor(len / 0.75);
    for (let k = 1; k < n && bi < 600; k++) { const p = curve.getPointAt(k / n); m4.makeTranslation(p.x, p.y - 0.07, p.z); bulbs.setMatrixAt(bi++, m4); }
  }
  bulbs.count = bi; bulbs.instanceMatrix.needsUpdate = true; bulbs.userData.luminaIgnore = true; bulbs.frustumCulled = false; scene.add(bulbs);

  // ---- cones, tyre stacks, crates -------------------------------------------------------------------------
  const coneGeo = new LatheGeometry([new Vector2(0.16, 0.03), new Vector2(0.035, 0.6), new Vector2(0, 0.6)], 16);
  const bandGeo = new LatheGeometry([new Vector2(0.115, 0.26), new Vector2(0.085, 0.4)], 16);
  const coneMat = new MeshStandardMaterial({ color: 0xff5410, roughness: 0.55 }), bandMat = new MeshStandardMaterial({ color: 0xf2f2f2, roughness: 0.3 });
  for (const [px, pz] of [[-11.5, 1.5], [11.5, 1.5], [-12.2, 9], [12.2, 9.5], [9.6, 21.5], [-1.6, 26.4], [1.6, 26.4], [-4.6, 13.6], [4.8, 13.9]] as const) {
    box(0.36, 0.03, 0.36, coneMat, px, 0.015, pz); solid(coneGeo, coneMat, px, 0, pz); solid(bandGeo, bandMat, px, 0.004, pz);
  }
  const tyreGeo = new TorusGeometry(0.23, 0.105, 10, 22); tyreGeo.rotateX(Math.PI / 2);
  for (const [px, pz, n] of [[-20.6, 9.5, 4], [-21.3, 10.1, 3], [-20.5, 10.4, 2], [20.4, 20.2, 4], [21.1, 20.8, 2]] as const) {
    for (let k = 0; k < n; k++) solid(tyreGeo, rubber, px + (rand() - 0.5) * 0.04, 0.105 + k * 0.21, pz + (rand() - 0.5) * 0.04);
    obstacles.push([px, pz, 0.4, 0.4, 0]);
  }
  const crate = new MeshStandardMaterial({ color: 0x6b5236, roughness: 0.85 });
  for (const [px, py, pz, ry] of [[-21.2, 0.4, 13, 0.1], [-21.1, 1.2, 13.05, -0.2], [-20.2, 0.4, 13.6, 0.5]] as const) box(0.8, 0.8, 0.8, crate, px, py, pz).rotation.y = ry;

  // ---- street beyond the barriers -----------------------------------------------------------------------------
  const roadTex = roadTexture(); roadTex.repeat.set(40, 1);
  const road = add(new Mesh(new PlaneGeometry(400, 11), new MeshStandardMaterial({ map: roadTex, roughness: 0.8 })), 0, 0.004, 34);
  road.rotation.x = -Math.PI / 2; road.receiveShadow = true;
  box(400, 0.16, 3, paleConcrete, 0, 0.08, 41.2); box(400, 0.16, 0.9, paleConcrete, 0, 0.08, 28.0);
  const streetLens = glow(0xffd9a8, 14);
  for (let x = -90; x <= 90; x += 30) {
    solid(new CylinderGeometry(0.08, 0.13, 9, 10), galv, x, 4.5, 41);
    box(0.16, 0.1, 2.4, galv, x, 9, 39.9); add(new Mesh(new BoxGeometry(0.3, 0.04, 0.8), streetLens), x, 8.93, 39.1);
  }
}
