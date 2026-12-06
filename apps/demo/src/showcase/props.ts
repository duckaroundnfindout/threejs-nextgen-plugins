/**
 * Set-dressing props for "Midnight Meet", modelled in Blender by tools/blender/props/make_props.py and
 * loaded from ./props/props.glb. Every prop is a top-level node `prop_<name>`; materials are named so
 * Patina can take them over (surface kinds by name, hero kinds via `patina.upgrade`), `emit_*`
 * materials become tuned emissive light sources and `face_*` quads receive canvas textures.
 */
import {
  CanvasTexture, DoubleSide, Mesh, MeshPhysicalMaterial, MeshStandardMaterial, Object3D, SRGBColorSpace,
} from 'three';
import type { Material, Scene } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';

const rng = (seed: number) => { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); };

function canvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  return [c, c.getContext('2d')!];
}
/** glTF UV convention: no vertical flip. */
function tex(c: HTMLCanvasElement): CanvasTexture {
  const t = new CanvasTexture(c); t.colorSpace = SRGBColorSpace; t.anisotropy = 8; t.flipY = false; return t;
}
const FONT = '"Arial Black", Impact, sans-serif';

export function vendingFront(seed: number, hue: string): CanvasTexture {
  const [c, g] = canvas(256, 512), rand = rng(seed);
  g.fillStyle = hue; g.fillRect(0, 0, 256, 512);
  g.fillStyle = '#f4f8ff'; g.fillRect(14, 20, 172, 340);
  for (let r = 0; r < 5; r++) for (let k = 0; k < 6; k++) {
    g.fillStyle = `hsl(${rand() * 360 | 0},80%,${40 + rand() * 25 | 0}%)`; g.fillRect(22 + k * 27, 34 + r * 64, 18, 46);
    g.fillStyle = '#fff'; g.fillRect(25 + k * 27, 40 + r * 64, 12, 8);
    g.fillStyle = 'rgba(0,0,0,0.25)'; g.fillRect(18, 84 + r * 64, 164, 4);
  }
  g.fillStyle = '#111'; g.fillRect(198, 60, 44, 160); g.fillStyle = '#39ff9a'; g.fillRect(204, 70, 32, 16);
  for (let i = 0; i < 9; i++) { g.fillStyle = '#555'; g.fillRect(206 + (i % 3) * 10, 100 + ((i / 3) | 0) * 12, 7, 8); }
  g.fillStyle = 'rgba(255,255,255,0.9)'; g.font = `700 34px ${FONT}`; g.textAlign = 'center'; g.fillText('HORDE', 100, 410);
  g.font = '700 18px sans-serif'; g.fillText('ENERGY · 24/7', 100, 440);
  return tex(c);
}

function iceFace(): CanvasTexture {
  const [c, g] = canvas(512, 220);
  const grd = g.createLinearGradient(0, 0, 0, 220); grd.addColorStop(0, '#e8f4ff'); grd.addColorStop(1, '#9cc8ec');
  g.fillStyle = grd; g.fillRect(0, 0, 512, 220);
  g.fillStyle = '#0b4fa8'; g.font = `900 150px ${FONT}`; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText('ICE', 256, 104);
  g.fillStyle = '#0b4fa8'; g.font = '700 22px sans-serif'; g.fillText('BAGGED · 2 KG', 256, 196);
  return tex(c);
}

function priceBoard(): CanvasTexture {
  const [c, g] = canvas(512, 940);
  g.fillStyle = '#0b0c10'; g.fillRect(0, 0, 512, 940);
  g.fillStyle = '#c0162a'; g.fillRect(0, 0, 512, 190);
  g.fillStyle = '#fff'; g.font = `900 92px ${FONT}`; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText('NEXTGEN', 256, 80); g.font = '700 38px sans-serif'; g.fillText('F U E L', 256, 150);
  const rows: Array<[string, string, string]> = [['LUMINA', '1.89', '#ffd36b'], ['ATMOS', '1.79', '#6bc8ff'], ['LENS', '1.69', '#c49bff'], ['PATINA', '1.59', '#ff9d6b'], ['HORDE', '1.99', '#7dffb0']];
  rows.forEach(([name, price, col], i) => {
    const y = 250 + i * 140;
    g.fillStyle = '#16181d'; g.fillRect(24, y - 56, 464, 116);
    g.fillStyle = col; g.fillRect(24, y - 56, 12, 116);
    g.fillStyle = '#e8e8e8'; g.font = '800 40px sans-serif'; g.textAlign = 'left'; g.fillText(name, 52, y);
    g.shadowColor = '#ff3020'; g.shadowBlur = 14; g.fillStyle = '#ff4a2a'; g.font = '700 72px "Courier New", monospace'; g.textAlign = 'right';
    g.fillText(price, 478, y + 4); g.shadowBlur = 0;
  });
  return tex(c);
}

function pumpHead(): CanvasTexture {
  const [c, g] = canvas(512, 214);
  g.fillStyle = '#f6f6f4'; g.fillRect(0, 0, 512, 214);
  g.fillStyle = '#c0162a'; g.fillRect(0, 150, 512, 64);
  g.fillStyle = '#c0162a'; g.font = `900 92px ${FONT}`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('NEXTGEN', 256, 78);
  g.fillStyle = '#fff'; g.font = '800 34px sans-serif'; g.fillText('LUMINA  ·  ATMOS  ·  LENS', 256, 184);
  return tex(c);
}

function menuBoard(): CanvasTexture {
  const [c, g] = canvas(400, 280);
  g.fillStyle = '#1b1208'; g.fillRect(0, 0, 400, 280);
  g.fillStyle = '#ffb020'; g.font = `900 46px ${FONT}`; g.textAlign = 'center'; g.fillText('RAMEN', 200, 56);
  g.font = '600 24px sans-serif'; g.textAlign = 'left';
  [['TONKOTSU', '9'], ['SHOYU', '8'], ['GYOZA ×6', '5'], ['IRON BREW', '3'], ['COFFEE', '2']].forEach(([n, p], i) => {
    g.fillStyle = '#f4e6c8'; g.fillText(n, 30, 100 + i * 36); g.textAlign = 'right'; g.fillText('£' + p, 370, 100 + i * 36); g.textAlign = 'left';
  });
  return tex(c);
}

function poster(): CanvasTexture {
  const [c, g] = canvas(256, 356);
  const grd = g.createLinearGradient(0, 0, 0, 356); grd.addColorStop(0, '#1a0a3a'); grd.addColorStop(1, '#ff2a9a');
  g.fillStyle = grd; g.fillRect(0, 0, 256, 356);
  g.fillStyle = '#fff'; g.font = `900 44px ${FONT}`; g.textAlign = 'center'; g.fillText('PATINA', 128, 70);
  g.font = '700 20px sans-serif'; g.fillText('CAR WAX & CERAMIC', 128, 102);
  g.fillStyle = '#ffd36b'; g.beginPath(); g.arc(128, 220, 74, 0, 7); g.fill();
  g.fillStyle = '#1a0a3a'; g.font = `900 44px ${FONT}`; g.fillText('2 FOR', 128, 210); g.fillText('£15', 128, 258);
  return tex(c);
}

/** Emissive colour + intensity per `emit_*` material. */
const EMIT: Record<string, [number, number]> = {
  emit_downlight: [0xfff1dc, 4], emit_screen: [0x58d4ff, 3.5], emit_price: [0xff3b2a, 5], emit_lamp: [0xffc27a, 18],
  emit_lightbar: [0xdce8ff, 18], emit_cyan: [0x18e0ff, 9], emit_magenta: [0xff2a9a, 9], emit_warm: [0xffd9a0, 9],
  emit_exit: [0x30ff70, 5], emit_streetlamp: [0xffd9a8, 14],
};

export interface Props {
  /** A placed copy of `prop_<name>` (geometry and materials shared). */
  place(name: string, x: number, z: number, yaw?: number, opts?: { y?: number; scale?: number | [number, number, number]; faces?: Record<string, Material>; parent?: Object3D }): Object3D;
  /** Emissive / textured materials created here, by name. */
  materials: Map<string, Material>;
  /** Every placed prop root. */
  roots: Object3D[];
  vendingMaterial(seed: number, hue: string): MeshStandardMaterial;
  triangles: number;
}

export async function loadProps(scene: Scene, neon: MeshStandardMaterial[]): Promise<Props> {
  const draco = new DRACOLoader().setDecoderPath('./draco/');
  const gltf = await new GLTFLoader().setDRACOLoader(draco).loadAsync('./props/props.glb');
  draco.dispose();
  const glow = (color: number, intensity: number, map?: CanvasTexture) => {
    const m = new MeshStandardMaterial({ color: 0x020202, emissive: color, emissiveIntensity: intensity, roughness: 0.5, emissiveMap: map ?? null });
    m.userData.atmosNoWet = true; neon.push(m); return m;
  };
  const faces: Record<string, () => Material> = {
    face_vending: () => glow(0xffffff, 2.4, vendingFront(60, '#c01820')),
    face_ice: () => glow(0xffffff, 1.3, iceFace()),
    face_price: () => glow(0xffffff, 3.2, priceBoard()),
    face_pumphead: () => glow(0xffffff, 3.0, pumpHead()),
    face_menu: () => glow(0xffffff, 2.2, menuBoard()),
    face_poster: () => { const m = new MeshStandardMaterial({ map: poster(), roughness: 0.6, emissive: 0xffffff, emissiveIntensity: 0.35 }); m.emissiveMap = m.map; m.userData.atmosNoWet = true; return m; },
  };
  const materials = new Map<string, Material>();
  const remap = (m: Material): Material => {
    const name = m.name.replace(/^prop_/, '');
    let out = materials.get(name);
    if (out) return out;
    if (EMIT[name]) out = glow(EMIT[name][0], EMIT[name][1]);
    else if (faces[name]) out = faces[name]();
    else if (name === 'glass') {
      out = new MeshPhysicalMaterial({ color: 0x9fb4c4, roughness: 0.03, metalness: 0, transparent: true, opacity: 0.16, envMapIntensity: 1.5, side: DoubleSide });
      out.userData.atmosNoWet = true;
    } else {
      out = m; (m as MeshStandardMaterial).envMapIntensity = 1;
      if (name === 'foliage' || name === 'bark') m.userData.atmosNoWet = false;
    }
    out.name = name;
    materials.set(name, out);
    return out;
  };
  const protos = new Map<string, Object3D>();
  for (const node of [...gltf.scene.children]) {
    node.traverse((o) => {
      const mesh = o as Mesh;
      if (!mesh.isMesh) return;
      mesh.material = Array.isArray(mesh.material) ? mesh.material.map(remap) : remap(mesh.material);
      mesh.castShadow = mesh.receiveShadow = true;
    });
    protos.set(node.name.replace(/^prop_/, ''), node);
  }
  const countTris = (root: Object3D) => {
    let n = 0;
    root.traverse((o) => { const g = (o as Mesh).geometry; if ((o as Mesh).isMesh && g) n += (g.index ? g.index.count : g.attributes.position.count) / 3; });
    return n;
  };
  const kit: Props = {
    materials,
    roots: [],
    triangles: 0,
    vendingMaterial: (seed, hue) => glow(0xffffff, 2.4, vendingFront(seed, hue)),
    place(name, x, z, yaw = 0, opts = {}) {
      const proto = protos.get(name);
      if (!proto) throw new Error(`no prop ${name}`);
      const o = proto.clone(true);
      o.position.set(x, opts.y ?? 0, z); o.rotation.set(0, yaw, 0);
      if (opts.scale !== undefined) Array.isArray(opts.scale) ? o.scale.set(...opts.scale) : o.scale.setScalar(opts.scale);
      if (opts.faces) o.traverse((c) => {
        const mesh = c as Mesh;
        if (mesh.isMesh && !Array.isArray(mesh.material) && opts.faces![mesh.material.name]) mesh.material = opts.faces![mesh.material.name];
      });
      (opts.parent ?? scene).add(o);
      o.updateMatrixWorld(true);
      o.traverse((c) => { c.matrixAutoUpdate = false; });
      kit.triangles += countTris(o); kit.roots.push(o);
      return o;
    },
  };
  return kit;
}
