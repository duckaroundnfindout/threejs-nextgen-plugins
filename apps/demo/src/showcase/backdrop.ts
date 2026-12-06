/** Distant city skyline: lit-window towers ringing the lot, far outside Lumina's volume. */
import { BoxGeometry, CanvasTexture, Mesh, MeshStandardMaterial, NearestFilter, RepeatWrapping, SRGBColorSpace } from 'three';
import type { Scene } from 'three';

function windowTexture(seed: number, warm: number): CanvasTexture {
  const W = 32, H = 64;
  const c = document.createElement('canvas'); c.width = W * 4; c.height = H * 4;
  const g = c.getContext('2d')!;
  g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height);
  let s = seed >>> 0;
  const rand = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
  for (let y = 0; y < H; y++) {
    const floorLit = rand() < 0.12; // whole floors left on
    for (let x = 0; x < W; x++) {
      if (!(floorLit ? rand() < 0.8 : rand() < 0.16)) continue;
      const t = rand(), v = 0.35 + rand() * 0.65;
      const col = t < warm ? [255, 196 + rand() * 40, 120 + rand() * 50] : t < warm + 0.25 ? [190, 220, 255] : [255, 240, 215];
      g.fillStyle = `rgb(${col.map((k) => (k * v) | 0).join(',')})`;
      g.fillRect(x * 4 + 1, y * 4 + 1, 2, 2);
    }
  }
  const tex = new CanvasTexture(c);
  tex.colorSpace = SRGBColorSpace; tex.wrapS = tex.wrapT = RepeatWrapping; tex.magFilter = NearestFilter; tex.anisotropy = 4;
  return tex;
}

export function buildSkyline(scene: Scene): Mesh[] {
  const bases = [windowTexture(11, 0.55), windowTexture(29, 0.3), windowTexture(53, 0.7)];
  const box = new BoxGeometry(1, 1, 1);
  let s = 90210;
  const rand = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
  const out: Mesh[] = [];
  for (let i = 0; i < 84; i++) {
    const a = (i / 84) * Math.PI * 2 + rand() * 0.05;
    const far = rand();
    const r = 95 + far * 110;
    const w = 12 + rand() * 20, d = 12 + rand() * 20;
    const h = (14 + rand() * rand() * 95) * (0.6 + far * 0.8);
    const tex = bases[i % bases.length].clone();
    tex.repeat.set(Math.max(1, Math.round(w / 3.2)) / 32, Math.max(1, Math.round(h / 3.4)) / 64);
    tex.offset.set(rand(), rand());
    const tint = 0.035 + rand() * 0.03;
    const mat = new MeshStandardMaterial({ color: 0x000000, roughness: 0.55, metalness: 0.2, emissive: 0xffffff, emissiveMap: tex, emissiveIntensity: 1.6 + rand() * 1.4 });
    mat.color.setRGB(tint, tint * 1.05, tint * 1.2);
    mat.userData.atmosNoWet = true;
    const m = new Mesh(box, mat);
    m.scale.set(w, h, d); m.position.set(Math.cos(a) * r, h / 2 - 0.5, Math.sin(a) * r); m.rotation.y = -a + (rand() - 0.5) * 0.5;
    m.userData.luminaIgnore = true; m.matrixAutoUpdate = false; m.updateMatrix();
    scene.add(m); out.push(m);
  }
  return out;
}
