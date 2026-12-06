/**
 * Distant city skyline: lit-window towers ringing the lot, far outside Lumina's volume. Towers have
 * setbacks, rooftop plant and aircraft-warning lights; the window texture mixes office floors,
 * flats with warm curtains and a few cold TV glows so the grid does not read as a pattern.
 */
import {
  BoxGeometry, CanvasTexture, LinearMipmapLinearFilter, Mesh, MeshStandardMaterial, RepeatWrapping, SRGBColorSpace, SphereGeometry,
} from 'three';
import type { Scene } from 'three';

function windowTexture(seed: number, warm: number): CanvasTexture {
  const W = 32, H = 64, CW = 8, CH = 8;
  const c = document.createElement('canvas'); c.width = W * CW; c.height = H * CH;
  const g = c.getContext('2d')!;
  g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height);
  let s = seed >>> 0;
  const rand = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
  for (let y = 0; y < H; y++) {
    const floor = rand(), office = floor < 0.1, dark = floor > 0.85;
    for (let x = 0; x < W; x++) {
      const on = office ? rand() < 0.85 : dark ? rand() < 0.03 : rand() < 0.2;
      if (!on) { g.fillStyle = 'rgb(6,7,9)'; g.fillRect(x * CW + 1, y * CH + 2, CW - 2, CH - 3); continue; }
      const t = rand(), v = 0.3 + rand() * 0.7;
      const col = office ? [215, 230, 255] : t < warm ? [255, 170 + rand() * 50, 90 + rand() * 50] : t < warm + 0.12 ? [120, 170, 255] : [255, 236, 205];
      g.fillStyle = `rgb(${col.map((k) => (k * v) | 0).join(',')})`;
      g.fillRect(x * CW + 1, y * CH + 2, CW - 2, CH - 3);
      if (!office && rand() < 0.5) { g.fillStyle = 'rgba(0,0,0,0.55)'; g.fillRect(x * CW + 1 + (rand() * (CW - 3) | 0), y * CH + 2, 2, CH - 3); } // curtain
    }
  }
  const tex = new CanvasTexture(c);
  tex.colorSpace = SRGBColorSpace; tex.wrapS = tex.wrapT = RepeatWrapping; tex.minFilter = LinearMipmapLinearFilter; tex.anisotropy = 8;
  return tex;
}

export function buildSkyline(scene: Scene): Mesh[] {
  const bases = [windowTexture(11, 0.55), windowTexture(29, 0.3), windowTexture(53, 0.7), windowTexture(71, 0.45)];
  const box = new BoxGeometry(1, 1, 1);
  const plant = new MeshStandardMaterial({ color: 0x0b0c0f, roughness: 0.7, metalness: 0.4 });
  plant.userData.atmosNoWet = true;
  const beacon = new MeshStandardMaterial({ color: 0x100000, emissive: 0xff2010, emissiveIntensity: 30 });
  beacon.userData.atmosNoWet = true;
  const ball = new SphereGeometry(0.6, 8, 6);
  let s = 90210;
  const rand = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
  const out: Mesh[] = [];
  const put = (m: Mesh) => { m.userData.luminaIgnore = true; m.matrixAutoUpdate = false; m.updateMatrix(); scene.add(m); out.push(m); return m; };
  const facade = (w: number, h: number, tint: number, glow: number) => {
    const tex = bases[(rand() * bases.length) | 0].clone();
    tex.repeat.set(Math.max(1, Math.round(w / 3.2)) / 32, Math.max(1, Math.round(h / 3.4)) / 64);
    tex.offset.set(rand(), rand());
    const mat = new MeshStandardMaterial({ color: 0x000000, roughness: 0.5, metalness: 0.3, emissive: 0xffffff, emissiveMap: tex, emissiveIntensity: glow });
    mat.color.setRGB(tint, tint * 1.05, tint * 1.25);
    mat.userData.atmosNoWet = true;
    return mat;
  };
  for (let i = 0; i < 84; i++) {
    const a = (i / 84) * Math.PI * 2 + rand() * 0.05;
    const far = rand();
    const r = 95 + far * 110;
    const w = 12 + rand() * 20, d = 12 + rand() * 20;
    const h = (14 + rand() * rand() * 95) * (0.6 + far * 0.8);
    const tint = 0.02 + rand() * 0.025, glow = 1.4 + rand() * 1.6, yaw = -a + (rand() - 0.5) * 0.5;
    const cx = Math.cos(a) * r, cz = Math.sin(a) * r;
    const m = put(new Mesh(box, facade(w, h, tint, glow)));
    m.scale.set(w, h, d); m.position.set(cx, h / 2 - 0.5, cz); m.rotation.y = yaw; m.updateMatrix();
    let top = h - 0.5;
    if (h > 45 && rand() < 0.7) { // setback tower on top
      const w2 = w * (0.55 + rand() * 0.2), d2 = d * (0.55 + rand() * 0.2), h2 = h * (0.15 + rand() * 0.25);
      const u = put(new Mesh(box, facade(w2, h2, tint, glow)));
      u.scale.set(w2, h2, d2); u.position.set(cx, top + h2 / 2, cz); u.rotation.y = yaw; u.updateMatrix();
      top += h2;
    }
    if (rand() < 0.6) { // rooftop plant
      const p = put(new Mesh(box, plant));
      p.scale.set(w * 0.35, 2.5, d * 0.3); p.position.set(cx, top + 1.25, cz); p.rotation.y = yaw; p.updateMatrix();
    }
    if (top > 60) { // mast + aircraft warning light
      const mast = put(new Mesh(box, plant));
      mast.scale.set(0.5, 9, 0.5); mast.position.set(cx, top + 4.5, cz); mast.updateMatrix();
      const b = put(new Mesh(ball, beacon)); b.position.set(cx, top + 9.3, cz); b.updateMatrix();
    }
  }
  return out;
}
