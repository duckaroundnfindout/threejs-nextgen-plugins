/**
 * The virtualized rock: a handful of dense procedural assets (two cliff panels and a mesa built
 * in our own worker, boulders / scree / hoodoos / arches generated inside Strata's WASM workers)
 * instanced hundreds of times along the canyon. Each StrataMesh gets a low-poly InstancedMesh
 * twin on layer 1: Lumina voxelises it (layers are not checked there, the camera never draws it),
 * and the "Strata off" comparison shows it as the geometry a conventional game would ship.
 */
import {
  BufferGeometry, Color, Float32BufferAttribute, Group, IcosahedronGeometry, InstancedMesh, Matrix4, Mesh,
  MeshStandardMaterial, Quaternion, TorusGeometry, Uint8BufferAttribute, Vector3,
} from 'three';
import { Strata, StrataMesh, type StrataAsset, type StrataSourceMesh } from '@threejs-nextgen/strata';
import { Track, SHOULDER } from './track';
import { rng, Noise } from './noise';
import { WALL, type RockMesh } from './rockgen';

export interface Circle { x: number; z: number; r: number }
export interface Rocks {
  group: Group;
  meshes: StrataMesh[];
  proxies: InstancedMesh[];
  material: MeshStandardMaterial;
  colliders: Circle[];
  arch: { s: number; position: Vector3 };
  setStrata(on: boolean): void;
  info: { assets: number; sourceAssetTriangles: number; buildMs: number };
}

const UP = new Vector3(0, 1, 0);

function toGeometry(m: RockMesh): BufferGeometry {
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(m.positions, 3));
  g.setAttribute('color', new Uint8BufferAttribute(m.colors, 4, true));
  g.setIndex(Array.from(m.indices));
  g.computeVertexNormals();
  return g;
}

/**
 * A low-poly Lumina proxy that hugs a Strata asset: an icosphere whose vertices are pushed out to
 * the asset's surface along their direction (star-shaped fit in the asset's bounding box), then
 * shrunk a little so the voxel solid stays inside the rock. A loose icosahedron proxy casts
 * polygonal sun shadows at golden hour that do not match the rock and darkens its top.
 */
function fitProxy(asset: StrataAsset, detail = 2, shrink = 0.93): BufferGeometry {
  const pa = asset.geometry.getAttribute('position');
  const ico = new IcosahedronGeometry(1, detail);
  if (!pa || pa.count < 8) return ico;
  const arr = pa.array as Int16Array, stride = pa.itemSize, n = pa.count, step = Math.max(1, Math.floor(n / 30000));
  const pts: number[] = [];
  const v = new Vector3(), lo = new Vector3(1e9, 1e9, 1e9), hi = new Vector3(-1e9, -1e9, -1e9);
  for (let i = 0; i < n; i += step) {
    v.set(arr[i * stride] / 32767, arr[i * stride + 1] / 32767, arr[i * stride + 2] / 32767).applyMatrix4(asset.dequant);
    pts.push(v.x, v.y, v.z); lo.min(v); hi.max(v);
  }
  const c = lo.clone().add(hi).multiplyScalar(0.5), h = hi.clone().sub(lo).multiplyScalar(0.5).max(new Vector3(1e-3, 1e-3, 1e-3));
  const m = pts.length / 3, dirs: Vector3[] = [], rad: number[] = [];
  for (let k = 0; k < m; k++) {
    const d = new Vector3((pts[k * 3] - c.x) / h.x, (pts[k * 3 + 1] - c.y) / h.y, (pts[k * 3 + 2] - c.z) / h.z);
    rad.push(d.length()); dirs.push(d.normalize());
  }
  const p = ico.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    v.set(p.getX(i), p.getY(i), p.getZ(i)).normalize();
    let best = 0;
    for (let k = 0; k < m; k++) if (dirs[k].dot(v) > 0.96 && rad[k] > best) best = rad[k];
    if (best === 0) best = 0.6;
    const r = best * shrink;
    p.setXYZ(i, c.x + v.x * r * h.x, c.y + v.y * r * h.y, c.z + v.z * r * h.z);
  }
  ico.computeVertexNormals();
  return ico;
}

/**
 * A 4 m patch of gravel: ~170 lumpy pebbles (noise-displaced icospheres, varnished tops, pale
 * undersides, mixed sandstone / basalt / quartz colours), merged into one dense mesh so Strata can
 * virtualize it as a single asset. A thousand patch instances read as continuous scree and cost a
 * fraction of nine thousand single-pebble instances.
 */
function pebblePatch(seed: number, count = 170, radius = 2.2): StrataSourceMesh {
  const r = rng(seed), nz = new Noise(seed + 3);
  const base = new IcosahedronGeometry(1, 2);
  const bp = base.getAttribute('position'), bi = base.index ? Array.from(base.index.array) : null;
  const P: number[] = [], C: number[] = [], I: number[] = [];
  const pal = [[150, 92, 60], [120, 74, 50], [176, 128, 88], [88, 70, 58], [196, 178, 150], [104, 52, 34]];
  const v = new Vector3();
  for (let k = 0; k < count; k++) {
    const a = r() * Math.PI * 2, d = Math.sqrt(r()) * radius;
    const cx = Math.cos(a) * d, cz = Math.sin(a) * d;
    const sz = 0.012 + Math.pow(r(), 3) * 0.11, sy = sz * (0.45 + r() * 0.4), sx = sz * (0.8 + r() * 0.5);
    const yaw = r() * 6.28, cy = Math.cos(yaw), sn = Math.sin(yaw);
    const col = pal[Math.floor(r() * pal.length)], tone = 0.8 + r() * 0.35;
    const o = P.length / 3, off = r() * 100;
    // non-indexed icosphere -> weld by using the base index if present
    const n = bp.count;
    for (let i = 0; i < n; i++) {
      v.set(bp.getX(i), bp.getY(i), bp.getZ(i));
      const dsp = 1 + 0.22 * nz.n3(v.x * 1.7 + off, v.y * 1.7, v.z * 1.7) + 0.08 * nz.n3(v.x * 4 + off, v.y * 4, v.z * 4);
      const lx = v.x * sx * dsp, ly = v.y * sy * dsp, lz = v.z * sz * dsp;
      P.push(cx + lx * cy - lz * sn, Math.max(ly + sy * 0.35, -sy * 0.2), cz + lx * sn + lz * cy);
      const top = 0.75 + 0.35 * Math.max(0, v.y);
      C.push(Math.min(255, col[0] * tone * top), Math.min(255, col[1] * tone * top), Math.min(255, col[2] * tone * top), 255);
    }
    if (bi) for (const x of bi) I.push(o + x); else for (let i = 0; i < n; i++) I.push(o + i);
  }
  return { positions: new Float32Array(P), indices: new Uint32Array(I), colors: new Uint8Array(C) };
}

let jobId = 0;
function runWorker(type: 'wall' | 'mesa', seed: number, triangles: number): Promise<{ full: RockMesh; proxy: RockMesh }> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL('./rockgen.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (e) => { resolve(e.data); w.terminate(); };
    w.onerror = (e) => { reject(new Error(e.message)); w.terminate(); };
    w.postMessage({ id: ++jobId, type, seed, triangles });
  });
}

export async function buildRocks(strata: Strata, track: Track, opts: { detail: number; onProgress(msg: string): void }): Promise<Rocks> {
  const t0 = performance.now();
  const D = opts.detail;
  const group = new Group(); group.name = 'rocks';
  const material = new MeshStandardMaterial({ vertexColors: true, roughness: 0.9, metalness: 0, name: 'rock' });
  const proxyMat = new MeshStandardMaterial({ color: 0x9a5434, roughness: 0.95, name: 'rockProxy' });
  proxyMat.userData.luminaAlbedo = new Color(0.55, 0.26, 0.13);
  const colliders: Circle[] = [];
  const rand = rng(77);
  const L = track.length;
  let done = 0;
  const tick = (what: string) => opts.onProgress(`Building virtualized rock… ${++done}/8 (${what})`);

  // ---------------- assets (all in parallel)
  const wallJob = (seed: number) => runWorker('wall', seed, 900_000 * D).then(async (r) => {
    const asset = await strata.build({ positions: r.full.positions, indices: r.full.indices, colors: r.full.colors }, { transfer: true });
    tick('cliff'); return { asset, proxy: toGeometry(r.proxy) };
  });
  const gen = (kind: 'boulder' | 'spire' | 'ring', seed: number, tris: number, what: string) =>
    strata.generate({ kind, seed, triangles: Math.round(tris * D) }).then((a) => { tick(what); return a; });
  const mesaJob = runWorker('mesa', 4, 400_000 * D).then(async (r) => {
    // the mesa goes through the glTF-style path: a plain dense Mesh, virtualized in place
    const holder = new Group();
    const mesh = new Mesh(toGeometry(r.full), material); mesh.name = 'mesa';
    mesh.castShadow = true; mesh.receiveShadow = true;
    holder.add(mesh);
    const { meshes } = await strata.virtualize(holder, { minTriangles: 50_000 });
    tick('mesa');
    return { mesh: meshes[0], proxy: toGeometry(r.proxy) };
  });
  const [wallA, wallB, boulder, scree, arch, hoodoo, mesa, pebble] = await Promise.all([
    wallJob(11), wallJob(23),
    gen('boulder', 3, 600_000, 'boulders'), gen('boulder', 21, 160_000, 'scree'),
    gen('ring', 9, 700_000, 'arch'), gen('spire', 5, 500_000, 'hoodoo'), mesaJob,
    strata.build(pebblePatch(41), { transfer: true }).then((a) => { tick('gravel'); return a; }),
  ]);

  // ---------------- placement
  const meshes: StrataMesh[] = [], proxies: InstancedMesh[] = [];
  const add = (asset: StrataAsset | StrataMesh, proxyGeo: BufferGeometry, mats: Matrix4[], name: string, lumina = true) => {
    if (!mats.length) return;
    const m = asset instanceof StrataMesh ? asset : new StrataMesh(asset, material, mats.length);
    if (asset instanceof StrataMesh) { m.removeFromParent(); m.position.set(0, 0, 0); m.quaternion.identity(); m.scale.set(1, 1, 1); m.setInstanceCount(mats.length); }
    mats.forEach((mm, i) => m.setMatrixAt(i, mm));
    m.name = name; m.castShadow = true; m.receiveShadow = true;
    m.userData.luminaIgnore = true;
    group.add(m); meshes.push(m);
    const p = new InstancedMesh(proxyGeo, proxyMat, mats.length);
    mats.forEach((mm, i) => p.setMatrixAt(i, mm));
    p.name = name + '-proxy'; p.layers.set(1); p.castShadow = true; p.receiveShadow = true;
    if (!lumina) p.userData.luminaIgnore = true;
    group.add(p); proxies.push(p);
  };
  const M = (x: number, y: number, z: number, yaw: number, sx: number, sy: number, sz: number, tilt = 0) => {
    const q = new Quaternion().setFromAxisAngle(UP, yaw);
    if (tilt) q.premultiply(new Quaternion().setFromAxisAngle(new Vector3(Math.cos(yaw * 3), 0, Math.sin(yaw * 3)), tilt));
    return new Matrix4().compose(new Vector3(x, y, z), q, new Vector3(sx, sy, sz));
  };

  // cliffs on both sides of the road
  const wallsA: Matrix4[] = [], wallsB: Matrix4[] = [];
  let flip = 0;
  for (const side of [-1, 1]) {
    for (let s = 0; s < L; s += 44) {
      const ss = s + (rand() - 0.5) * 10;
      const { p, out } = track.frame(ss);
      const probe = p.clone().addScaledVector(out, side * 34);
      const foot = track.footDist(probe.x, probe.z);
      const at = p.clone().addScaledVector(out, side * (foot + 4.5));
      const back = p.clone().addScaledVector(out, side * (foot + 30));
      const top = track.topHeight(back.x, back.z, side < 0);
      if (top < 18) continue;
      // the plateau must continue along the panel's width, or its ends stand free and show their edges
      let held = true;
      for (const a of [-32, 32]) {
        const { p: pa, out: oa } = track.frame(ss + a);
        const b2 = pa.clone().addScaledVector(oa, side * (foot + 30));
        if (track.topHeight(b2.x, b2.z, side < 0) < top * 0.75 || track.riverDist(b2.x, b2.z) < 18) held = false;
      }
      if (!held) continue;
      if (track.riverDist(at.x, at.z) < 18) continue; // the river's slot canyon
      const base = track.height(p.x + out.x * side * foot, p.z + out.z * side * foot);
      const sy = Math.min(2.4, Math.max(0.45, (top - base - 2) / WALL.height));
      const dir = out.clone().multiplyScalar(-side);
      const yaw = Math.atan2(dir.x, dir.z);
      (flip++ % 2 ? wallsA : wallsB).push(M(at.x, base - 0.6, at.z, yaw + (rand() - 0.5) * 0.12, 0.95 + rand() * 0.25, sy, 0.9 + rand() * 0.3));
    }
  }
  // escarpments away from the road (plateau edges, the slot canyon): find steep terrain on a grid
  // and face a panel down the slope, so no smooth height-field cliff is left uncovered
  for (let z = -1100; z <= 1100; z += 38) for (let x = -800; x <= 800; x += 38) {
    const px = x + (rand() - 0.5) * 16, pz = z + (rand() - 0.5) * 16;
    const dd = Math.abs(track.dist(px, pz));
    if (dd < track.footDist(px, pz) + 24 && track.riverDist(px, pz) > 40) continue;
    const e = 7, gx = track.height(px + e, pz) - track.height(px - e, pz), gz = track.height(px, pz + e) - track.height(px, pz - e);
    const g = Math.hypot(gx, gz) / (2 * e);
    if (g < 0.9) continue;
    const ux = gx / (g * 2 * e), uz = gz / (g * 2 * e); // uphill
    const lo = track.height(px - ux * 14, pz - uz * 14), hi = track.height(px + ux * 18, pz + uz * 18);
    if (hi - lo < 22 || Math.abs(track.height(px + ux * 40, pz + uz * 40) - hi) > 8) continue;
    // the cliff must hold its height along the whole 72 m panel, or the panel's ends float
    let ok = true;
    for (const a of [-30, 30]) {
      const qx = px - uz * a, qz = pz + ux * a;
      const h1 = track.height(qx + ux * 18, qz + uz * 18), h0 = track.height(qx - ux * 14, qz - uz * 14);
      if (Math.abs(h1 - hi) > 6 || Math.abs(h0 - lo) > 6) ok = false;
    }
    if (!ok) continue;
    const yaw = Math.atan2(-ux, -uz);
    (flip++ % 2 ? wallsA : wallsB).push(M(px - ux * 5, lo - 0.6, pz - uz * 5, yaw + (rand() - 0.5) * 0.2, 0.9 + rand() * 0.3, Math.min(2.4, (hi - lo - 1) / WALL.height), 0.9 + rand() * 0.3));
  }
  add(wallA.asset, wallA.proxy, wallsA, 'cliff A');
  add(wallB.asset, wallB.proxy, wallsB, 'cliff B');

  // the arch over the road (in the narrows) and a free-standing one out in a valley
  let archS = 0, best = -1;
  for (let s = 0.15 * L; s < 0.5 * L; s += 10) {
    const { p, out } = track.frame(s);
    const q = p.clone().addScaledVector(out, 60);
    const k = Math.abs(track.curvature(s));
    const score = track.narrows(q.x, q.z) - k * 60 - (Math.abs(s - track.bridge.s) < 200 ? 5 : 0);
    if (score > best) { best = score; archS = s; }
  }
  const archs: Matrix4[] = [];
  const af = track.frame(archS);
  const archPos = af.p.clone();
  {
    const sc = 15;
    archs.push(M(archPos.x, -0.3 * sc, archPos.z, Math.atan2(af.t.x, af.t.z), sc, sc, sc * 1.1));
    for (const side of [-1, 1]) colliders.push({ x: archPos.x + af.out.x * side * 12.5, z: archPos.z + af.out.z * side * 12.5, r: 5.2 });
  }
  // free-standing arch on the valley floor
  for (let tries = 0; tries < 200; tries++) {
    const s = rand() * L, { p, out } = track.frame(s);
    const d = 70 + rand() * 60, q = p.clone().addScaledVector(out, d);
    if (track.narrows(q.x, q.z) > 0.1 || track.riverDist(q.x, q.z) < 30 || Math.abs(track.dist(q.x, q.z)) < 50) continue;
    archs.push(M(q.x, track.height(q.x, q.z) - 2.5, q.z, rand() * 6.28, 11, 11, 11));
    break;
  }
  add(arch, new TorusGeometry(1, 0.36, 8, 28).translate(0, 0.72, 0), archs, 'arches');

  // boulders on the talus and valley floor, bigger towards the cliff foot (rockfall)
  const bould: Matrix4[] = [], scr: Matrix4[] = [];
  const free = (x: number, z: number) => track.riverDist(x, z) > 9 && Math.abs(track.dist(x, z)) > SHOULDER + 0.6;
  for (let i = 0, tries = 0; i < 240 * Math.min(1, D + 0.3) && tries < 6000; tries++) {
    const s = rand() * L, side = rand() < 0.5 ? -1 : 1, { p, out } = track.frame(s);
    const foot = track.footDist(p.x + out.x * side * 34, p.z + out.z * side * 34);
    const valley = side > 0 && track.narrows(p.x + out.x * 60, p.z + out.z * 60) < 0.3;
    const t = Math.pow(rand(), 0.6);
    const d = SHOULDER + 2.5 + t * (valley && rand() < 0.5 ? 150 : foot - SHOULDER);
    const x = p.x + out.x * side * d + (rand() - 0.5) * 4, z = p.z + out.z * side * d + (rand() - 0.5) * 4;
    if (!free(x, z)) continue;
    const sc = 0.35 + Math.pow(rand(), 2.2) * (1.2 + 3.2 * t);
    if (Math.abs(track.dist(x, z)) - sc * 1.4 < SHOULDER + 0.3) continue;
    bould.push(M(x, track.height(x, z) - 0.12 * sc, z, rand() * 6.28, sc * (0.9 + rand() * 0.3), sc * (0.7 + rand() * 0.4), sc, (rand() - 0.5) * 0.3));
    if (sc > 0.6) colliders.push({ x, z, r: sc * 1.15 });
    i++;
  }
  // scree: small rocks along the cliff feet and the road edges
  for (let i = 0, tries = 0; i < 420 * D && tries < 8000; tries++) {
    const s = rand() * L, side = rand() < 0.5 ? -1 : 1, { p, out } = track.frame(s);
    const foot = track.footDist(p.x + out.x * side * 34, p.z + out.z * side * 34);
    const d = rand() < 0.35 ? SHOULDER + 0.8 + rand() * 4 : foot - 4 + rand() * 9;
    const x = p.x + out.x * side * d + (rand() - 0.5) * 3, z = p.z + out.z * side * d + (rand() - 0.5) * 3;
    if (!free(x, z)) continue;
    const sc = 0.12 + Math.pow(rand(), 2) * 0.55;
    scr.push(M(x, track.height(x, z) - 0.1 * sc, z, rand() * 6.28, sc, sc * (0.6 + rand() * 0.5), sc * (0.8 + rand() * 0.4), (rand() - 0.5) * 0.6));
    i++;
  }
  // talus aprons: dense scree fans at every cliff foot, coarser towards the wall
  for (let i = 0, tries = 0; i < 1400 * D && tries < 30000; tries++) {
    const s = rand() * L, side = rand() < 0.5 ? -1 : 1, { p, out } = track.frame(s);
    const foot = track.footDist(p.x + out.x * side * 34, p.z + out.z * side * 34);
    if (foot > 60) continue;
    const u = Math.pow(rand(), 0.7); // 0 = out on the fan, 1 = against the wall
    const d = foot + 3 - (1 - u) * 14 + rand() * 3;
    const x = p.x + out.x * side * d + (rand() - 0.5) * 6, z = p.z + out.z * side * d + (rand() - 0.5) * 6;
    if (!free(x, z) || Math.abs(track.dist(x, z)) < SHOULDER + 1.5) continue;
    const sc = 0.1 + Math.pow(rand(), 2.4) * (0.25 + 0.9 * u);
    scr.push(M(x, track.height(x, z) - 0.15 * sc, z, rand() * 6.28, sc, sc * (0.5 + rand() * 0.5), sc * (0.8 + rand() * 0.4), (rand() - 0.5) * 0.8));
    i++;
  }
  // slickrock ledges: wide flat slabs half buried in the sand (not voxelised: the coarse proxy
  // would stand proud of the sand around them and darken it)
  const slabs: Matrix4[] = [];
  for (let i = 0, tries = 0; i < 220 * Math.min(1, D + 0.3) && tries < 6000; tries++) {
    const s = rand() * L, side = rand() < 0.5 ? -1 : 1, { p, out } = track.frame(s);
    const d = SHOULDER + 4 + Math.pow(rand(), 0.8) * 70;
    const x = p.x + out.x * side * d, z = p.z + out.z * side * d;
    if (!free(x, z) || track.height(x, z) > 10) continue;
    const sc = 1.2 + rand() * 3.5;
    if (Math.abs(track.dist(x, z)) - sc * 1.3 < SHOULDER + 0.5) continue;
    slabs.push(M(x, track.height(x, z) - 0.09 * sc, z, rand() * 6.28, sc * 1.4, sc * (0.14 + rand() * 0.12), sc, (rand() - 0.5) * 0.15));
    i++;
  }
  // gravel patches: thousands of pebbles along the verges, the cliff feet and out on the desert
  // floor, as ~1500 instances of one virtualized gravel-patch asset
  const peb: Matrix4[] = [];
  for (let i = 0, tries = 0; i < 1500 * D && tries < 20000; tries++) {
    const s = rand() * L, side = rand() < 0.5 ? -1 : 1, { p, out } = track.frame(s);
    const r = rand();
    const foot = track.footDist(p.x + out.x * side * 34, p.z + out.z * side * 34);
    const d = r < 0.5 ? SHOULDER + 0.6 + rand() * 6 : r < 0.75 ? foot - 10 + rand() * 12 : SHOULDER + 6 + rand() * 40;
    const x = p.x + out.x * side * d, z = p.z + out.z * side * d;
    if (track.riverDist(x, z) < 10 || Math.abs(track.dist(x, z)) < SHOULDER + 0.3) continue;
    const sc = 0.8 + rand() * 0.5;
    peb.push(M(x, track.height(x, z) - 0.03, z, rand() * 6.28, sc, sc, sc));
    i++;
  }
  const boulderProxy = fitProxy(boulder);
  add(boulder, boulderProxy, bould, 'boulders');
  add(scree, boulderProxy, scr, 'scree', false);
  add(boulder, boulderProxy, slabs, 'slabs', false);
  add(pebble, boulderProxy, peb, 'pebbles', false);

  // hoodoos in the open valleys, buttes on the horizon
  const hood: Matrix4[] = [];
  for (let i = 0, tries = 0; i < 46 && tries < 4000; tries++) {
    const s = rand() * L, { p, out } = track.frame(s);
    const d = 28 + rand() * 160;
    const x = p.x + out.x * d, z = p.z + out.z * d;
    if (track.narrows(x, z) > 0.25 || track.riverDist(x, z) < 15 || track.dist(x, z) < 26) continue;
    const sc = 3 + Math.pow(rand(), 1.5) * 7;
    hood.push(M(x, track.height(x, z) - 0.3, z, rand() * 6.28, sc * 1.7, sc * (0.8 + rand() * 0.5), sc * 1.7, (rand() - 0.5) * 0.08));
    colliders.push({ x, z, r: sc * 0.9 });
    i++;
  }
  for (let i = 0, tries = 0; i < 22 && tries < 3000; tries++) {
    const a = rand() * Math.PI * 2, r = 420 + rand() * 1300;
    const x = Math.cos(a) * r * 0.75, z = Math.sin(a) * r * 1.2;
    if (track.narrows(x, z) > 0.2 || track.dist(x, z) < 200) continue;
    const sc = 18 + rand() * 30;
    hood.push(M(x, track.height(x, z) - 4, z, rand() * 6.28, sc * 1.6, sc * (0.9 + rand() * 0.5), sc * 1.6));
    i++;
  }
  add(hoodoo, fitProxy(hoodoo), hood, 'hoodoos');

  // mesas: far away, beyond the valleys
  const mesas: Matrix4[] = [];
  for (let i = 0, tries = 0; i < 14 && tries < 3000; tries++) {
    const a = rand() * Math.PI * 2, r = 900 + rand() * 1800;
    const x = Math.cos(a) * r * 0.8, z = Math.sin(a) * r * 1.25;
    if (track.narrows(x, z) > 0.25 || track.dist(x, z) < 400) continue;
    const sc = 160 + rand() * 260;
    mesas.push(M(x, track.height(x, z) - 6, z, rand() * 6.28, sc, 60 + rand() * 110, sc * (0.6 + rand() * 0.6)));
    i++;
  }
  add(mesa.mesh, mesa.proxy, mesas, 'mesas', false);

  const assets = [wallA.asset, wallB.asset, boulder, scree, arch, hoodoo, pebble];
  return {
    group, meshes, proxies, material, colliders,
    arch: { s: archS, position: archPos },
    setStrata(on: boolean) {
      for (const m of meshes) m.visible = on;
      for (const p of proxies) { if (on) p.layers.set(1); else p.layers.enable(0); }
    },
    info: {
      assets: assets.length + 1,
      sourceAssetTriangles: assets.reduce((a, x) => a + x.info.weldedTriangles, 0) + (mesa.mesh as StrataMesh).asset.info.weldedTriangles,
      buildMs: performance.now() - t0,
    },
  };
}
