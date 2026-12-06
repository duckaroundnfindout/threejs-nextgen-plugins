/** Worker entry for the canyon rock generators in ./rockgen. */
import { wall, mesa, type RockJob, type RockMesh } from './rockgen';

self.onmessage = (e: MessageEvent<RockJob>) => {
  const j = e.data;
  let full: RockMesh, proxy: RockMesh;
  if (j.type === 'wall') {
    const nv = Math.round(Math.sqrt(j.triangles / 2 / 1.3)), nu = Math.round(nv * 1.3);
    full = wall(j.seed, nu, nv); proxy = wall(j.seed, 84, 64);
  } else {
    const r = Math.round(Math.sqrt(j.triangles / 2));
    full = mesa(j.seed, r); proxy = mesa(j.seed, 48);
  }
  const bufs = [full, proxy].flatMap((m) => [m.positions.buffer, m.indices.buffer, m.colors.buffer]);
  (self as unknown as Worker).postMessage({ id: j.id, full, proxy }, bufs as ArrayBuffer[]);
};
