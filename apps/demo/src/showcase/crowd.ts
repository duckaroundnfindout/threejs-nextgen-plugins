/** Spectators for the meet: robots that gather round cars, idle, wave, dance and wander between them. */
import type { Scene, WebGLRenderer } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { Horde } from '@threejs-nextgen/horde';
import type { World } from './scene';

const TINTS = [0xe85d4a, 0x4a90e8, 0xf2c14e, 0x5ad18a, 0xb06ae8, 0xe8e8ec, 0x30c8d8, 0xff8a3c, 0x555a66, 0xff5fa8];

export async function createCrowd(scene: Scene, renderer: WebGLRenderer, world: World, count: number) {
  const horde = await Horde.create({ renderer });
  const gltf = await new GLTFLoader().loadAsync('./horde/RobotExpressive.glb');
  const robot = await horde.createArchetype(gltf, {
    height: 1.2, lods: 4,
    actions: [{ clip: 'Wave' }, { clip: 'ThumbsUp' }, { clip: 'Dance', loop: true, min: 4, max: 9 }, { clip: 'Yes' }],
  });
  const crowd = horde.createCrowd([robot], { capacity: 6000, bounds: { minX: -30, minZ: -16, maxX: 30, maxZ: 30 } });
  scene.add(crowd.object3d);
  for (const [x, z, hx, hz, yaw] of world.obstacles) crowd.addObstacle({ type: 'box', x, z, halfX: hx, halfZ: hz, angle: yaw });
  for (const car of world.cars) {
    crowd.addPointOfInterest({
      position: { x: car.position.x, y: 0, z: car.position.z }, halfExtents: { x: 2.9, z: 1.6 }, angle: car.yaw,
      ring: 1.4, capacity: 9, weight: car === world.cars[0] ? 3 : 1,
    });
  }
  crowd.rebuildNavigation();

  let seed = 1234;
  const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  const ids: number[] = [];
  const setCount = (n: number) => {
    while (ids.length > n) crowd.despawn(ids.pop()!);
    let guard = 0;
    while (ids.length < n && guard++ < n * 20) {
      const x = -24 + rand() * 48, z = -3 + rand() * 20;
      if (world.obstacles.some(([ox, oz, hx, hz]) => Math.abs(x - ox) < Math.max(hx, hz) + 0.6 && Math.abs(z - oz) < Math.max(hx, hz) + 0.6)) continue;
      const r = rand();
      ids.push(crowd.spawn({
        position: { x, y: 0, z }, heading: rand() * 6.283, tint: TINTS[(rand() * TINTS.length) | 0], scale: 0.92 + rand() * 0.16,
        behavior: r < 0.72 ? 'poi' : 'wander',
      }));
    }
  };
  setCount(count);
  return { horde, crowd, robot, setCount, get count() { return ids.length; } };
}
