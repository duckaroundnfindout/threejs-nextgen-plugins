/**
 * Spectators for the meet: stylised low-poly people (tools/blender/props/make_people.py) in rain
 * jackets, hoodies and coats, some under umbrellas, gathered in small groups round the cars. They
 * film on their phones, chat, point, crouch to look at wheels and wander between cars.
 */
import type { Scene, WebGLRenderer } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { Horde } from '@threejs-nextgen/horde';
import type { World } from './scene';

/** Muted night-out clothing with a few bright jackets. */
const TINTS = [0x22262e, 0x3a3f48, 0x1c2a44, 0x3a2024, 0x343f2a, 0x5a4a30, 0x2a3a52, 0x1a1a1c, 0x50555c, 0x6a2a22, 0x8a4a1c, 0x24484a, 0x9a8450, 0x2e2a3a];

const PEOPLE: Array<[string, number]> = [['hoodie', 1.78], ['jacket', 1.8], ['coat', 1.76], ['woman', 1.68]];

export async function createCrowd(scene: Scene, renderer: WebGLRenderer, world: World, count: number) {
  const horde = await Horde.create({ renderer });
  const loader = new GLTFLoader();
  const archetypes = await Promise.all(PEOPLE.map(async ([name, height]) => {
    const gltf = await loader.loadAsync(`./props/person_${name}.glb`);
    return horde.createArchetype(gltf, {
      height, lods: 3, tint: ['prop_Jacket'],
      locomotion: { idle: ['Idle', 'IdleLook'], walk: 'Walking', run: 'Running' },
      actions: name === 'coat'
        ? [{ clip: 'Talk', loop: true, min: 4, max: 9 }, { clip: 'IdleLook', loop: true, min: 4, max: 8 }]
        : [{ clip: 'Phone', loop: true, min: 4, max: 10, weight: 3 }, { clip: 'Talk', loop: true, min: 4, max: 10, weight: 3 },
          { clip: 'Point', weight: 1.5 }, { clip: 'Crouch', weight: name === 'woman' ? 0.5 : 1.5 }, { clip: 'Wave', weight: 0.5 }],
    });
  }));
  const crowd = horde.createCrowd(archetypes, { capacity: 6000, bounds: { minX: -30, minZ: -16, maxX: 30, maxZ: 30 } });
  scene.add(crowd.object3d);
  for (const [x, z, hx, hz, yaw] of world.obstacles) crowd.addObstacle({ type: 'box', x, z, halfX: hx, halfZ: hz, angle: yaw });
  for (const car of world.cars) {
    crowd.addPointOfInterest({
      position: { x: car.position.x, y: 0, z: car.position.z }, halfExtents: { x: 2.4, z: 1.1 }, angle: car.yaw,
      ring: 0.9, capacity: car === world.cars[0] ? 7 : 5, weight: car === world.cars[0] ? 4 : 1,
    });
  }
  crowd.rebuildNavigation();
  crowd.params.leaveProbability = 0.25;

  let seed = 1234;
  const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  const ids: number[] = [];
  const blocked = (x: number, z: number) => world.obstacles.some(([ox, oz, hx, hz, yaw]) => {
    const c = Math.cos(yaw), s = Math.sin(yaw), dx = x - ox, dz = z - oz;
    return Math.abs(dx * c - dz * s) < hx + 0.5 && Math.abs(dx * s + dz * c) < hz + 0.5;
  });
  const setCount = (n: number) => {
    while (ids.length > n) crowd.despawn(ids.pop()!);
    let guard = 0;
    while (ids.length < n && guard++ < n * 40) {
      // groups: most spawn near a car (hero favoured), the rest anywhere on the lot
      const k = ids.length;
      const car = k < 6 ? world.cars[0] : world.cars[(rand() * world.cars.length) | 0];
      const near = k < 0.85 * Math.max(n, 1) && n < 200;
      // start on the viewing ring round the car (local x = along the car), not in front of the hero's nose
      let a = rand() * 6.283;
      if (car === world.cars[0] && Math.cos(a) > 0.5) a += Math.PI * 0.6;
      const lx = Math.cos(a) * (3.1 + rand() * 0.7), lz = Math.sin(a) * (1.9 + rand() * 0.6);
      const cy = Math.cos(car.yaw), sy = Math.sin(car.yaw);
      const x = near ? car.position.x + lx * cy + lz * sy : -22 + rand() * 44;
      const z = near ? car.position.z - lx * sy + lz * cy : -3 + rand() * 24;
      if (blocked(x, z) || Math.abs(x) > 23 || z < -14 || z > 25) continue;
      const kind = rand();
      ids.push(crowd.spawn({
        position: { x, y: 0, z }, heading: Math.atan2(car.position.x - x, car.position.z - z), archetype: kind < 0.3 ? 0 : kind < 0.55 ? 1 : kind < 0.72 ? 2 : 3,
        tint: TINTS[(rand() * TINTS.length) | 0], scale: 0.94 + rand() * 0.12,
        behavior: near || rand() < 0.6 ? 'poi' : 'wander',
      }));
    }
  };
  setCount(count);
  return { horde, crowd, archetypes, setCount, get count() { return ids.length; } };
}
