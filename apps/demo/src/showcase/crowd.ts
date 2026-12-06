/**
 * Spectators for the meet: six rigged low-poly people (tools/blender/props/make_people.py) in
 * hoodies, bombers, puffers, coats, trenches and parkas, two of them under umbrellas, gathered in
 * small groups round the cars. They film and scroll on their phones, chat, point, kneel to look at
 * wheels and wander between cars; clips are IK-posed so idles shift weight on planted feet.
 */
import type { MeshStandardMaterial, Scene, WebGLRenderer } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { Horde } from '@threejs-nextgen/horde';
import type { ActionOptions } from '@threejs-nextgen/horde';
import type { World } from './scene';

/** Jacket hue shifts (Horde keeps each jacket's own brightness); 0 = the modelled colour. */
const TINTS = [0, 0, 0, 0x22262e, 0x1c2a44, 0x3a2024, 0x343f2a, 0x5a4a30, 0x2a3a52, 0x6a2a22, 0x8a4a1c, 0x24484a, 0x9a8450, 0x2e2a3a, 0x4a2a5a];

const phone: ActionOptions[] = [
  { clip: 'Phone', loop: true, min: 4, max: 10, weight: 2.5 }, { clip: 'Photo', loop: true, min: 4, max: 9, weight: 2 },
];
const chat: ActionOptions[] = [{ clip: 'Talk', loop: true, min: 4, max: 10, weight: 3 }, { clip: 'IdleLook', loop: true, min: 4, max: 8, weight: 1 }];
const gesture: ActionOptions[] = [{ clip: 'Point', weight: 1.2 }, { clip: 'Wave', weight: 0.4 }];

/** [file, height (m), spawn weight, actions] */
const PEOPLE: Array<[string, number, number, ActionOptions[]]> = [
  ['hoodie', 1.78, 1.2, [...phone, ...chat, ...gesture, { clip: 'Crouch', weight: 1.4 }]],
  ['jacket', 1.8, 1.1, [...phone, ...chat, ...gesture, { clip: 'Crouch', weight: 1.2 }]],
  ['coat', 1.77, 0.6, [...chat]],
  ['woman', 1.67, 1.0, [...phone, ...chat, ...gesture, { clip: 'Crouch', weight: 0.4 }]],
  ['raincoat', 1.68, 0.6, [...chat]],
  ['parka', 1.8, 0.9, [{ clip: 'Photo', loop: true, min: 5, max: 12, weight: 4 }, ...chat, ...gesture, { clip: 'Crouch', weight: 2 }]],
];

export async function createCrowd(scene: Scene, renderer: WebGLRenderer, world: World, count: number) {
  const horde = await Horde.create({ renderer });
  const loader = new GLTFLoader();
  const archetypes = await Promise.all(PEOPLE.map(async ([name, height, , actions]) => {
    const gltf = await loader.loadAsync(`./props/person_${name}.glb`);
    return horde.createArchetype(gltf, {
      height, lods: 3, tint: ['prop_Jacket'],
      locomotion: { idle: ['Idle', 'IdleLook'], walk: 'Walking', run: 'Running' },
      actions,
      // Atmos would soak cloth and skin to ~30 % albedo under a water film (black plastic at night):
      // keep those matte and coloured; umbrellas, phones and eyes stay wet/glossy. (Flagging the
      // glossy or emissive parts too turns the whole frame black - see the report.)
      material: (m) => { if ((m as MeshStandardMaterial).roughness > 0.4) m.userData.atmosNoWet = true; },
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
  const totalW = PEOPLE.reduce((s, p) => s + p[2], 0);
  const pick = () => { let r = rand() * totalW; for (let i = 0; i < PEOPLE.length; i++) if ((r -= PEOPLE[i][2]) < 0) return i; return 0; };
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
      const tint = TINTS[(rand() * TINTS.length) | 0];
      ids.push(crowd.spawn({
        position: { x, y: 0, z }, heading: Math.atan2(car.position.x - x, car.position.z - z), archetype: pick(),
        tint: tint || null, scale: 0.95 + rand() * 0.1,
        behavior: near || rand() < 0.6 ? 'poi' : 'wander',
      }));
    }
  };
  setCount(count);
  return { horde, crowd, archetypes, setCount, get count() { return ids.length; } };
}
