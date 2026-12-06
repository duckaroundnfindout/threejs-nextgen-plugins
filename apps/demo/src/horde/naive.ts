/**
 * Baseline for the A/B comparison: what you would write without Horde — one cloned SkinnedMesh
 * hierarchy + AnimationMixer per character (CPU animation, one draw call per mesh part).
 */
import { AnimationMixer, Group, Mesh, type AnimationClip, type Object3D } from 'three';
import { clone as cloneSkinned } from 'three/addons/utils/SkeletonUtils.js';

export class NaiveCrowd {
  readonly object3d = new Group();
  private readonly agents: Array<{ root: Object3D; mixer: AnimationMixer; a: number; r: number; speed: number; cx: number; cz: number }> = [];

  constructor(private readonly source: { scene: Object3D; animations: AnimationClip[] }, private readonly height: number) {
    this.object3d.name = 'NaiveCrowd';
  }

  setCount(n: number): void {
    while (this.agents.length > n) {
      const a = this.agents.pop()!;
      a.mixer.stopAllAction();
      a.root.removeFromParent();
    }
    const walk = this.source.animations.find((c) => c.name === 'Walking')!;
    const idle = this.source.animations.find((c) => c.name === 'Idle')!;
    const dance = this.source.animations.find((c) => c.name === 'Dance')!;
    const box = 1 / 4.45; // RobotExpressive is ~4.45 units tall
    while (this.agents.length < n) {
      const i = this.agents.length;
      const root = cloneSkinned(this.source.scene);
      root.scale.setScalar(this.height * box);
      root.traverse((o) => {
        if ((o as Mesh).isMesh) o.castShadow = o.receiveShadow = true;
      });
      const mixer = new AnimationMixer(root);
      const kind = i % 5;
      const clip = kind < 3 ? walk : kind === 3 ? idle : dance;
      const act = mixer.clipAction(clip);
      act.time = Math.random() * clip.duration;
      act.play();
      const ring = 14 + (i % 40) * 1.4;
      this.agents.push({ root, mixer, a: (i * 2.399) % (Math.PI * 2), r: ring, speed: kind < 3 ? 1.5 : 0, cx: 0, cz: 0 });
      this.object3d.add(root);
    }
  }

  update(dt: number): void {
    for (const a of this.agents) {
      a.a += (a.speed / a.r) * dt;
      const x = a.cx + Math.cos(a.a) * a.r;
      const z = a.cz + Math.sin(a.a) * a.r;
      a.root.position.set(x, 0, z);
      a.root.rotation.y = a.speed > 0 ? -a.a : Math.atan2(-x, -z);
      a.mixer.update(dt);
    }
  }

  get count(): number {
    return this.agents.length;
  }
}
