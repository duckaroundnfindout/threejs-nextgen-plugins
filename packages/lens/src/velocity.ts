/**
 * @deprecated Motion vectors moved to core: Lens now consumes the pipeline's shared velocity
 * buffer (`pipeline.velocity`, `ctx.velocityTexture`, requested via `Effect.needsVelocity`),
 * which also covers InstancedMesh per-instance motion, SkinnedMesh bone motion and custom
 * `VelocityProvider`s (Horde crowds). This wrapper keeps the old standalone API working.
 */
import { VelocityBuffer } from '@threejs-nextgen/core';
import type { FrameContext } from '@threejs-nextgen/core';
import type { Texture, WebGLRenderTarget } from 'three';

export class VelocityPass {
  private readonly buffer = new VelocityBuffer();
  get target(): WebGLRenderTarget { return this.buffer.target; }
  /** Number of objects drawn into the velocity target last frame. */
  get count(): number { return this.buffer.stats.objects; }
  setSize(w: number, h: number): void { this.buffer.setSize(w, h); }
  /** Builds a full velocity buffer (camera + objects). Returns true when objects were drawn. */
  render(ctx: FrameContext, depth: Texture): boolean {
    void depth;
    this.buffer.render(ctx);
    return this.buffer.stats.objects > 0;
  }
  dispose(): void { this.buffer.dispose(); }
}
