/** Fullscreen pass helper (one big triangle + a RawShaderMaterial). Re-exported by index.ts. */
import { BufferGeometry, Float32BufferAttribute, GLSL3, Mesh, NoBlending, OrthographicCamera, RawShaderMaterial } from 'three';
import type { IUniform, WebGLRenderTarget, WebGLRenderer } from 'three';

const FS_VERT = /* glsl */ `
precision highp float;
in vec3 position;
in vec2 uv;
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

const FS_HEADER = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler3D;
precision highp sampler2DArray;
in vec2 vUv;
`;

let fsGeometry: BufferGeometry | null = null;
const fsCamera = new OrthographicCamera(-1, 1, 1, -1, 0, 1);

function fullscreenGeometry(): BufferGeometry {
  if (!fsGeometry) {
    fsGeometry = new BufferGeometry();
    fsGeometry.setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    fsGeometry.setAttribute('uv', new Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));
  }
  return fsGeometry;
}

export interface FullscreenPassOptions {
  /**
   * GLSL ES 3.00 fragment body. A header with precision qualifiers and `in vec2 vUv;` is
   * prepended for you. Declare your own outputs, e.g. `out vec4 fragColor;` (or several
   * `layout(location = n) out ...` for MRT).
   */
  fragmentShader: string;
  uniforms?: Record<string, IUniform>;
  defines?: Record<string, string | number | boolean>;
  /** Optional blending override (default: NoBlending, no depth test/write). */
  configure?(material: RawShaderMaterial): void;
}

/** One big triangle + a RawShaderMaterial. The workhorse of every screen-space effect. */
export class FullscreenPass {
  readonly material: RawShaderMaterial;
  readonly uniforms: Record<string, IUniform>;
  private readonly mesh: Mesh;

  constructor(options: FullscreenPassOptions) {
    this.uniforms = options.uniforms ?? {};
    this.material = new RawShaderMaterial({
      glslVersion: GLSL3,
      vertexShader: FS_VERT,
      fragmentShader: FS_HEADER + options.fragmentShader,
      uniforms: this.uniforms,
      defines: options.defines ?? {},
      depthTest: false,
      depthWrite: false,
      blending: NoBlending,
      toneMapped: false,
    });
    options.configure?.(this.material);
    this.mesh = new Mesh(fullscreenGeometry(), this.material);
    this.mesh.frustumCulled = false;
  }

  /** Render into `target` (null = canvas). Does not clear unless `clear` is true. */
  render(renderer: WebGLRenderer, target: WebGLRenderTarget | null, clear = false): void {
    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = clear;
    renderer.setRenderTarget(target);
    renderer.render(this.mesh, fsCamera);
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;
  }

  dispose(): void {
    this.material.dispose();
  }
}

