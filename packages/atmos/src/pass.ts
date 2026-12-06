/** Tiny fullscreen-pass helper (like core's FullscreenPass, but can target cube faces / viewports). */
import {
  BufferGeometry,
  ClampToEdgeWrapping,
  Float32BufferAttribute,
  GLSL3,
  HalfFloatType,
  LinearFilter,
  Mesh,
  NearestFilter,
  NoBlending,
  OrthographicCamera,
  RGBAFormat,
  RawShaderMaterial,
  WebGLRenderTarget,
  type IUniform,
  type TextureDataType,
  type WebGLRenderer,
  type Wrapping,
  type MagnificationTextureFilter,
  type MinificationTextureFilter,
} from 'three';

const VERT = /* glsl */ `
precision highp float;
in vec3 position;
in vec2 uv;
out vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

const HEADER = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler3D;
precision highp samplerCube;
in vec2 vUv;
`;

let geo: BufferGeometry | null = null;
export function fsTriangle(): BufferGeometry {
  if (!geo) {
    geo = new BufferGeometry();
    geo.setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    geo.setAttribute('uv', new Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));
  }
  return geo;
}
const cam = new OrthographicCamera(-1, 1, 1, -1, 0, 1);

export class Pass {
  readonly material: RawShaderMaterial;
  readonly uniforms: Record<string, IUniform>;
  readonly mesh: Mesh;
  constructor(frag: string, uniforms: Record<string, IUniform>, defines: Record<string, string | number> = {}) {
    this.uniforms = uniforms;
    this.material = new RawShaderMaterial({
      glslVersion: GLSL3,
      vertexShader: VERT,
      fragmentShader: HEADER + frag,
      uniforms,
      defines,
      depthTest: false,
      depthWrite: false,
      blending: NoBlending,
      toneMapped: false,
    });
    this.mesh = new Mesh(fsTriangle(), this.material);
    this.mesh.frustumCulled = false;
  }
  render(renderer: WebGLRenderer, target: WebGLRenderTarget | null, face = 0): void {
    const prevAuto = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(target, face);
    renderer.render(this.mesh, cam);
    renderer.autoClear = prevAuto;
  }
  dispose(): void { this.material.dispose(); }
}

export function makeRT(
  w: number,
  h: number,
  opts: { type?: TextureDataType; filter?: 'linear' | 'nearest'; wrap?: Wrapping; count?: number; depth?: boolean } = {},
): WebGLRenderTarget {
  const f: MagnificationTextureFilter & MinificationTextureFilter = opts.filter === 'nearest' ? NearestFilter : LinearFilter;
  const rt = new WebGLRenderTarget(w, h, {
    type: opts.type ?? HalfFloatType,
    format: RGBAFormat,
    minFilter: f,
    magFilter: f,
    wrapS: opts.wrap ?? ClampToEdgeWrapping,
    wrapT: ClampToEdgeWrapping,
    depthBuffer: opts.depth ?? false,
    generateMipmaps: false,
    count: opts.count ?? 1,
  });
  for (const t of rt.textures) {
    t.minFilter = f;
    t.magFilter = f;
    t.wrapS = opts.wrap ?? ClampToEdgeWrapping;
    t.wrapT = ClampToEdgeWrapping;
  }
  return rt;
}
