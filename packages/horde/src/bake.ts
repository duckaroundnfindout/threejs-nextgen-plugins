/**
 * Animation + geometry baking (runs once per archetype, in the browser, at load time).
 *
 * Joints: every skin bone, plus one joint per *rigidly attached* mesh whose transform is
 * animated (meshes parented to bones, e.g. RobotExpressive's limbs, become weight-1 skinned
 * vertices of their parent joint, so "skinned" and "bone-parented" characters bake alike).
 *
 * Bone texture: RGBA32F (or RGBA16F), width = joints * 3 texels (3 rows of a 3x4 matrix),
 * height = sum over clips of (frames + 1). Each clip stores frames at t = i * dur / N for
 * i = 0..N, so row N holds the end pose: a looping clip wraps seamlessly and the shader can
 * linearly filter between row r and r+1 for free frame interpolation.
 *
 * Geometry: all meshes are flattened into "parts" (one per compatible material). Material base
 * colours go into a per-vertex attribute so e.g. a 3-material robot becomes ONE draw call.
 */
import {
  AnimationMixer,
  Bone,
  BufferAttribute,
  BufferGeometry,
  Color,
  LoopOnce,
  Material,
  Matrix3,
  Matrix4,
  Mesh,
  MeshStandardMaterial,
  Object3D,
  PropertyBinding,
  Quaternion,
  SkinnedMesh,
  Vector3,
  type AnimationClip,
} from 'three';

export interface BakeOptions {
  /** Subset (and order) of clips to bake. Default: all. */
  clips?: string[];
  /** Bake rate in frames per second. Default 30 (the shader interpolates between frames). */
  fps?: number;
  /** Normalise the character to this height (metres). Default: keep native size. */
  height?: number;
  /** Extra rotation about +Y (radians) so the character faces +Z. */
  rotateY?: number;
  /**
   * Which material colours receive the per-instance tint: 'auto' (saturated colours and
   * textured materials), a list of material names, or a callback returning 0..1.
   */
  tint?: 'auto' | 'all' | 'none' | string[] | ((m: Material) => number);
}

export interface BakedClip {
  name: string;
  start: number;
  frames: number;
  duration: number;
  /** Ground speed of the planted foot (m/s at unit scale), 0 if not a locomotion cycle. */
  speed: number;
}

export interface BakedPart {
  geometry: BufferGeometry; // position, normal, (uv), hordeColor, hordeJoints, hordeWeights; indexed
  material: Material;
  name: string;
  /**
   * Rest-pose vertex positions in bake space (metres). The `position` attribute is in each
   * joint's *bind* space, which is not one consistent space for bone-parented meshes, so
   * geometric processing (LOD error metrics, components, creases) uses these.
   */
  restPosition: Float32Array;
}

export interface BakeResult {
  jointCount: number;
  width: number;
  height: number;
  data: Float32Array;
  clips: BakedClip[];
  parts: BakedPart[];
  /** Bounding sphere in bake space over all frames: centre height + radius. */
  boundCenterY: number;
  boundRadius: number;
  /** Standing height (rest pose), bake space. */
  characterHeight: number;
  /** Height in the part geometries' own (bind) units, for simplifier error metrics. */
  bindHeight: number;
  /** Rough horizontal radius of the rest pose. */
  footprint: number;
}

const _m = new Matrix4();
const _m2 = new Matrix4();
const _v = new Vector3();
const _q = new Quaternion();

function materialKey(m: Material): string {
  const s = m as MeshStandardMaterial;
  const tex = (t: unknown) => ((t as { uuid?: string } | null)?.uuid ?? '-');
  return [
    m.type,
    tex(s.map),
    tex(s.normalMap),
    tex(s.roughnessMap),
    tex(s.metalnessMap),
    tex(s.emissiveMap),
    tex(s.aoMap),
    tex(s.alphaMap),
    m.transparent,
    m.side,
    m.alphaTest,
    (s.roughness ?? 1).toFixed(2),
    (s.metalness ?? 0).toFixed(2),
    s.emissive ? s.emissive.getHexString() : '-',
    (s as { flatShading?: boolean }).flatShading ? 'flat' : 'smooth',
  ].join('|');
}

function tintWeight(m: Material, mode: BakeOptions['tint']): number {
  if (mode === 'none') return 0;
  if (mode === 'all') return 1;
  if (typeof mode === 'function') return mode(m);
  if (Array.isArray(mode)) return mode.includes(m.name) ? 1 : 0;
  const s = m as MeshStandardMaterial;
  if (s.map) return 0.6;
  const c = s.color ?? new Color(1, 1, 1);
  const mx = Math.max(c.r, c.g, c.b);
  const mn = Math.min(c.r, c.g, c.b);
  const sat = mx > 1e-4 ? (mx - mn) / mx : 0;
  return sat > 0.25 && mx > 0.05 ? 1 : 0;
}

interface PartBuilder {
  key: string;
  material: Material;
  pos: number[];
  nrm: number[];
  uv: number[];
  col: number[];
  joints: number[];
  weights: number[];
  index: number[];
  hasUv: boolean;
}

/** Find the object a track binds to (three resolves by name, then uuid). */
function trackTarget(root: Object3D, trackName: string): Object3D | undefined {
  const parsed = PropertyBinding.parseTrackName(trackName);
  return PropertyBinding.findNode(root, parsed.nodeName) as Object3D | undefined;
}

export function bakeCharacter(root: Object3D, animations: AnimationClip[], options: BakeOptions = {}): BakeResult {
  const fps = options.fps ?? 30;
  const clips = options.clips
    ? options.clips.map((n) => {
        const c = animations.find((a) => a.name === n);
        if (!c) throw new Error(`Horde: clip "${n}" not found (have: ${animations.map((a) => a.name).join(', ')})`);
        return c;
      })
    : animations.slice();
  if (clips.length === 0) throw new Error('Horde: no animation clips to bake');

  // ---- save rest state
  const nodes: Object3D[] = [];
  root.traverse((o) => nodes.push(o));
  const rest = nodes.map((o) => [o.position.clone(), o.quaternion.clone(), o.scale.clone()] as const);
  root.updateMatrixWorld(true);
  const rootInv = root.matrixWorld.clone().invert();

  // ---- animated nodes
  const animated = new Set<Object3D>();
  for (const c of clips) for (const t of c.tracks) {
    const n = trackTarget(root, t.name);
    if (n) animated.add(n);
  }

  // ---- joints
  const jointIndex = new Map<Object3D, number>();
  const joints: Object3D[] = [];
  const boneInv: Matrix4[] = [];
  const addJoint = (o: Object3D, inv: Matrix4) => {
    let j = jointIndex.get(o);
    if (j === undefined) {
      j = joints.length;
      jointIndex.set(o, j);
      joints.push(o);
      boneInv.push(inv.clone());
    }
    return j;
  };
  const meshes: Mesh[] = [];
  root.traverse((o) => {
    if ((o as Mesh).isMesh && o.visible) meshes.push(o as Mesh);
  });
  for (const m of meshes) {
    if ((m as SkinnedMesh).isSkinnedMesh) {
      const sk = (m as SkinnedMesh).skeleton;
      sk.bones.forEach((b, i) => addJoint(b, sk.boneInverses[i]));
    }
  }
  const isUnderAnimated = (o: Object3D): boolean => {
    for (let p: Object3D | null = o; p && p !== root; p = p.parent) if (animated.has(p) || jointIndex.has(p)) return true;
    return false;
  };

  // ---- bake transform: rotate, scale to height, feet on the ground
  const restBox = { min: new Vector3(Infinity, Infinity, Infinity), max: new Vector3(-Infinity, -Infinity, -Infinity) };
  const parts = new Map<string, PartBuilder>();
  const tintMode = options.tint ?? 'auto';

  for (const mesh of meshes) {
    const geo = mesh.geometry as BufferGeometry;
    const pos = geo.getAttribute('position');
    if (!pos) continue;
    let nrmAttr = geo.getAttribute('normal');
    if (!nrmAttr) {
      const g2 = geo.clone();
      g2.computeVertexNormals();
      nrmAttr = g2.getAttribute('normal');
    }
    const uvAttr = geo.getAttribute('uv');
    const skinned = (mesh as SkinnedMesh).isSkinnedMesh;
    const vertexMatrix = new Matrix4();
    let rigidJoint = -1;
    let skinMap: number[] = [];
    if (skinned) {
      const sm = mesh as SkinnedMesh;
      // world-at-bind = bindMatrix * v (three: world = mesh.world * bindInv * sum(...) * bind * v)
      vertexMatrix.copy(sm.bindMatrix);
      skinMap = sm.skeleton.bones.map((b) => jointIndex.get(b)!);
      // canonical boneInverse check
      sm.skeleton.bones.forEach((b, i) => {
        const canon = boneInv[jointIndex.get(b)!];
        const e1 = canon.elements;
        const e2 = sm.skeleton.boneInverses[i].elements;
        let d = 0;
        for (let k = 0; k < 16; k++) d = Math.max(d, Math.abs(e1[k] - e2[k]));
        if (d > 1e-3) console.warn(`Horde: skins disagree on the inverse bind matrix of "${b.name}"; using the first.`);
      });
    } else {
      // rigid mesh: attach to nearest joint / animated ancestor (or itself when it is animated)
      let a: Object3D | null = mesh;
      while (a && a !== root && !jointIndex.has(a) && !animated.has(a)) a = a.parent;
      if (!a || a === root) a = root;
      if (!jointIndex.has(a)) {
        // its world at rest acts as the bind pose
        addJoint(a, _m.copy(a.matrixWorld).invert());
      }
      rigidJoint = jointIndex.get(a)!;
      // v' = inverse(boneInv_A) * A.world_rest^-1 * mesh.world_rest * v
      _m.copy(boneInv[rigidJoint]).invert();
      _m2.copy(a.matrixWorld).invert().multiply(mesh.matrixWorld);
      vertexMatrix.multiplyMatrices(_m, _m2);
      void isUnderAnimated;
    }
    const normalMatrix = new Matrix3().getNormalMatrix(vertexMatrix);
    const skinIdx = geo.getAttribute('skinIndex');
    const skinW = geo.getAttribute('skinWeight');
    const index = geo.getIndex();
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const groups = Array.isArray(mesh.material) && geo.groups.length ? geo.groups : [{ start: 0, count: index ? index.count : pos.count, materialIndex: 0 }];

    for (const grp of groups) {
      const mat = mats[grp.materialIndex ?? 0] ?? mats[0];
      const key = materialKey(mat);
      let part = parts.get(key);
      if (!part) {
        part = { key, material: mat, pos: [], nrm: [], uv: [], col: [], joints: [], weights: [], index: [], hasUv: !!(mat as MeshStandardMaterial).map };
        parts.set(key, part);
      }
      const color = (mat as MeshStandardMaterial).color ?? new Color(1, 1, 1);
      const tw = tintWeight(mat, tintMode);
      // copy referenced vertices (remap per mesh+group)
      const remap = new Map<number, number>();
      const take = (v: number): number => {
        let o = remap.get(v);
        if (o !== undefined) return o;
        o = part!.pos.length / 3;
        remap.set(v, o);
        _v.fromBufferAttribute(pos, v).applyMatrix4(vertexMatrix);
        part!.pos.push(_v.x, _v.y, _v.z);
        _v.fromBufferAttribute(nrmAttr, v).applyMatrix3(normalMatrix).normalize();
        part!.nrm.push(_v.x, _v.y, _v.z);
        if (uvAttr) part!.uv.push(uvAttr.getX(v), uvAttr.getY(v));
        else part!.uv.push(0, 0);
        part!.col.push(color.r, color.g, color.b, tw);
        if (skinned && skinIdx && skinW) {
          const js = [skinIdx.getX(v), skinIdx.getY(v), skinIdx.getZ(v), skinIdx.getW(v)];
          const ws = [skinW.getX(v), skinW.getY(v), skinW.getZ(v), skinW.getW(v)];
          // sort by weight (desc) so the shader can early-out, normalise
          const order = [0, 1, 2, 3].sort((a, b) => ws[b] - ws[a]);
          const sum = ws.reduce((a, b) => a + b, 0) || 1;
          for (const k of order) {
            const w = ws[k] / sum;
            part!.joints.push(w > 0 ? skinMap[js[k]] ?? 0 : 0);
            part!.weights.push(w > 1e-4 ? w : 0);
          }
        } else {
          part!.joints.push(rigidJoint, 0, 0, 0);
          part!.weights.push(1, 0, 0, 0);
        }
        return o;
      };
      const end = grp.start + grp.count;
      for (let i = grp.start; i < end; i++) part.index.push(take(index ? index.getX(i) : i));
    }
  }

  // ---- rest pose: joint matrices at the loaded pose (root space) -> CPU-skinned positions
  const restJ = joints.map((j, i) => new Matrix4().multiplyMatrices(rootInv, j.matrixWorld).multiply(boneInv[i]));
  const restPos = new Map<PartBuilder, Float32Array>();
  for (const p of parts.values()) {
    const rp = new Float32Array(p.pos.length);
    for (let v = 0; v < p.pos.length / 3; v++) {
      let x = 0, y = 0, z = 0;
      for (let k = 0; k < 4; k++) {
        const w = p.weights[v * 4 + k];
        if (w <= 0) continue;
        _v.set(p.pos[v * 3], p.pos[v * 3 + 1], p.pos[v * 3 + 2]).applyMatrix4(restJ[p.joints[v * 4 + k]]);
        x += w * _v.x; y += w * _v.y; z += w * _v.z;
      }
      rp[v * 3] = x; rp[v * 3 + 1] = y; rp[v * 3 + 2] = z;
      restBox.min.min(_v.set(x, y, z));
      restBox.max.max(_v);
    }
    restPos.set(p, rp);
  }
  const nativeHeight = Math.max(restBox.max.y - restBox.min.y, 1e-6);
  const scale = options.height ? options.height / nativeHeight : 1;
  const bake = new Matrix4().makeRotationY(options.rotateY ?? 0).premultiply(new Matrix4().makeScale(scale, scale, scale));
  bake.premultiply(new Matrix4().makeTranslation(0, -restBox.min.y * scale, 0));
  const bakeRoot = bake.clone().multiply(rootInv); // world -> bake space

  // ---- bake joint matrices
  const totalRows = clips.reduce((s, c) => s + Math.max(1, Math.round(c.duration * fps)) + 1, 0);
  const width = joints.length * 3;
  const data = new Float32Array(width * totalRows * 4);
  const mixer = new AnimationMixer(root);
  const baked: BakedClip[] = [];
  const footCandidates = joints.map((j, i) => [j, i] as const).filter(([j]) => /foot|toe|ankle/i.test(j.name)).map(([, i]) => i);
  let row = 0;
  for (const clip of clips) {
    const N = Math.max(1, Math.round(clip.duration * fps));
    const action = mixer.clipAction(clip);
    action.setLoop(LoopOnce, 1);
    action.clampWhenFinished = true;
    const jointPos: number[][] = []; // per frame: joint positions in bake space (x,y,z)
    for (let i = 0; i <= N; i++) {
      const t = (i / N) * clip.duration;
      action.reset();
      action.play();
      action.time = t;
      mixer.update(0);
      root.updateMatrixWorld(true);
      const jp: number[] = [];
      for (let j = 0; j < joints.length; j++) {
        _m.multiplyMatrices(bakeRoot, joints[j].matrixWorld);
        jp.push(_m.elements[12], _m.elements[13], _m.elements[14]);
        _m.multiply(boneInv[j]);
        const e = _m.elements; // column-major
        const o = ((row + i) * width + j * 3) * 4;
        data[o] = e[0]; data[o + 1] = e[4]; data[o + 2] = e[8]; data[o + 3] = e[12];
        data[o + 4] = e[1]; data[o + 5] = e[5]; data[o + 6] = e[9]; data[o + 7] = e[13];
        data[o + 8] = e[2]; data[o + 9] = e[6]; data[o + 10] = e[10]; data[o + 11] = e[14];
      }
      jointPos.push(jp);
    }
    action.stop();
    mixer.uncacheAction(clip);
    baked.push({ name: clip.name, start: row, frames: N, duration: clip.duration, speed: estimateGroundSpeed(jointPos, footCandidates, clip.duration / N) });
    row += N + 1;
  }
  mixer.stopAllAction();
  // restore rest pose
  nodes.forEach((o, i) => {
    o.position.copy(rest[i][0]);
    o.quaternion.copy(rest[i][1]);
    o.scale.copy(rest[i][2]);
  });
  root.updateMatrixWorld(true);

  // ---- part geometries: vertices are stored in "bind space"; multiply by `bake` is already
  // folded into the joint matrices (J = bake * rootInv * world * boneInv), so positions stay as is
  const outParts: BakedPart[] = [];
  for (const p of parts.values()) {
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(new Float32Array(p.pos), 3));
    g.setAttribute('normal', new BufferAttribute(new Float32Array(p.nrm), 3));
    if (p.hasUv) g.setAttribute('uv', new BufferAttribute(new Float32Array(p.uv), 2));
    g.setAttribute('hordeColor', new BufferAttribute(new Float32Array(p.col), 4));
    g.setAttribute('hordeJoints', new BufferAttribute(new Uint16Array(p.joints), 4));
    g.setAttribute('hordeWeights', new BufferAttribute(new Float32Array(p.weights), 4));
    const nv = p.pos.length / 3;
    g.setIndex(new BufferAttribute(nv > 65535 ? new Uint32Array(p.index) : new Uint16Array(p.index), 1));
    const rp = restPos.get(p)!;
    for (let i = 0; i < rp.length; i += 3) {
      _v.set(rp[i], rp[i + 1], rp[i + 2]).applyMatrix4(bake);
      rp[i] = _v.x; rp[i + 1] = _v.y; rp[i + 2] = _v.z;
    }
    outParts.push({ geometry: g, material: p.material, name: p.material.name || p.key, restPosition: rp });
  }

  // ---- bounds over all frames (CPU-skin a vertex subset)
  let maxR2 = 0;
  let footprint = 0;
  const cy = (nativeHeight * scale) / 2;
  const rowsToCheck: number[] = [];
  for (let r = 0; r < totalRows; r += 3) rowsToCheck.push(r);
  for (const p of outParts) {
    const pos = p.geometry.getAttribute('position');
    const js = p.geometry.getAttribute('hordeJoints');
    const ws = p.geometry.getAttribute('hordeWeights');
    const stride = Math.max(1, Math.floor(pos.count / 400));
    for (let v = 0; v < pos.count; v += stride) {
      for (const r of rowsToCheck) {
        let x = 0, y = 0, z = 0;
        for (let k = 0; k < 4; k++) {
          const w = ws.getComponent(v, k);
          if (w <= 0) continue;
          const j = js.getComponent(v, k);
          const o = (r * width + j * 3) * 4;
          const px = pos.getX(v), py = pos.getY(v), pz = pos.getZ(v);
          x += w * (data[o] * px + data[o + 1] * py + data[o + 2] * pz + data[o + 3]);
          y += w * (data[o + 4] * px + data[o + 5] * py + data[o + 6] * pz + data[o + 7]);
          z += w * (data[o + 8] * px + data[o + 9] * py + data[o + 10] * pz + data[o + 11]);
        }
        maxR2 = Math.max(maxR2, x * x + (y - cy) * (y - cy) + z * z);
        if (r === 0) footprint = Math.max(footprint, Math.hypot(x, z));
      }
    }
  }
  void _q;
  void Bone;
  return {
    jointCount: joints.length,
    width,
    height: totalRows,
    data,
    clips: baked,
    parts: outParts,
    boundCenterY: cy,
    boundRadius: Math.sqrt(maxR2) * 1.02,
    characterHeight: nativeHeight * scale,
    bindHeight: nativeHeight,
    footprint,
  };
}

/**
 * Ground speed of a locomotion cycle from its planted foot: each frame the lowest foot-ish
 * joint is assumed to be in ground contact; its horizontal velocity (relative to the in-place
 * root) is the speed the character must move for the feet not to skate.
 */
function estimateGroundSpeed(jointPos: number[][], feet: number[], dt: number): number {
  const nj = jointPos[0].length / 3;
  let cands = feet;
  if (cands.length < 2) {
    // fallback: the 2 joints with the lowest average height
    const avg = Array.from({ length: nj }, (_, j) => jointPos.reduce((s, f) => s + f[j * 3 + 1], 0) / jointPos.length);
    cands = avg.map((y, j) => [y, j] as const).sort((a, b) => a[0] - b[0]).slice(0, 2).map(([, j]) => j);
  }
  const speeds: number[] = [];
  let minY = Infinity;
  for (const f of jointPos) for (const j of cands) minY = Math.min(minY, f[j * 3 + 1]);
  for (let i = 0; i + 1 < jointPos.length; i++) {
    let low = -1;
    let ly = Infinity;
    for (const j of cands) {
      const y = jointPos[i][j * 3 + 1];
      if (y < ly) { ly = y; low = j; }
    }
    if (low < 0) continue;
    const a = jointPos[i], b = jointPos[i + 1];
    if (b[low * 3 + 1] - minY > 0.08 * Math.max(1e-3, Math.abs(minY) + 1)) continue;
    const dx = b[low * 3] - a[low * 3];
    const dz = b[low * 3 + 2] - a[low * 3 + 2];
    speeds.push(Math.hypot(dx, dz) / dt);
  }
  if (speeds.length < 3) return 0;
  speeds.sort((a, b) => a - b);
  return speeds[Math.floor(speeds.length / 2)];
}

/** Precision of a half-float bone texture vs float32, in model units (largest vertex error). */
export function halfFloatError(data: Float32Array, radius: number): number {
  const f16 = (x: number) => {
    // round to 11 significant bits
    if (x === 0 || !isFinite(x)) return x;
    const e = Math.floor(Math.log2(Math.abs(x)));
    const q = Math.pow(2, e - 10);
    return Math.round(x / q) * q;
  };
  let err = 0;
  for (let i = 0; i < data.length; i += 4) {
    const rot = Math.max(Math.abs(f16(data[i]) - data[i]), Math.abs(f16(data[i + 1]) - data[i + 1]), Math.abs(f16(data[i + 2]) - data[i + 2]));
    err = Math.max(err, rot * radius * 3 + Math.abs(f16(data[i + 3]) - data[i + 3]));
  }
  return err;
}
