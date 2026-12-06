/**
 * Camera rig: chase (spring lag, speed FOV kick, shake), orbit around the car, flyover along the
 * canyon, free orbit, and a cinematic director for attract mode (trackside, low tracking, crane,
 * helicopter and arch shots, cut every few seconds).
 */
import { PerspectiveCamera, Vector3 } from 'three';
import type { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { Vehicle } from './vehicle';
import type { Track } from './track';

export type CamMode = 'chase' | 'orbit' | 'flyover' | 'free' | 'cinematic';
export const CAM_MODES: CamMode[] = ['chase', 'orbit', 'flyover', 'free'];

const v1 = new Vector3(), v2 = new Vector3(), v3 = new Vector3();

export class CameraRig {
  mode: CamMode = 'chase';
  /** Set when the view jumped (Lens history must be reset). */
  cut = false;
  /** Current look-at point (for DoF focus). */
  readonly focus = new Vector3();
  fovBase = 56;
  private yawS = 0;
  private pos = new Vector3();
  private flyS = 0;
  private shot = 0; private shotT = 0; private shotLen = 7;
  private anchor = new Vector3(); private side = 1;
  private lastCar = new Vector3();
  private t = 0;

  constructor(private camera: PerspectiveCamera, private controls: OrbitControls, private track: Track) {}

  set(mode: CamMode, car: Vehicle) {
    this.mode = mode; this.cut = true;
    this.controls.enabled = mode === 'orbit' || mode === 'free';
    this.controls.autoRotate = mode === 'orbit';
    this.controls.autoRotateSpeed = 0.8;
    const p = car.position(v1);
    if (mode === 'chase') { this.yawS = car.yaw; this.pos.copy(p).addScaledVector(car.fwd(v2), -7).setY(p.y + 2.2); }
    if (mode === 'orbit') { this.camera.position.copy(p).add(v2.set(6, 2.4, 6)); this.controls.target.copy(p).setY(p.y + 0.8); }
    if (mode === 'free') { this.controls.target.copy(p); this.camera.position.copy(p).add(v2.set(-30, 18, 30)); }
    if (mode === 'flyover') this.flyS = car.s - 120;
    if (mode === 'cinematic') { this.shot = -1; this.shotT = 1e9; }
    this.lastCar.copy(p);
  }

  update(dt: number, car: Vehicle, lookahead = 1) {
    this.t += dt;
    const cam = this.camera, p = car.position(v1);
    const speed = car.speed;
    let fov = this.fovBase;
    switch (this.mode) {
      case 'chase': {
        // yaw lags the car (more when sliding), distance and height grow a little with speed
        let dy = car.yaw - this.yawS; dy = Math.atan2(Math.sin(dy), Math.cos(dy));
        this.yawS += dy * Math.min(1, dt * (3.2 + speed * 0.02));
        const dist = 6.4 + Math.min(speed, 60) * 0.035, h = 2.05 + Math.min(speed, 60) * 0.008;
        const want = v2.set(p.x - Math.cos(this.yawS) * dist, p.y + h, p.z + Math.sin(this.yawS) * dist);
        this.pos.lerp(want, 1 - Math.exp(-dt * 9));
        const gy = car.groundY(this.pos.x, this.pos.z) + 0.6;
        if (this.pos.y < gy) this.pos.y = gy;
        cam.position.copy(this.pos);
        // shake: road buzz at speed, off-road rumble, impacts
        const sh = 0.008 * (speed / 35) ** 2 + (car.surface === 'road' ? 0 : 0.02 * Math.min(1, speed / 20)) + car.impact * 0.12;
        cam.position.x += Math.sin(this.t * 37.1) * sh; cam.position.y += Math.sin(this.t * 43.7 + 1) * sh; cam.position.z += Math.sin(this.t * 31.3 + 2) * sh;
        const f = car.fwd(v3);
        this.focus.copy(p).addScaledVector(f, 2.5 * lookahead).setY(p.y + 1.0);
        cam.lookAt(this.focus);
        this.focus.copy(p).setY(p.y + 0.7);
        // speed sensation: the lens widens through the first 150 km/h (and more under boost)
        fov += Math.pow(Math.max(0, Math.min(1, (speed - 4) / 38)), 0.8) * 15 + (car.boosting ? 6 : 0);
        break;
      }
      case 'orbit': {
        // carry the orbit with the car
        v2.subVectors(p, this.lastCar);
        cam.position.add(v2); this.controls.target.add(v2);
        this.controls.target.lerp(v3.copy(p).setY(p.y + 0.8), 1 - Math.exp(-dt * 4));
        this.focus.copy(p);
        break;
      }
      case 'flyover': {
        this.flyS += dt * 34;
        const { p: rp, out } = this.track.frame(this.flyS);
        const sway = Math.sin(this.flyS / 160) * 6;
        const want = v2.copy(rp).addScaledVector(out, sway).setY(26 + 8 * Math.sin(this.flyS / 230));
        cam.position.lerp(want, this.cut ? 1 : 1 - Math.exp(-dt * 3));
        const ahead = this.track.frame(this.flyS + 110).p;
        cam.lookAt(ahead.x, 6, ahead.z);
        this.focus.copy(ahead);
        break;
      }
      case 'free':
        this.focus.copy(this.controls.target);
        break;
      case 'cinematic':
        fov = this.cinematic(dt, car, p);
        break;
    }
    this.lastCar.copy(p);
    if (Math.abs(cam.fov - fov) > 0.01) { cam.fov += (fov - cam.fov) * Math.min(1, dt * 4); if (this.cut) cam.fov = fov; cam.updateProjectionMatrix(); }
  }

  private cinematic(dt: number, car: Vehicle, p: Vector3): number {
    const cam = this.camera;
    this.shotT += dt;
    if (this.shotT > this.shotLen) {
      this.shot = (this.shot + 1) % 6; this.shotT = 0; this.cut = true;
      this.side = this.shot % 2 ? 1 : -1;
      if (this.shot === 0 || this.shot === 3) {
        // trackside: a spot ahead of the car, the car drives past
        const { p: rp, out } = this.track.frame(car.s + 70 + car.speed * 2);
        // on the gravel shoulder: the verge beyond it is full of shrubs that would fill the lens
        const o = this.track.outSign * this.side * (5.6 + Math.random() * 1.1);
        this.anchor.copy(rp).addScaledVector(out, o);
        this.anchor.y = car.groundY(this.anchor.x, this.anchor.z) + 0.9 + Math.random() * 1.5;
        this.shotLen = 6.5;
      } else this.shotLen = 6;
    }
    const f = car.fwd(v3);
    const right = v2.set(-f.z, 0, f.x);
    let fov = 40;
    switch (this.shot) {
      case 0: case 3: // trackside long lens
        cam.position.copy(this.anchor); cam.lookAt(p.x, p.y + 0.7, p.z); fov = 30; break;
      case 1: { // low tracking from the front quarter
        cam.position.copy(p).addScaledVector(f, 7.5).addScaledVector(right, 2.6 * this.side).setY(p.y + 0.75);
        cam.lookAt(p.x - f.x * 1.5, p.y + 0.6, p.z - f.z * 1.5); fov = 46; break;
      }
      case 2: { // crane rising behind
        const k = this.shotT / this.shotLen;
        cam.position.copy(p).addScaledVector(f, -9 - k * 6).addScaledVector(right, 3).setY(p.y + 2 + k * 14);
        cam.lookAt(p.x + f.x * 8, p.y + 1, p.z + f.z * 8); fov = 50; break;
      }
      case 4: { // helicopter orbit
        const a = this.t * 0.25;
        cam.position.set(p.x + Math.cos(a) * 34, p.y + 22, p.z + Math.sin(a) * 34);
        cam.lookAt(p.x + f.x * 10, p.y, p.z + f.z * 10); fov = 42; break;
      }
      default: { // side tracking at wheel height
        cam.position.copy(p).addScaledVector(right, 6.5 * this.side).addScaledVector(f, 1).setY(p.y + 1.1);
        cam.lookAt(p.x, p.y + 0.7, p.z); fov = 38; break;
      }
    }
    const gy = car.groundY(cam.position.x, cam.position.z) + 0.4;
    if (cam.position.y < gy) cam.position.y = gy;
    this.focus.copy(p);
    return fov;
  }
}
