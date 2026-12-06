/**
 * Low-precision astronomy (good to ~1 degree, which is all a renderer needs) and a CPU version of
 * the atmosphere transmittance so the DirectionalLight colour exactly matches the GPU sky.
 */
import { Matrix3, Vector3 } from 'three';

const DEG = Math.PI / 180;
const OBLIQUITY = 23.44 * DEG;

export interface AstroState {
  sunDir: Vector3;
  moonDir: Vector3;
  /** celestial (equatorial) -> world rotation, for the star field */
  celestialToWorld: Matrix3;
  /** 0 = new, 0.5 = full */
  moonPhase: number;
  /** Lambert-sphere illuminated fraction factor, 0..1 */
  moonIllum: number;
}

export function createAstroState(): AstroState {
  return { sunDir: new Vector3(0, 1, 0), moonDir: new Vector3(0, -1, 0), celestialToWorld: new Matrix3(), moonPhase: 0.5, moonIllum: 1 };
}

/**
 * @param hours local solar time
 * @param latitude degrees
 * @param dayOfYear 1..365
 * @param moonPhase 0..1 (0 new, 0.5 full)
 * @param northOffset degrees, rotates the whole sky around +Y (scene "north" = -Z when 0)
 */
export function computeAstro(out: AstroState, hours: number, latitude: number, dayOfYear: number, moonPhase: number, northOffset: number): void {
  const phi = latitude * DEG;
  const lambdaSun = (2 * Math.PI * (dayOfYear - 80)) / 365.25;
  const sunRa = Math.atan2(Math.cos(OBLIQUITY) * Math.sin(lambdaSun), Math.cos(lambdaSun));
  const hSun = (hours - 12) * 15 * DEG;
  const lst = hSun + sunRa;
  const cl = Math.cos(lst), sl = Math.sin(lst), cp = Math.cos(phi), sp = Math.sin(phi);
  const co = Math.cos(northOffset * DEG), so = Math.sin(northOffset * DEG);
  // rows of celestial->local(east, up, -north), then rotated around Y by northOffset
  const r0 = [-sl, cl, 0];
  const r1 = [cp * cl, cp * sl, sp];
  const r2 = [sp * cl, sp * sl, -cp];
  // world.x = co*r0 + so*r2 ; world.y = r1 ; world.z = -so*r0 + co*r2
  const x = [co * r0[0] + so * r2[0], co * r0[1] + so * r2[1], co * r0[2] + so * r2[2]];
  const z = [-so * r0[0] + co * r2[0], -so * r0[1] + co * r2[1], -so * r0[2] + co * r2[2]];
  out.celestialToWorld.set(x[0], x[1], x[2], r1[0], r1[1], r1[2], z[0], z[1], z[2]);

  const toWorld = (lambda: number, target: Vector3) => {
    // ecliptic longitude -> equatorial unit vector (latitude on the ecliptic ignored)
    target.set(Math.cos(lambda), Math.cos(OBLIQUITY) * Math.sin(lambda), Math.sin(OBLIQUITY) * Math.sin(lambda));
    target.applyMatrix3(out.celestialToWorld).normalize();
  };
  toWorld(lambdaSun, out.sunDir);
  out.moonPhase = ((moonPhase % 1) + 1) % 1;
  toWorld(lambdaSun + out.moonPhase * 2 * Math.PI, out.moonDir);
  // phase angle (sun-moon-earth) = pi - elongation; Lambert sphere phase law
  const elong = out.moonPhase * 2 * Math.PI;
  const alpha = Math.abs(Math.PI - (elong % (2 * Math.PI)));
  out.moonIllum = Math.max(0, (Math.sin(alpha) + (Math.PI - alpha) * Math.cos(alpha)) / Math.PI);
}

/** Approximate lunar phase (0 new .. 0.5 full) for a JS date. */
export function moonPhaseForDate(date: Date): number {
  const ref = Date.UTC(2000, 0, 6, 18, 14);
  const days = (date.getTime() - ref) / 86400000;
  return (((days / 29.530588) % 1) + 1) % 1;
}

export interface AtmosphereParams {
  rayleigh: [number, number, number];
  mieScattering: number;
  mieExtinction: number;
  mieScaleHeight: number;
  ozone: [number, number, number];
}

const RG = 6360, RT = 6460;

/** Transmittance from altitude (km) towards a direction with cosine mu to the top of the atmosphere. */
export function cpuTransmittance(p: AtmosphereParams, altKm: number, mu: number, out: [number, number, number]): [number, number, number] {
  const r = RG + Math.max(altKm, 0.001);
  // ground hit -> 0
  const b = r * mu;
  const disc = b * b - (r * r - RG * RG);
  if (mu < 0 && disc > 0) { out[0] = out[1] = out[2] = 0; return out; }
  const tTop = -b + Math.sqrt(b * b - (r * r - RT * RT));
  const N = 48;
  let odR = 0, odM = 0, odO = 0;
  for (let i = 0; i < N; i++) {
    const t = ((i + 0.5) / N) * tTop;
    const h = Math.sqrt(r * r + t * t + 2 * r * t * mu) - RG;
    const dt = tTop / N;
    odR += Math.exp(-h / 8) * dt;
    odM += Math.exp(-h / p.mieScaleHeight) * dt;
    odO += Math.max(0, 1 - Math.abs(h - 25) / 15) * dt;
  }
  for (let c = 0; c < 3; c++) out[c] = Math.exp(-(p.rayleigh[c] * odR + p.mieExtinction * odM + p.ozone[c] * odO));
  return out;
}
