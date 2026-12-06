/** Atmos settings, quality tiers and weather presets. */

export type AtmosQuality = 'low' | 'medium' | 'high' | 'ultra';

export interface QualitySettings {
  /** Clouds are ray-marched at 1/cloudDownscale resolution (per axis) and temporally upsampled. */
  cloudDownscale: number;
  cloudSteps: number;
  cloudLightSteps: number;
  /** Use the high-frequency erosion noise (detail volume). */
  cloudDetail: boolean;
  shaftSamples: number;
  rainDrops: number;
  splashes: number;
  occlusionRes: number;
  bloomLevels: number;
  envSize: number;
  /** Re-capture the environment at most every N frames (amortisation). */
  envInterval: number;
}

export const QUALITY: Record<AtmosQuality, QualitySettings> = {
  low: { cloudDownscale: 4, cloudSteps: 32, cloudLightSteps: 3, cloudDetail: false, shaftSamples: 0, rainDrops: 6000, splashes: 300, occlusionRes: 256, bloomLevels: 4, envSize: 32, envInterval: 30 },
  medium: { cloudDownscale: 4, cloudSteps: 48, cloudLightSteps: 4, cloudDetail: true, shaftSamples: 24, rainDrops: 12000, splashes: 600, occlusionRes: 512, bloomLevels: 5, envSize: 64, envInterval: 15 },
  high: { cloudDownscale: 3, cloudSteps: 64, cloudLightSteps: 5, cloudDetail: true, shaftSamples: 32, rainDrops: 20000, splashes: 1000, occlusionRes: 512, bloomLevels: 6, envSize: 128, envInterval: 8 },
  ultra: { cloudDownscale: 2, cloudSteps: 96, cloudLightSteps: 6, cloudDetail: true, shaftSamples: 48, rainDrops: 32000, splashes: 1600, occlusionRes: 1024, bloomLevels: 7, envSize: 256, envInterval: 4 },
};

/** All tweakable weather / look values. Presets are partial versions of this. */
export interface WeatherState {
  /** Hours, 0..24. */
  timeOfDay: number;
  // clouds
  cloudCoverage: number;
  cloudDensity: number;
  /** Cloud layer base altitude (m) and thickness (m). */
  cloudBase: number;
  cloudThickness: number;
  /** 0 = flat stratus, 1 = towering cumulus. */
  cloudType: number;
  /** High cirrus layer coverage, 0..1 (thin ice veil + strands above the main clouds). */
  cirrus: number;
  windSpeed: number;
  windDirection: number;
  // atmosphere
  /** Mie aerosol multiplier (1 = clear day). */
  haze: number;
  // fog
  fogDensity: number;
  fogHeight: number;
  fogFalloff: number;
  // weather
  rain: number;
  wetness: number;
  puddles: number;
  ripples: number;
  // night
  cityGlow: number;
  starBrightness: number;
  lightning: number;
}

export const DEFAULT_WEATHER: WeatherState = {
  timeOfDay: 10.5,
  cloudCoverage: 0.45,
  cloudDensity: 1,
  cloudBase: 1500,
  cloudThickness: 2200,
  cloudType: 0.6,
  cirrus: 0.3,
  windSpeed: 12,
  windDirection: 40,
  haze: 1,
  fogDensity: 0.0008,
  fogHeight: 0,
  fogFalloff: 0.06,
  rain: 0,
  wetness: 0,
  puddles: 0.6,
  ripples: 1,
  cityGlow: 0.4,
  starBrightness: 1,
  lightning: 0,
};

export type AtmosPresetName = 'clearNoon' | 'goldenHour' | 'dusk' | 'clearNight' | 'overcast' | 'rainyNight' | 'storm';

export const PRESETS: Record<AtmosPresetName, Partial<WeatherState>> = {
  clearNoon: {
    cirrus: 0.45, timeOfDay: 12.5, cloudCoverage: 0.32, cloudDensity: 1, cloudType: 0.7, cloudBase: 1500, cloudThickness: 2200,
    haze: 1, fogDensity: 0.0005, fogFalloff: 0.05, rain: 0, wetness: 0, lightning: 0, windSpeed: 10,
  },
  goldenHour: {
    cirrus: 0.5, timeOfDay: 18.6, cloudCoverage: 0.42, cloudDensity: 0.9, cloudType: 0.55, cloudBase: 1800, cloudThickness: 2000,
    haze: 1.4, fogDensity: 0.0012, fogFalloff: 0.05, rain: 0, wetness: 0, lightning: 0, windSpeed: 8,
  },
  dusk: {
    cirrus: 0.55, timeOfDay: 19.55, cloudCoverage: 0.38, cloudDensity: 0.8, cloudType: 0.4, cloudBase: 2200, cloudThickness: 1800,
    haze: 1.3, fogDensity: 0.0012, rain: 0, wetness: 0, lightning: 0,
  },
  clearNight: {
    cirrus: 0.25, timeOfDay: 23.0, cloudCoverage: 0.2, cloudDensity: 0.8, cloudType: 0.5, haze: 1, fogDensity: 0.0008,
    rain: 0, wetness: 0, lightning: 0, cityGlow: 0.35, starBrightness: 1,
  },
  overcast: {
    cirrus: 0, timeOfDay: 13.0, cloudCoverage: 0.88, cloudDensity: 1.6, cloudType: 0.25, cloudBase: 900, cloudThickness: 2200,
    haze: 2.5, fogDensity: 0.002, fogFalloff: 0.04, rain: 0, wetness: 0.25, lightning: 0, windSpeed: 14,
  },
  rainyNight: {
    cirrus: 0, timeOfDay: 22.5, cloudCoverage: 0.85, cloudDensity: 1.5, cloudType: 0.3, cloudBase: 800, cloudThickness: 2500,
    haze: 3, fogDensity: 0.0035, fogFalloff: 0.05, rain: 0.55, wetness: 0.9, puddles: 0.65, ripples: 1,
    cityGlow: 0.45, lightning: 0, windSpeed: 9,
  },
  storm: {
    cirrus: 0, timeOfDay: 17.2, cloudCoverage: 0.97, cloudDensity: 2.2, cloudType: 0.85, cloudBase: 700, cloudThickness: 3800,
    haze: 3.5, fogDensity: 0.003, fogFalloff: 0.035, rain: 1, wetness: 1, puddles: 0.85, ripples: 1, lightning: 1,
    windSpeed: 22, cityGlow: 0.7,
  },
};

export function lerpWeather(out: WeatherState, a: WeatherState, b: Partial<WeatherState>, t: number): void {
  for (const k of Object.keys(a) as Array<keyof WeatherState>) {
    const bv = b[k];
    if (bv === undefined) { out[k] = a[k]; continue; }
    if (k === 'timeOfDay') {
      // shortest way around the clock
      let d = bv - a[k];
      if (d > 12) d -= 24;
      if (d < -12) d += 24;
      out[k] = (a[k] + d * t + 24) % 24;
    } else if (k === 'windDirection') {
      let d = bv - a[k];
      if (d > 180) d -= 360;
      if (d < -180) d += 360;
      out[k] = a[k] + d * t;
    } else {
      out[k] = a[k] + (bv - a[k]) * t;
    }
  }
}
