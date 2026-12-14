/**
 * Deterministic pseudo-random generators so that a given seed always produces
 * the same initial weights. This is what makes the XOR demonstration
 * reproducible instead of "lucky".
 */

export interface RandomSource {
  /** Uniform in [0, 1). */
  next: () => number;
  /** Uniform in [min, max). */
  uniform: (min: number, max: number) => number;
  /** Normal distribution with given mean and standard deviation. */
  gaussian: (mean: number, std: number) => number;
  /** Integer in [0, n). */
  int: (n: number) => number;
  readonly seed: number;
}

/** mulberry32 — small, fast, well distributed 32-bit PRNG. */
export const createRandom = (seed: number): RandomSource => {
  let state = (seed >>> 0) || 1;
  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const uniform = (min: number, max: number): number => min + next() * (max - min);

  // Box-Muller transform; the second value of each pair is discarded for simplicity.
  const gaussian = (mean: number, std: number): number => {
    const u1 = Math.max(next(), Number.EPSILON);
    const u2 = next();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return mean + std * z;
  };

  return { next, uniform, gaussian, int: (n) => Math.floor(next() * n), seed };
};

/** String → stable numeric seed (FNV-1a). */
export const hashSeed = (text: string): number => {
  let hash = 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
};
