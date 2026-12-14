/**
 * Shared clock for the "signal wave" animation.
 *
 * A forward pass is not a single visual state: signals should be seen leaving the
 * input layer, then the hidden layers, then the output. This module keeps the
 * start time of the last pulse so every mesh can compute its own arrival delay.
 */

export const pulseState = {
  /** Timestamp (s) of the last manual forward pass. */
  t0: -10,
  /** Store token of the pulse that was last rendered. */
  token: -1,
  /** Duration of one full left→right sweep. */
  period: 1.15,
  /** While training the sweep repeats continuously. */
  running: false,
  /** Number of layers, used to spread the arrival times. */
  layers: 1,
};

/** Seconds since the current sweep started. */
export const elapsed = (): number => {
  const now = performance.now() / 1000;
  if (pulseState.running) return now % pulseState.period;
  return now - pulseState.t0;
};

/** True while a manual pulse is still visible (training always counts as active). */
export const pulseActive = (): boolean =>
  pulseState.running || elapsed() < pulseState.period * 1.5;

/** Arrival time of a signal at a given layer (0 = input layer). */
export const layerArrival = (layerIndex: number): number => {
  const layers = Math.max(1, pulseState.layers);
  const slot = pulseState.period / (layers + 1);
  return slot * (layerIndex + 0.5);
};

/** 0..1 progress of a particle travelling out of `layerIndex` at the current time. */
export const connectionProgress = (layerIndex: number): number => {
  const layers = Math.max(1, pulseState.layers);
  const slot = pulseState.period / (layers + 1);
  const local = elapsed() - slot * (layerIndex + 0.5);
  if (local < 0) return -1;
  return Math.min(1.2, local / slot);
};

/** Short "bump" 0..1 used to scale/glow a neuron when the wave reaches it. */
export const neuronPulse = (layerIndex: number): number => {
  const arrival = layerArrival(layerIndex);
  const distance = Math.abs(elapsed() - arrival);
  const width = 0.18;
  if (distance > width) return 0;
  return 1 - distance / width;
};
