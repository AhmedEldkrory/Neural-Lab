import { Color } from 'three';
import type { NeuronState } from '../engine';

/**
 * Shared palette for the 3D workspace, the charts and any inline colour the DOM
 * needs. Tailwind cannot consume this object (it reads CSS variables from
 * src/index.css instead), so tests/theme.test.ts compares the two lists and fails
 * the moment a hue is changed in one place only.
 *
 * Identity: Warm Graphite × Burnt Orange × Muted Gold × Sage Green × Warm Ivory.
 * Role of each hue:
 *   sage   → positive weights, success, input neurons (the source of signal)
 *   ember  → negative weights, the interface accent, output neurons (the decision)
 *   gold   → hidden-layer activity, pending/"wiring" state, warnings
 *   ivory  → text, selection, hot particles (the brightest thing on screen)
 *   brick  → errors and destructive actions, nothing else
 */
export const PALETTE = {
  positive: '#83A69B',
  positiveDeep: '#455C55',
  negative: '#D9824B',
  negativeDeep: '#7A4426',

  /** Unlit neuron body — a neuron at rest should read as machined, not as black. */
  neuronIdle: '#2C332E',
  /** Hidden-layer ramp ends in muted gold; `neuronHot` is the fully-fired tip. */
  neuronActive: '#D6B85A',
  neuronHot: '#F2E8D2',
  /** Output neurons ramp to burnt orange, input neurons to sage. */
  output: '#D9824B',
  outputDeep: '#3A2A22',
  input: '#83A69B',
  inputDeep: '#324039',
  /** The selected neuron / connection: the only pure-ivory highlight in the scene. */
  selected: '#EDE6D6',
  /** A neuron waiting for the other end of a new wire. */
  connectSource: '#D6B85A',

  /** Rim band that gives every neuron the same machined silhouette. */
  rim: '#5A6359',
  background: '#141815',
  grid: '#242B26',
  gridSection: '#3D463F',

  /* Lighting rig — the three lights are what every material in the scene actually
     reflects, so they live with the palette instead of inside the JSX. Cool sage-white
     from above, warm shadow-brown from below, an ivory key at 45°. */
  lightSky: '#BFCBC3',
  lightGround: '#221B15',
  keyLight: '#F2E8D2',
  /** CSS "R G B" triplet for the DOM vignette that sits on top of the canvas. */
  vignette: '12 15 13',

  /* Mirrored DOM tokens: SVG (charts, plots) cannot read Tailwind classes or CSS
     variables at build time, so it takes the same values from here. */
  text: '#D9D3C5',
  dim: '#AFADA0',
  muted: '#92978F',
} as const;

/**
 * Sequential scale for heat maps (decision surface). Monotone luminance so the
 * picture never lies about the numbers: dark graphite ≈ 0, bright ivory ≈ 1.
 */
const HEAT_STOPS = ['#191E1B', '#3E5850', '#83A69B', '#D6B85A', '#F2E8D2'] as const;

const scratch = new Color();
const from = new Color();
const to = new Color();

export const mix = (a: string, b: string, t: number): string => {
  from.set(a);
  to.set(b);
  scratch.copy(from).lerp(to, Math.min(1, Math.max(0, t)));
  return `#${scratch.getHexString()}`;
};

/** Colour of a connection by weight sign, brightness by magnitude. */
export const weightColor = (weight: number): string => {
  const magnitude = Math.min(1, Math.abs(weight) / 4);
  return weight >= 0
    ? mix(PALETTE.positiveDeep, PALETTE.positive, 0.3 + magnitude * 0.7)
    : mix(PALETTE.negativeDeep, PALETTE.negative, 0.3 + magnitude * 0.7);
};

/** RGB bytes along {@link HEAT_STOPS}; `t` is a normalised 0..1 value. */
export const heatColor = (t: number): [number, number, number] => {
  const clamped = Math.min(1, Math.max(0, t));
  const position = clamped * (HEAT_STOPS.length - 1);
  const index = Math.min(HEAT_STOPS.length - 2, Math.floor(position));
  from.set(HEAT_STOPS[index]);
  to.set(HEAT_STOPS[index + 1]);
  scratch.copy(from).lerp(to, position - index);
  const hex = scratch.getHex();
  return [(hex >> 16) & 255, (hex >> 8) & 255, hex & 255];
};

/** Distinct in-palette line colours for multi-series charts, in priority order. */
export const SERIES = [
  '#D9824B', // ember
  '#83A69B', // sage
  '#D6B85A', // gold
  '#D9D3C5', // ivory
  '#C4564A', // brick
  '#6E8C82', // slate sage
  '#A98F3C', // olive
  '#92978F', // muted grey
] as const;

/** Normalise an activation into 0..1 using the activation function range. */
export const normalizedActivation = (state: NeuronState | undefined): number => {
  if (!state) return 0;
  if (state.kind === 'input') return Math.min(1, Math.max(0, state.activation));
  switch (state.activationName) {
    case 'sigmoid':
      return Math.min(1, Math.max(0, state.activation));
    case 'tanh':
      return (Math.min(1, Math.max(-1, state.activation)) + 1) / 2;
    case 'relu':
      return Math.min(1, state.activation / 4);
    case 'leakyRelu':
      return Math.min(1, Math.max(0, (state.activation + 1) / 5));
    case 'step':
      return Math.min(1, Math.max(0, state.activation));
    case 'linear':
    default:
      return (Math.tanh(state.activation) + 1) / 2;
  }
};

/**
 * Neuron body colour at a given activation. Each layer kind owns one hue family
 * so the eye can tell source / processing / decision without reading a label.
 */
export const neuronColor = (value: number, kind: 'input' | 'hidden' | 'output'): string => {
  if (kind === 'input') return mix(PALETTE.inputDeep, PALETTE.input, 0.2 + value * 0.8);
  if (kind === 'output') return mix(PALETTE.outputDeep, PALETTE.output, 0.22 + value * 0.78);
  return mix(PALETTE.neuronIdle, PALETTE.neuronActive, 0.12 + value * 0.88);
};

export const formatNumber = (value: number, digits = 3): string => {
  if (!Number.isFinite(value)) return '—';
  if (Math.abs(value) >= 1e5 || (Math.abs(value) < 1e-4 && value !== 0)) return value.toExponential(2);
  return value.toFixed(digits);
};

export const formatPercent = (value: number): string => `${(value * 100).toFixed(1)}%`;
