import type { ActivationName } from './types';

export interface ActivationFunction {
  name: ActivationName;
  label: string;
  formula: string;
  description: string;
  /** f(z) */
  apply: (z: number) => number;
  /**
   * f'(z) expressed through the already computed output a = f(z).
   * Valid for every activation defined here (ReLU variants use the sign of a).
   * `step` is the exception: a hard limiter has no slope to express, so it
   * returns the perceptron convention f'(z) = 1 — see its entry below.
   */
  derivative: (output: number) => number;
  /** Output range, used to scale visuals. */
  range: [number, number];
}

/** Numerically stable logistic function. */
export const sigmoid = (z: number): number => {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
};

export const ACTIVATIONS: Record<ActivationName, ActivationFunction> = {
  sigmoid: {
    name: 'sigmoid',
    label: 'Sigmoid',
    formula: 'f(z) = 1 / (1 + e⁻ᶻ)',
    description:
      'Squashes any number into (0, 1). Great for probabilities, but saturates for large |z| which slows learning.',
    derivative: (output) => output * (1 - output),
    apply: sigmoid,
    range: [0, 1],
  },
  tanh: {
    name: 'tanh',
    label: 'Tanh',
    formula: 'f(z) = (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ)',
    description:
      'Zero-centred sigmoid: outputs lie in (−1, 1), which often speeds up learning in hidden layers.',
    derivative: (output) => 1 - output * output,
    apply: (z) => Math.tanh(z),
    range: [-1, 1],
  },
  relu: {
    name: 'relu',
    label: 'ReLU',
    formula: 'f(z) = max(0, z)',
    description:
      'Passes positive values unchanged and zeroes negative ones. Fast to train, but a neuron stuck below zero stops learning ("dead ReLU").',
    derivative: (output) => (output > 0 ? 1 : 0),
    apply: (z) => (z > 0 ? z : 0),
    range: [0, Number.POSITIVE_INFINITY],
  },
  leakyRelu: {
    name: 'leakyRelu',
    label: 'Leaky ReLU',
    formula: 'f(z) = z > 0 ? z : 0.01 · z',
    description:
      'A small slope (0.01) for negative inputs keeps gradients alive, avoiding dead neurons.',
    derivative: (output) => (output > 0 ? 1 : 0.01),
    apply: (z) => (z > 0 ? z : 0.01 * z),
    range: [Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY],
  },
  step: {
    name: 'step',
    label: 'Step (0 / 1)',
    formula: 'f(z) = 1 if z ≥ 0, else 0',
    description:
      'The hard binary decision: the neuron either fires or it does not, so the answer is always exactly 0 or 1 — never a probability in between. Its true slope is zero everywhere it is defined, so backpropagation uses the classic perceptron convention f′(z) = 1. That turns the update into Rosenblatt\'s rule Δw = η·(target − output)·x, which is why a step network can still learn separable tasks, and why it can oscillate instead of settling on a hard one.',
    derivative: () => 1,
    apply: (z) => (z >= 0 ? 1 : 0),
    range: [0, 1],
  },
  linear: {
    name: 'linear',
    label: 'Linear',
    formula: 'f(z) = z',
    description:
      'Identity mapping. Used for regression outputs; stacking linear layers adds no expressive power on its own.',
    derivative: () => 1,
    apply: (z) => z,
    range: [Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY],
  },
};

export const ACTIVATION_NAMES = Object.keys(ACTIVATIONS) as ActivationName[];

export const getActivation = (name: ActivationName): ActivationFunction =>
  ACTIVATIONS[name] ?? ACTIVATIONS.sigmoid;

export const activate = (name: ActivationName, z: number): number => getActivation(name).apply(z);

/**
 * Derivative of the activation with respect to z, given the computed output.
 * For ReLU at exactly z = 0 the sub-gradient 0 is used (standard convention).
 */
export const activationDerivative = (name: ActivationName, output: number): number =>
  getActivation(name).derivative(output);

/** Clamp helper reused by loss computations. */
export const clamp = (value: number, min: number, max: number): number =>
  Math.min(max, Math.max(min, value));
