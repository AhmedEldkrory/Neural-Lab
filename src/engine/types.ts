/**
 * Shared type definitions for the Neural Lab engine.
 * The engine is intentionally free of any React / Three.js dependency.
 */

export type ActivationName = 'sigmoid' | 'tanh' | 'relu' | 'leakyRelu' | 'step' | 'linear';

export type LayerKind = 'input' | 'hidden' | 'output';

export type LossName = 'mse' | 'bce';

export type InitStrategy = 'gaussian' | 'xavier' | 'he' | 'uniform';

export type UpdateMode = 'batch' | 'online';

export interface NeuronSpec {
  id: string;
  layerId: string;
  /** Human readable label shown in the 3D scene and inspector. */
  label: string;
  bias: number;
  activation: ActivationName;
  /** Workspace position, purely visual, persisted with the network. */
  position: [number, number, number];
}

export interface ConnectionSpec {
  id: string;
  /** Source neuron id. */
  from: string;
  /** Target neuron id. */
  to: string;
  weight: number;
}

export interface LayerSpec {
  id: string;
  name: string;
  kind: LayerKind;
}

export interface NetworkSpec {
  name: string;
  layers: LayerSpec[];
  neurons: NeuronSpec[];
  connections: ConnectionSpec[];
}

/** A single contribution to the weighted sum of a neuron. */
export interface InputContribution {
  /** Id of the sending neuron. */
  from: string;
  fromLabel: string;
  value: number;
  weight: number;
  /** value * weight — the term added to z. */
  term: number;
}

/** Full runtime state of one neuron after a forward pass. */
export interface NeuronState {
  id: string;
  label: string;
  layerId: string;
  layerName: string;
  kind: LayerKind;
  activationName: ActivationName;
  contributions: InputContribution[];
  /** Weighted sum without bias (Σ wᵢxᵢ). */
  weightedSum: number;
  bias: number;
  /** z = Σ wᵢxᵢ + b */
  preActivation: number;
  /** a = f(z) */
  activation: number;
  /** Backpropagated error term δ (populated after `backward`). */
  delta: number;
}

export interface ForwardResult {
  /** Neuron states keyed by id, in topological evaluation order. */
  states: Record<string, NeuronState>;
  /** Activation value of every neuron, keyed by id. */
  activations: Record<string, number>;
  /** Network outputs (activations of the output layer, ordered by label). */
  outputs: number[];
  /** Activation per connection (value travelling along the wire). */
  signals: Record<string, number>;
  /** Evaluation order of neuron ids. */
  order: string[];
}

export interface GradientBundle {
  weights: Record<string, number>;
  biases: Record<string, number>;
}

export interface EpochStats {
  epoch: number;
  loss: number;
  accuracy: number;
  /** Mean absolute error over all outputs of all samples. */
  mae: number;
  /** Sum of squared weight changes applied during this epoch. */
  weightDelta: number;
  /** Wall-clock milliseconds spent in the epoch. */
  durationMs: number;
}

export interface TrainingSample {
  label?: string;
  inputs: number[];
  target: number[];
}

export interface TrainingConfig {
  learningRate: number;
  epochs: number;
  loss: LossName;
  updateMode: UpdateMode;
  /** Optional L2 regularisation coefficient. */
  weightDecay: number;
  /** Decision threshold used when reporting accuracy. */
  threshold: number;
  /**
   * Momentum coefficient (omitted/0 = plain gradient descent).
   * Helps the optimiser roll through the flat saddles that a 2-2-1 sigmoid
   * network hits while learning XOR.
   */
  momentum?: number;
}

export interface ValidationIssue {
  code:
    | 'self-connection'
    | 'duplicate'
    | 'unknown-neuron'
    | 'reverse-layer'
    | 'input-receives'
    | 'output-emits'
    | 'cycle'
    | 'same-layer'
    | 'missing-layer'
    | 'empty-layer'
    | 'no-output'
    | 'no-input';
  message: string;
}

/** Thrown for structurally invalid networks. */
export class NetworkError extends Error {
  readonly issues: ValidationIssue[];

  constructor(message: string, issues: ValidationIssue[] = []) {
    super(message);
    this.name = 'NetworkError';
    this.issues = issues;
  }
}
