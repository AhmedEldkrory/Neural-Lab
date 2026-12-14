import { buildLayeredSpec } from './builder';
import { XOR_DATASET } from './datasets';
import type { InitStrategy, NetworkSpec, TrainingConfig } from './types';

export interface NetworkPreset {
  id: string;
  name: string;
  description: string;
  layerSizes: number[];
  hiddenActivation: TrainingConfigHiddenActivation;
  build: () => NetworkSpec;
}

type TrainingConfigHiddenActivation = 'sigmoid' | 'tanh' | 'relu' | 'leakyRelu';

const preset = (
  id: string,
  name: string,
  description: string,
  layerSizes: number[],
  activation: TrainingConfigHiddenActivation,
): NetworkPreset => ({
  id,
  name,
  description,
  layerSizes,
  hiddenActivation: activation,
  build: () => buildLayeredSpec(name, layerSizes, activation),
});

export const PRESETS: NetworkPreset[] = [
  preset('xor-minimal', 'XOR minimal (2-2-1)', 'The textbook solution: two hidden neurons are enough for XOR.', [2, 2, 1], 'sigmoid'),
  preset('xor-comfort', 'XOR comfortable (2-4-1)', 'A wider hidden layer converges faster and more reliably.', [2, 4, 1], 'sigmoid'),
  preset('xor-tanh', 'XOR with Tanh (2-3-1)', 'Zero-centred activations speed up gradient flow.', [2, 3, 1], 'tanh'),
  preset('xor-deep', 'XOR deep (2-3-3-1)', 'Two hidden layers — watch gradients travel further back.', [2, 3, 3, 1], 'tanh'),
  preset('single-layer', 'Single-layer perceptron (2-1)', 'No hidden layer. Provably cannot learn XOR — try it!', [2, 1], 'sigmoid'),
  preset('wide', 'Wide net (3-8-2)', 'A larger sandbox for manual wiring experiments.', [3, 8, 2], 'relu'),
];

export const getPreset = (id: string): NetworkPreset =>
  PRESETS.find((p) => p.id === id) ?? PRESETS[0];

/**
 * The mandatory XOR challenge configuration.
 *
 * A 2-2-1 sigmoid network has genuine symmetric local minima, so a single random
 * initialisation solves XOR only ~75% of the time. Rather than hiding that, the
 * session re-initialises when the loss stagnates (standard practice) and only
 * reports success by inspecting the real outputs of the trained model.
 * Verified by tests/xor.test.ts, which trains from scratch on every run.
 */
export const XOR_CONFIG = {
  datasetId: XOR_DATASET.id,
  layerSizes: [2, 2, 1] as number[],
  activation: 'sigmoid' as const,
  initStrategy: 'gaussian' as InitStrategy,
  /** σ of the initial weight distribution — keeps sigmoid out of saturation. */
  initScale: 1.2,
  seed: 20261102,
  training: {
    learningRate: 2,
    epochs: 1200,
    loss: 'mse',
    updateMode: 'batch',
    weightDecay: 0,
    threshold: 0.5,
    momentum: 0.9,
  } satisfies TrainingConfig,
  /** Stagnation guard used by the XOR challenge / training lab. */
  session: {
    maxAttempts: 8,
    stagnationPatience: 120,
    minImprovement: 0.01,
    stablePassesRequired: 5,
    minEpochsBeforePass: 25,
    zeroBiases: true,
    stopLoss: 0.01,
  },
};

export const buildXorSpec = (): NetworkSpec =>
  buildLayeredSpec('XOR Network (2-2-1)', XOR_CONFIG.layerSizes, XOR_CONFIG.activation);
