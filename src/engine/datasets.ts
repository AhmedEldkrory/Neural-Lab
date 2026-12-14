import type { ActivationName, TrainingSample } from './types';

export interface Dataset {
  id: string;
  name: string;
  description: string;
  inputs: number;
  outputs: number;
  /** Activation that the output layer should use for this task. */
  outputActivation: ActivationName;
  samples: TrainingSample[];
  /** Human readable table header. */
  headers: string[];
}

const logic = (
  id: string,
  name: string,
  description: string,
  table: Array<[number, number, number]>,
): Dataset => ({
  id,
  name,
  description,
  inputs: 2,
  outputs: 1,
  outputActivation: 'sigmoid',
  headers: ['A', 'B', 'Expected'],
  samples: table.map(([a, b, y]) => ({ label: `${a},${b}`, inputs: [a, b], target: [y] })),
});

export const XOR_DATASET: Dataset = logic('xor', 'XOR', 'Exclusive-or: classic non-linearly-separable problem.', [
  [0, 0, 0],
  [0, 1, 1],
  [1, 0, 1],
  [1, 1, 0],
]);

export const AND_DATASET: Dataset = logic('and', 'AND', 'Linearly separable — a single layer is enough.', [
  [0, 0, 0],
  [0, 1, 0],
  [1, 0, 0],
  [1, 1, 1],
]);

export const OR_DATASET: Dataset = logic('or', 'OR', 'Linearly separable.', [
  [0, 0, 0],
  [0, 1, 1],
  [1, 0, 1],
  [1, 1, 1],
]);

export const NAND_DATASET: Dataset = logic('nand', 'NAND', 'The universal gate.', [
  [0, 0, 1],
  [0, 1, 1],
  [1, 0, 1],
  [1, 1, 0],
]);

export const NOT_DATASET: Dataset = {
  id: 'not',
  name: 'NOT',
  description: 'One input, inverted output.',
  inputs: 1,
  outputs: 1,
  outputActivation: 'sigmoid',
  headers: ['A', 'Expected'],
  samples: [
    { label: '0', inputs: [0], target: [1] },
    { label: '1', inputs: [1], target: [0] },
  ],
};

export const PARITY3_DATASET: Dataset = {
  id: 'parity3',
  name: '3-bit parity',
  description: 'Outputs 1 when an odd number of inputs are 1. Needs two hidden layers or a wide hidden layer.',
  inputs: 3,
  outputs: 1,
  outputActivation: 'sigmoid',
  headers: ['A', 'B', 'C', 'Expected'],
  samples: [
    [0, 0, 0, 0],
    [0, 0, 1, 1],
    [0, 1, 0, 1],
    [0, 1, 1, 0],
    [1, 0, 0, 1],
    [1, 0, 1, 0],
    [1, 1, 0, 0],
    [1, 1, 1, 1],
  ].map(([a, b, c, y]) => ({ label: `${a}${b}${c}`, inputs: [a, b, c], target: [y] })),
};

export const REGRESSION_DATASET: Dataset = {
  id: 'regression',
  name: 'Linear regression',
  description: 'Learn y = 0.6·x + 0.2 with a linear output neuron — a continuous, non-classification task.',
  inputs: 1,
  outputs: 1,
  outputActivation: 'linear',
  headers: ['x', 'y (expected)'],
  samples: [-1, -0.6, -0.2, 0.2, 0.6, 1].map((x) => ({
    label: `x=${x}`,
    inputs: [x],
    target: [Number((0.6 * x + 0.2).toFixed(4))],
  })),
};

export const DATASETS: Dataset[] = [
  XOR_DATASET,
  AND_DATASET,
  OR_DATASET,
  NAND_DATASET,
  NOT_DATASET,
  PARITY3_DATASET,
  REGRESSION_DATASET,
];

export const getDataset = (id: string): Dataset =>
  DATASETS.find((d) => d.id === id) ?? XOR_DATASET;

/** Clone samples so training never mutates the preset definition. */
export const cloneSamples = (samples: TrainingSample[]): TrainingSample[] =>
  samples.map((s) => ({ label: s.label, inputs: [...s.inputs], target: [...s.target] }));
