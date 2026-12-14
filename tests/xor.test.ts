import { describe, expect, it } from 'vitest';
import {
  NeuralNetwork,
  TrainingSession,
  XOR_CONFIG,
  XOR_DATASET,
  builder,
  buildXorSpec,
  cloneSamples,
  createSession,
  type TrainingSessionOptions,
} from '../src/engine';
import type { NetworkSpec, TrainingSample } from '../src/engine/types';

const XOR_SAMPLES = cloneSamples(XOR_DATASET.samples);

const BASE_OPTIONS: TrainingSessionOptions = {
  learningRate: XOR_CONFIG.training.learningRate,
  epochs: XOR_CONFIG.training.epochs,
  loss: XOR_CONFIG.training.loss,
  updateMode: XOR_CONFIG.training.updateMode,
  weightDecay: XOR_CONFIG.training.weightDecay,
  threshold: XOR_CONFIG.training.threshold,
  momentum: XOR_CONFIG.training.momentum,
  initScale: XOR_CONFIG.initScale,
  strategy: XOR_CONFIG.initStrategy,
  seed: XOR_CONFIG.seed,
  ...XOR_CONFIG.session,
};

const xorSession = (
  spec: NetworkSpec,
  overrides: Partial<TrainingSessionOptions> = {},
  samples: TrainingSample[] = XOR_SAMPLES,
): TrainingSession => createSession(new NeuralNetwork(spec), samples, { ...BASE_OPTIONS, ...overrides });

describe('XOR challenge — the academic core requirement', () => {
  it('uses exactly the four XOR combinations', () => {
    expect(XOR_SAMPLES.map((s) => s.inputs.join(','))).toEqual(['0,0', '0,1', '1,0', '1,1']);
    expect(XOR_SAMPLES.map((s) => s.target[0])).toEqual([0, 1, 1, 0]);
  });

  it('ships the mandatory architecture: 2 inputs, 2 hidden neurons, 1 sigmoid output', () => {
    const spec = buildXorSpec();
    expect(spec.layers.map((l) => l.kind)).toEqual(['input', 'hidden', 'output']);
    expect(builder.layerNeurons(spec, 'input')).toHaveLength(2);
    expect(builder.layerNeurons(spec, 'hidden-1')).toHaveLength(2);
    expect(builder.layerNeurons(spec, 'output')).toHaveLength(1);
    expect(spec.neurons.every((n) => n.activation === 'sigmoid')).toBe(true);
    expect(new NeuralNetwork(spec).isFullyConnected()).toBe(true);
  });

  it('trains the default configuration until all four cases pass', () => {
    const session = xorSession(buildXorSpec());
    session.run();

    expect(session.isConverged, 'the session must report a real convergence').toBe(true);
    expect(session.network.evaluate(XOR_SAMPLES, 'mse', 0.5).accuracy).toBe(1);
    expect(session.history[session.history.length - 1].loss).toBeLessThan(0.01);

    const rows = session.network.test(XOR_SAMPLES, XOR_CONFIG.training.threshold);
    expect(rows).toHaveLength(4);
    rows.forEach((row) => {
      expect(row.correct).toBe(true);
      // Predictions must sit clearly on the right side of the threshold, not "luckily rounded".
      const value = row.outputs[0];
      if (row.expectedClass === 1) expect(value).toBeGreaterThan(0.8);
      else expect(value).toBeLessThan(0.2);
    });
  });

  it('solves XOR for every seed once the stagnation restart guard is enabled', () => {
    const attempts = 50;
    let solved = 0;
    const failedSeeds: number[] = [];
    for (let seed = 1; seed <= attempts; seed += 1) {
      const session = xorSession(buildXorSpec(), { seed: seed * 977 });
      session.run();
      if (session.isConverged) solved += 1;
      else failedSeeds.push(seed);
    }
    const rate = solved / attempts;
    // eslint-disable-next-line no-console
    console.log(`XOR solve rate with restart guard: ${solved}/${attempts} (${(rate * 100).toFixed(0)}%)`);
    if (rate < 1) {
      // eslint-disable-next-line no-console
      console.log('Seeds still failing:', failedSeeds.join(', '));
    }
    expect(rate).toBe(1);
  });

  it('without restarts the raw single-init rate is honestly below 100%', () => {
    // Documents why the guard exists: a 2-2-1 sigmoid net has symmetric local minima.
    let solved = 0;
    for (let seed = 1; seed <= 40; seed += 1) {
      const session = xorSession(buildXorSpec(), { seed: seed * 977, maxAttempts: 1, epochs: 2000 });
      session.run();
      if (session.isConverged) solved += 1;
    }
    expect(solved).toBeGreaterThan(0);
    expect(solved).toBeLessThan(40);
  });

  it('is deterministic: the same seed reproduces the same weights and result', () => {
    const a = xorSession(buildXorSpec(), { epochs: 400 });
    const b = xorSession(buildXorSpec(), { epochs: 400 });
    a.run();
    b.run();
    expect(a.network.toSpec()).toEqual(b.network.toSpec());
    expect(a.isConverged).toBe(b.isConverged);
  });

  it('records a strictly informative loss history', () => {
    const session = xorSession(buildXorSpec());
    session.run();
    const losses = session.history.map((h) => h.loss);
    expect(losses.length).toBeGreaterThan(20);
    expect(Math.min(...losses)).toBeLessThan(losses[0] * 0.1);
    const accuracies = session.history.map((h) => h.accuracy);
    expect(Math.max(...accuracies)).toBe(1);
  });

  it('BCE loss also solves XOR with sigmoid outputs', () => {
    const session = xorSession(buildXorSpec(), { loss: 'bce', learningRate: 3, epochs: 2000 });
    session.run();
    expect(session.isConverged).toBe(true);
    expect(session.network.test(XOR_SAMPLES, 0.5).every((r) => r.correct)).toBe(true);
  });

  it('a configurable decision threshold really changes the verdict', () => {
    const loose = xorSession(buildXorSpec(), { threshold: 0.45, epochs: 700 });
    loose.run();
    const strict = xorSession(buildXorSpec(), { threshold: 0.02, epochs: 700 });
    strict.run();
    // With a 0.02 threshold the "0" class must be predicted below 0.02 — far harder.
    expect(strict.network.test(XOR_SAMPLES, 0.02).filter((r) => r.correct).length).toBeLessThanOrEqual(
      loose.network.test(XOR_SAMPLES, 0.45).filter((r) => r.correct).length,
    );
    expect(loose.isConverged).toBe(true);
  });

  it('never reports success on an untrained network', () => {
    const net = new NeuralNetwork(buildXorSpec());
    net.initializeWeights({
      seed: XOR_CONFIG.seed,
      strategy: XOR_CONFIG.initStrategy,
      scale: XOR_CONFIG.initScale,
      zeroBiases: true,
    });
    expect(net.test(XOR_SAMPLES, 0.5).every((r) => r.correct)).toBe(false);
    expect(net.evaluate(XOR_SAMPLES, 'mse', 0.5).accuracy).toBeLessThan(1);
    const session = new TrainingSession(net, XOR_SAMPLES, { ...BASE_OPTIONS, epochs: 1 });
    expect(session.isConverged).toBe(false);
  });

  it('weights and biases actually move during training', () => {
    const session = xorSession(buildXorSpec(), { epochs: 400 });
    const before = session.network.toSpec();
    session.run();
    const after = session.network.toSpec();
    const changed = after.connections.filter(
      (c) => Math.abs(c.weight - before.connections.find((b) => b.id === c.id)!.weight) > 1e-3,
    );
    expect(changed.length).toBeGreaterThan(0);
    const biasChanged = after.neurons
      .filter((n) => n.layerId !== 'input')
      .some((n) => Math.abs(n.bias - before.neurons.find((b) => b.id === n.id)!.bias) > 1e-3);
    expect(biasChanged).toBe(true);
    expect(after.connections.some((c) => Math.abs(c.weight) > 1)).toBe(true);
  });

  it('the session exposes a real forward pass for the animation on every step', () => {
    const session = xorSession(buildXorSpec());
    const outcome = session.step();
    expect(outcome.demo.inputs).toHaveLength(2);
    expect(outcome.demo.outputs).toHaveLength(1);
    expect(outcome.demo.outputs[0]).toBeGreaterThan(0);
    expect(outcome.demo.outputs[0]).toBeLessThan(1);
    expect(outcome.spec.connections).toHaveLength(session.network.connectionCount);
  });

  it('a single-layer perceptron reports FAIL instead of pretending', () => {
    const spec = builder.buildLayeredSpec('perceptron', [2, 1], 'sigmoid');
    const session = xorSession(spec, { maxAttempts: 4, epochs: 800 });
    session.run();
    expect(session.isConverged).toBe(false);
    expect(session.network.test(XOR_SAMPLES, 0.5).every((r) => r.correct)).toBe(false);
  });

  it('a wider hidden layer solves XOR too', () => {
    for (const size of [3, 4, 6]) {
      const session = xorSession(builder.buildLayeredSpec(`wide-${size}`, [2, size, 1], 'sigmoid'), {
        seed: 4242 + size,
      });
      session.run();
      expect(session.isConverged, `${size} hidden neurons`).toBe(true);
    }
  });

  it('generalises to unseen inputs near the learned corners', () => {
    const session = xorSession(buildXorSpec());
    session.run();
    const predict = (a: number, b: number): number => session.network.predict([a, b])[0];
    expect(predict(0.05, 0.95)).toBeGreaterThan(predict(0.05, 0.05));
    expect(predict(0.95, 0.95)).toBeLessThan(predict(0.95, 0.05));
  });

  it('handles an empty dataset and a single-sample dataset without crashing', () => {
    const net = new NeuralNetwork(buildXorSpec());
    expect(net.evaluate([], 'mse').loss).toBe(0);
    const single: TrainingSample[] = [{ inputs: [1, 0], target: [1] }];
    const session = new TrainingSession(net, single, { ...BASE_OPTIONS, epochs: 300 });
    session.run();
    expect(Number.isFinite(session.history[session.history.length - 1].loss)).toBe(true);
  });

  it('survives an absurd learning rate without producing NaN', () => {
    const session = xorSession(buildXorSpec(), { learningRate: 500, epochs: 400, maxAttempts: 2 });
    session.run();
    const weights = session.network.toSpec().connections.map((c) => c.weight);
    expect(weights.every((w) => Number.isFinite(w))).toBe(true);
  });
});
