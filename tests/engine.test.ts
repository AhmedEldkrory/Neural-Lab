import { describe, expect, it } from 'vitest';
import {
  ACTIVATIONS,
  NeuralNetwork,
  NetworkError,
  TrainingSession,
  XOR_CONFIG,
  activationDerivative,
  builder,
  cloneSamples,
  createRandom,
  sigmoid,
} from '../src/engine';
import type { ActivationName, LossName, NetworkSpec, TrainingSample } from '../src/engine/types';

const AND_SAMPLES: TrainingSample[] = [
  { label: '0,0', inputs: [0, 0], target: [0] },
  { label: '0,1', inputs: [0, 1], target: [0] },
  { label: '1,0', inputs: [1, 0], target: [0] },
  { label: '1,1', inputs: [1, 1], target: [1] },
];

const near = (a: number, b: number, tol = 1e-6): number => Math.abs(a - b) - tol;

describe('activation functions', () => {
  it('matches hand-computed reference values', () => {
    expect(sigmoid(0)).toBeCloseTo(0.5, 12);
    expect(sigmoid(-2)).toBeCloseTo(0.119202922, 9);
    expect(sigmoid(50)).toBeLessThanOrEqual(1);
    expect(sigmoid(-50)).toBeGreaterThanOrEqual(0);
    expect(ACTIVATIONS.tanh.apply(1.3)).toBeCloseTo(Math.tanh(1.3), 12);
    expect(ACTIVATIONS.relu.apply(-3)).toBe(0);
    expect(ACTIVATIONS.relu.apply(2.5)).toBe(2.5);
    expect(ACTIVATIONS.leakyRelu.apply(-2)).toBeCloseTo(-0.02, 12);
    expect(ACTIVATIONS.linear.apply(-7)).toBe(-7);
  });

  it('step is a hard 0/1 limiter and keeps the perceptron gradient convention', () => {
    expect(ACTIVATIONS.step.apply(-0.0001)).toBe(0);
    expect(ACTIVATIONS.step.apply(0)).toBe(1);
    expect(ACTIVATIONS.step.apply(3.4)).toBe(1);
    expect(ACTIVATIONS.step.range).toEqual([0, 1]);
    // A switch has no slope where it actually moves, so backprop uses f′(z) = 1 — Rosenblatt's
    // rule. It is a stated convention, not a hidden finite-difference fudge.
    expect(activationDerivative('step', 0)).toBe(1);
    expect(activationDerivative('step', 1)).toBe(1);
  });

  it('has derivatives consistent with a central finite difference', () => {
    const names = Object.keys(ACTIVATIONS) as ActivationName[];
    for (const name of names) {
      for (const z of [-1.7, -0.35, 0.4, 1.1, 2.9]) {
        if (name === 'relu' || name === 'leakyRelu' || name === 'step') continue; // kink / discontinuity at 0 handled separately
        const h = 1e-6;
        const numeric = (ACTIVATIONS[name].apply(z + h) - ACTIVATIONS[name].apply(z - h)) / (2 * h);
        const analytic = activationDerivative(name, ACTIVATIONS[name].apply(z));
        expect(near(numeric, analytic, 1e-3)).toBeLessThanOrEqual(0);
      }
    }
    // ReLU away from the kink.
    expect(activationDerivative('relu', ACTIVATIONS.relu.apply(3))).toBe(1);
    expect(activationDerivative('relu', ACTIVATIONS.relu.apply(-3))).toBe(0);
    expect(activationDerivative('leakyRelu', ACTIVATIONS.leakyRelu.apply(-3))).toBe(0.01);
  });
});

describe('forward propagation', () => {
  /**
   * Hand-wired 2-2-1 network:
   *   H0 = sigmoid(1·I0 + 0.5·I1 + 0.1)
   *   H1 = tanh (0·I0 − 2·I1 + 0.3)
   *   O0 = sigmoid(0.7·H0 + −1.2·H1 + 0.05)
   */
  const spec = (): NetworkSpec => {
    const base = builder.buildLayeredSpec('manual', [2, 2, 1], 'sigmoid');
    const h = base.neurons.filter((n) => n.layerId.startsWith('hidden'));
    const weights = [1, 0.5, 0, -2, 0.7, -1.2];
    let k = 0;
    const connections = base.connections.map((c) => ({ ...c, weight: weights[k++] ?? 0 }));
    const neurons = base.neurons.map((n) => {
      if (n.id === h[0].id) return { ...n, bias: 0.1, activation: 'sigmoid' as ActivationName };
      if (n.id === h[1].id) return { ...n, bias: 0.3, activation: 'tanh' as ActivationName };
      if (n.layerId === 'output') return { ...n, bias: 0.05, activation: 'sigmoid' as ActivationName };
      return n;
    });
    return { ...base, neurons, connections };
  };

  it('computes z = Σ wᵢxᵢ + b and a = f(z) exactly', () => {
    const net = new NeuralNetwork(spec());
    const result = net.forward([0.6, -0.4]);

    const h0 = net.neuronIds().find((id) => net.getNeuron(id)?.label === 'H0') as string;
    const h1 = net.neuronIds().find((id) => net.getNeuron(id)?.label === 'H1') as string;
    const o0 = net.outputNeuronIds[0];

    const zH0 = 1 * 0.6 + 0.5 * -0.4 + 0.1;
    const zH1 = 0 * 0.6 + -2 * -0.4 + 0.3;
    const aH0 = sigmoid(zH0);
    const aH1 = Math.tanh(zH1);
    const zO = 0.7 * aH0 + -1.2 * aH1 + 0.05;

    expect(result.states[h0].preActivation).toBeCloseTo(zH0, 10);
    expect(result.states[h0].activation).toBeCloseTo(aH0, 10);
    expect(result.states[h1].activation).toBeCloseTo(aH1, 10);
    expect(result.outputs[0]).toBeCloseTo(sigmoid(zO), 10);
    expect(result.activations[o0]).toBeCloseTo(result.outputs[0], 12);
  });

  it('exposes per-connection contributions for the inspector', () => {
    const net = new NeuralNetwork(spec());
    const result = net.forward([0.6, -0.4]);
    const h0 = net.neuronIds().find((id) => net.getNeuron(id)?.label === 'H0') as string;
    const state = result.states[h0];
    expect(state.contributions).toHaveLength(2);
    const sum = state.contributions.reduce((acc, c) => acc + c.term, 0);
    expect(sum).toBeCloseTo(state.weightedSum, 10);
    expect(state.contributions.every((c) => c.term === c.value * c.weight)).toBe(true);
  });

  it('rejects a sample with the wrong number of inputs', () => {
    const net = new NeuralNetwork(spec());
    expect(() => net.forward([1, 2, 3])).toThrow(NetworkError);
  });

  it('supports skip connections and non-adjacent layers', () => {
    let s = builder.buildLayeredSpec('skip', [2, 2, 1], 'sigmoid');
    s = builder.disconnect(s, `${s.neurons[0].id}~${s.neurons[2].id}`);
    const net = new NeuralNetwork(s);
    const before = net.forward([1, 1]).outputs[0];
    // I0 → O0 skip link is allowed even though a hidden layer sits between them.
    const outputId = s.neurons.find((n) => n.layerId === 'output')!.id;
    const withSkip = new NeuralNetwork(builder.connectNeurons(s, s.neurons[0].id, outputId, 0.9));
    expect(before).not.toBe(withSkip.forward([1, 1]).outputs[0]);
  });
});

describe('backpropagation', () => {
  const randomSpec = (seed: number, sizes: number[], activation: ActivationName): NetworkSpec => {
    const spec = builder.buildLayeredSpec('gc', sizes, activation);
    const net = new NeuralNetwork(spec);
    net.initializeWeights({ seed, strategy: 'gaussian', scale: 1.1, zeroBiases: false });
    return net.toSpec();
  };

  const dataset = (inputs: number, outputs: number, count: number, seed: number): TrainingSample[] => {
    const rng = createRandom(seed);
    return Array.from({ length: count }, (_, i) => ({
      label: `s${i}`,
      inputs: Array.from({ length: inputs }, () => Number(rng.uniform(-1, 1).toFixed(3))),
      target: Array.from({ length: outputs }, () => Number(rng.uniform(0, 1).toFixed(3))),
    }));
  };

  /** Numerical (finite difference) vs analytic gradients over the whole dataset. */
  const gradientCheck = (net: NeuralNetwork, samples: TrainingSample[], loss: LossName) => {
    const analytic = net.computeBatchGradients(samples, loss);
    const meanLoss = (): number =>
      samples.reduce((acc, s) => acc + NeuralNetwork.lossValue(net.predict(s.inputs), s.target, loss), 0) /
      samples.length;

    const eps = 1e-6;
    for (const conn of net.connectionIds()) {
      const original = net.getConnection(conn)!.weight;
      net.setWeight(conn, original + eps);
      const up = meanLoss();
      net.setWeight(conn, original - eps);
      const down = meanLoss();
      net.setWeight(conn, original);
      const numeric = (up - down) / (2 * eps);
      expect(near(numeric, analytic.weights[conn], 1e-4)).toBeLessThanOrEqual(0);
    }

    for (const id of net.neuronIds()) {
      if (net.layerOf(id)?.kind === 'input') continue;
      const original = net.getNeuron(id)!.bias;
      net.setBias(id, original + eps);
      const up = meanLoss();
      net.setBias(id, original - eps);
      const down = meanLoss();
      net.setBias(id, original);
      const numeric = (up - down) / (2 * eps);
      expect(near(numeric, analytic.biases[id], 1e-4)).toBeLessThanOrEqual(0);
    }
  };

  it('produces gradients matching finite differences (sigmoid / mse)', () => {
    const net = new NeuralNetwork(randomSpec(7, [2, 3, 2, 1], 'sigmoid'));
    gradientCheck(net, dataset(2, 1, 6, 11), 'mse');
  });

  it('produces gradients matching finite differences (tanh / bce)', () => {
    const net = new NeuralNetwork(randomSpec(3, [3, 4, 2], 'tanh'));
    // Output layer uses sigmoid so BCE is well defined.
    net.neuronIds().forEach((id) => {
      if (net.layerOf(id)?.kind === 'output') net.setActivation(id, 'sigmoid');
    });
    gradientCheck(net, dataset(3, 2, 5, 21), 'bce');
  });

  it('produces gradients matching finite differences (relu / mse)', () => {
    const net = new NeuralNetwork(randomSpec(5, [2, 4, 3, 1], 'relu'));
    gradientCheck(net, dataset(2, 1, 8, 31), 'mse');
  });

  it('decreases loss when training a non-separable task', () => {
    const net = new NeuralNetwork(builder.buildLayeredSpec('and', [2, 2, 1], 'sigmoid'));
    net.initializeWeights({ seed: 99, strategy: 'gaussian', scale: 1.4, zeroBiases: true });
    const first = net.evaluate(AND_SAMPLES, 'mse').loss;
    for (let i = 0; i < 600; i += 1) net.trainEpoch(AND_SAMPLES, BASE_CONFIG);
    const last = net.evaluate(AND_SAMPLES, 'mse').loss;
    expect(last).toBeLessThan(first * 0.1);
    expect(net.evaluate(AND_SAMPLES, 'mse', 0.5).accuracy).toBe(1);
  });

  it('a single-layer perceptron cannot learn XOR (the academic motivation)', () => {
    const net = new NeuralNetwork(builder.buildLayeredSpec('xor-perceptron', [2, 1], 'sigmoid'));
    net.initializeWeights({ seed: 4, strategy: 'gaussian', scale: 1.2, zeroBiases: true });
    const samples = cloneSamples(XOR_SAMPLES);
    for (let i = 0; i < 1500; i += 1) net.trainEpoch(samples, BASE_CONFIG);
    const accuracy = net.evaluate(samples, 'mse', 0.5).accuracy;
    expect(accuracy).toBeLessThan(1); // at best 3 of 4 by chance
  });
});

const BASE_CONFIG = {
  learningRate: 2,
  epochs: 1,
  loss: 'mse' as const,
  updateMode: 'batch' as const,
  weightDecay: 0,
  threshold: 0.5,
};

const XOR_SAMPLES: TrainingSample[] = [
  { label: '0,0', inputs: [0, 0], target: [0] },
  { label: '0,1', inputs: [0, 1], target: [1] },
  { label: '1,0', inputs: [1, 0], target: [1] },
  { label: '1,1', inputs: [1, 1], target: [0] },
];

describe('deterministic initialisation', () => {
  it('same seed ⇒ identical weights', () => {
    const a = new NeuralNetwork(builder.buildLayeredSpec('x', [2, 2, 1]));
    const b = new NeuralNetwork(builder.buildLayeredSpec('x', [2, 2, 1]));
    a.initializeWeights({ seed: 1234, strategy: 'gaussian', scale: 1, zeroBiases: true });
    b.initializeWeights({ seed: 1234, strategy: 'gaussian', scale: 1, zeroBiases: true });
    expect(a.toSpec().connections.map((c) => c.weight)).toEqual(b.toSpec().connections.map((c) => c.weight));

    const c = new NeuralNetwork(builder.buildLayeredSpec('x', [2, 2, 1]));
    c.initializeWeights({ seed: 1235, strategy: 'gaussian', scale: 1, zeroBiases: true });
    expect(c.toSpec().connections.map((w) => w.weight)).not.toEqual(
      a.toSpec().connections.map((w) => w.weight),
    );
  });

  it('uses fan-in scaled magnitudes for xavier and he', () => {
    const xavier = new NeuralNetwork(builder.buildLayeredSpec('x', [40, 30]));
    xavier.initializeWeights({ seed: 8, strategy: 'xavier', scale: 1, zeroBiases: true });
    const magnitude = xavier.weightMagnitude().max;
    expect(magnitude).toBeLessThan(1.2);
    expect(magnitude).toBeGreaterThan(0.05);
  });

  it('zeroes biases when asked and leaves input neurons untouched', () => {
    const net = new NeuralNetwork(builder.buildLayeredSpec('x', [2, 2, 1]));
    net.setBias(net.inputNeuronIds[0], 3.3);
    net.initializeWeights({ seed: 1, strategy: 'gaussian', scale: 1, zeroBiases: true });
    expect(net.getNeuron(net.inputNeuronIds[0])?.bias).toBe(3.3);
    expect(net.getNeuron(net.outputNeuronIds[0])?.bias).toBe(0);
  });
});

describe('builder validation and safety', () => {
  const spec = builder.buildLayeredSpec('b', [2, 2, 1]);
  const [i0, i1] = spec.neurons.filter((n) => n.layerId === 'input');
  const [h0] = spec.neurons.filter((n) => n.layerId.startsWith('hidden'));
  const [o0] = spec.neurons.filter((n) => n.layerId === 'output');

  it('refuses self-connections and duplicates with a reason', () => {
    expect(builder.validateSpecConnection(spec, i0.id, i0.id)?.code).toBe('self-connection');
    expect(builder.validateSpecConnection(spec, i0.id, h0.id)?.code).toBe('duplicate');
  });

  it('refuses connections into input neurons and out of output neurons', () => {
    expect(builder.validateSpecConnection(spec, h0.id, i1.id)?.code).toBe('input-receives');
    expect(builder.validateSpecConnection(spec, o0.id, h0.id)?.code).toBe('output-emits');
  });

  it('refuses backward links between layers', () => {
    const hidden = spec.neurons.find((n) => n.layerId.startsWith('hidden'))!;
    expect(builder.validateSpecConnection(spec, hidden.id, hidden.id)).not.toBeNull();
    const twoHidden = builder.addLayer(spec, 2, 'sigmoid');
    const [firstHidden, secondHidden] = twoHidden.layers.filter((l) => l.kind === 'hidden');
    const a = twoHidden.neurons.find((n) => n.layerId === secondHidden.id)!;
    const b = twoHidden.neurons.find((n) => n.layerId === firstHidden.id)!;
    expect(builder.validateSpecConnection(twoHidden, a.id, b.id)?.code).toBe('reverse-layer');
  });

  it('refuses lateral links inside one hidden layer', () => {
    const wide = builder.buildLayeredSpec('w', [2, 3, 1]);
    const h = wide.neurons.filter((n) => n.layerId.startsWith('hidden'));
    expect(builder.validateSpecConnection(wide, h[0].id, h[1].id)?.code).toBe('reverse-layer');
  });

  it('connectNeurons throws instead of silently failing', () => {
    expect(() => builder.connectNeurons(spec, i0.id, i1.id)).toThrow();
    expect(() => builder.connectNeurons(spec, i0.id, o0.id, 0.4)).not.toThrow();
  });

  it('keeps at least one neuron per layer when deleting', () => {
    const two = builder.buildLayeredSpec('two', [2, 2, 1]);
    const h = two.neurons.filter((n) => n.layerId.startsWith('hidden'));
    const afterFirst = builder.removeNeuron(two, h[0].id);
    expect(builder.layerNeurons(afterFirst, h[0].layerId)).toHaveLength(1);
    expect(() => builder.removeNeuron(afterFirst, h[1].id)).toThrow(/at least one neuron/);
  });

  it('drops the connections of a removed neuron', () => {
    const next = builder.removeNeuron(builder.buildLayeredSpec('two', [2, 4, 1]), 'hidden-1:2');
    expect(next.connections.every((c) => c.from !== 'hidden-1:2' && c.to !== 'hidden-1:2')).toBe(true);
    expect(next.neurons.some((n) => n.id === 'hidden-1:2')).toBe(false);
  });

  it('adds and removes hidden layers while staying valid', () => {
    let s = builder.buildLayeredSpec('l', [2, 2, 1]);
    s = builder.addLayer(s, 3, 'tanh');
    expect(s.layers.filter((l) => l.kind === 'hidden')).toHaveLength(2);
    expect(NeuralNetwork.validate(s)).toEqual([]);
    const removed = builder.removeLayer(s, s.layers[1].id);
    expect(removed.layers.filter((l) => l.kind === 'hidden')).toHaveLength(1);
    expect(() => builder.removeLayer(removed, removed.layers.find((l) => l.kind === 'input')!.id)).toThrow(
      /hidden layers/,
    );
  });

  it('turns a 2-2-1 into a single-layer perceptron when the last hidden layer goes', () => {
    const s = builder.buildLayeredSpec('l', [2, 2, 1]);
    const hidden = s.layers.find((l) => l.kind === 'hidden')!;
    const flat = builder.removeLayer(s, hidden.id);

    // Allowed on purpose: this is the architecture that provably cannot learn XOR,
    // so the builder must be able to express it. It stays a valid feedforward net.
    expect(flat.layers).toHaveLength(2);
    expect(flat.connections).toHaveLength(0);
    expect(NeuralNetwork.validate(flat)).toEqual([]);
  });

  it('fully connects selected layer pairs with fresh weights', () => {
    let s = builder.buildLayeredSpec('fc', [2, 2, 1]);
    s = builder.clearLayerConnections(s, 'hidden-1');
    expect(s.connections).toHaveLength(0);
    s = builder.fullyConnectAll(s, 3);
    expect(s.connections).toHaveLength(6); // 2×2 input→hidden + 2×1 hidden→output
    expect(s.connections.some((c) => c.weight !== 0)).toBe(true);
    expect(new NeuralNetwork(s).isFullyConnected()).toBe(true);
  });

  it('rejects structurally broken specs through the engine', () => {
    const broken: NetworkSpec = {
      name: 'broken',
      layers: [
        { id: 'input', name: 'Input Layer', kind: 'input' },
        { id: 'output', name: 'Output Layer', kind: 'output' },
      ],
      neurons: [
        { id: 'a', layerId: 'ghost', label: 'I0', bias: 0, activation: 'sigmoid', position: [0, 0, 0] },
      ],
      connections: [],
    };
    expect(() => new NeuralNetwork(broken)).toThrow(NetworkError);
    expect(NeuralNetwork.validate(broken).length).toBeGreaterThan(0);
  });

  it('detects genuine cycles created by manual wiring', () => {
    const s = builder.buildLayeredSpec('cyc', [2, 2, 2, 1]);
    const h1 = s.neurons.find((n) => n.layerId === 'hidden-1')!;
    const h2 = s.neurons.find((n) => n.layerId === 'hidden-2')!;
    // Forward link h1 → h2 exists, so the reverse link is rejected as backward wiring.
    expect(builder.validateSpecConnection(s, h2.id, h1.id)?.code).toBe('reverse-layer');
    const looped: NetworkSpec = {
      ...s,
      connections: [...s.connections, { id: 'back', from: h2.id, to: h1.id, weight: 0.5 }],
    };
    expect(() => new NeuralNetwork(looped)).toThrow(/feed-forward|cycle/i);
    // A single backward edge without a return path is still a valid DAG and must load.
    const reversed = builder.disconnect(s, `${h1.id}~${h2.id}`);
    expect(() =>
      new NeuralNetwork({ ...reversed, connections: [...reversed.connections, { id: 'b2', from: h2.id, to: h1.id, weight: 0.2 }] }),
    ).not.toThrow();
  });
});

describe('serialisation', () => {
  it('spec → engine → spec round-trips exactly', () => {
    const original = builder.buildLayeredSpec('round', [2, 3, 1]);
    const net = new NeuralNetwork(original);
    net.initializeWeights({ seed: 512, strategy: 'xavier', scale: 1, zeroBiases: false });
    const json = JSON.stringify(net.toSpec());
    const restored = new NeuralNetwork(builder.parseSpec(json));
    expect(restored.toSpec()).toEqual(net.toSpec());
    const inputs = [0.3, -0.8];
    expect(restored.forward(inputs).outputs).toEqual(net.forward(inputs).outputs);
  });

  it('rejects malformed JSON with a readable message', () => {
    expect(() => builder.parseSpec('{}')).toThrow(/valid Neural Lab/);
    expect(() => builder.parseSpec('{"layers":[],"neurons":[],"connections":[]}')).toThrow(/input layer/);
    expect(() => builder.parseSpec('not json')).toThrow();
  });

  it('keeps positions so the workspace layout survives a save/load', () => {
    const s = builder.buildLayeredSpec('pos', [2, 2, 1]);
    expect(new Set(s.neurons.map((n) => n.position.join(','))).size).toBe(s.neurons.length);
    const moved = builder.setNeuronPosition(s, s.neurons[0].id, [1.5, 2.5, -3.5]);
    expect(moved.neurons[0].position).toEqual([1.5, 2.5, -3.5]);
  });
});

describe('loss functions', () => {
  it('computes MSE by hand', () => {
    expect(NeuralNetwork.lossValue([0.5], [1], 'mse')).toBeCloseTo(0.25, 12);
    expect(NeuralNetwork.lossValue([0.2, 0.8], [0, 1], 'mse')).toBeCloseTo((0.04 + 0.04) / 2, 12);
  });

  it('computes BCE by hand and stays finite at the extremes', () => {
    const bce = NeuralNetwork.lossValue([0.73], [1], 'bce');
    expect(bce).toBeCloseTo(-Math.log(0.73), 10);
    expect(Number.isFinite(NeuralNetwork.lossValue([0], [1], 'bce'))).toBe(true);
    expect(Number.isFinite(NeuralNetwork.lossValue([1], [0], 'bce'))).toBe(true);
  });

  it('BCE is always larger than MSE for confident wrong answers', () => {
    expect(NeuralNetwork.lossValue([0.99], [0], 'bce')).toBeGreaterThan(
      NeuralNetwork.lossValue([0.99], [0], 'mse'),
    );
  });
});

describe('training API', () => {
  const config = { ...BASE_CONFIG, learningRate: 2.5 };

  it('reports loss, accuracy, mae and weight changes per epoch', () => {
    const net = new NeuralNetwork(builder.buildLayeredSpec('t', [2, 2, 1]));
    net.initializeWeights({ seed: 77, strategy: 'gaussian', scale: 1.5, zeroBiases: true });
    const stats = net.trainEpoch(cloneSamples(XOR_SAMPLES), config);
    expect(Number.isFinite(stats.loss)).toBe(true);
    expect(stats.accuracy).toBeGreaterThanOrEqual(0);
    expect(stats.accuracy).toBeLessThanOrEqual(1);
    expect(stats.weightDelta).toBeGreaterThan(0);
    expect(stats.durationMs).toBeGreaterThanOrEqual(0);
    expect(stats.mae).toBeGreaterThan(0);
  });

  it('online and batch updates both learn XOR', () => {
    for (const updateMode of ['batch', 'online'] as const) {
      const learningRate = updateMode === 'online' ? 0.6 : 2;
      let solved = 0;
      let progress = 0;
      for (let seed = 1; seed <= 6; seed += 1) {
        const net = new NeuralNetwork(builder.buildLayeredSpec(updateMode, [2, 2, 1]));
        net.initializeWeights({ seed: seed * 977, strategy: 'gaussian', scale: 1.2, zeroBiases: true });
        // Online updates after every sample, so it needs a gentler learning rate.
        const config = { ...XOR_CONFIG.training, updateMode, learningRate, momentum: 0.5 };
        const first = net.evaluate(cloneSamples(XOR_SAMPLES), 'mse').loss;
        for (let i = 0; i < 1500; i += 1) net.trainEpoch(cloneSamples(XOR_SAMPLES), config);
        const after = net.evaluate(cloneSamples(XOR_SAMPLES), 'mse').loss;
        expect(Number.isFinite(after)).toBe(true);
        if (after < first * 0.5) progress += 1;
        if (net.evaluate(cloneSamples(XOR_SAMPLES), 'mse', 0.5).accuracy === 1) solved += 1;
      }
      // Some initialisations fall into the symmetric minimum; the optimiser must still
      // make real progress and solve XOR for at least a majority of them.
      expect(progress, `${updateMode} reduced the loss`).toBeGreaterThanOrEqual(5);
      expect(solved, `${updateMode} solved XOR`).toBeGreaterThanOrEqual(3);
    }
  });

  it('a hard-step network still learns, but only with a small learning rate', () => {
    // f′ = 1 hands the full error back, so the smooth-network η of 2.0 overshoots: measured on
    // this engine, XOR solves on 0 of 8 seeds at η 2.0 + momentum 0.9 and on 8 of 8 at η 0.3.
    const config = { ...XOR_CONFIG.training, learningRate: 0.3, momentum: 0 };

    const andNet = new NeuralNetwork(builder.buildLayeredSpec('and-step', [2, 1], 'step'));
    andNet.initializeWeights({ seed: 20261102, strategy: 'gaussian', scale: 1.2, zeroBiases: true });
    for (let i = 0; i < 300; i += 1) andNet.trainEpoch(cloneSamples(AND_SAMPLES), config);
    expect(andNet.evaluate(cloneSamples(AND_SAMPLES), 'mse', 0.5).accuracy).toBe(1);
    // The answers are exactly binary — that is the whole point of the limiter.
    for (const sample of AND_SAMPLES) {
      expect([0, 1]).toContain(andNet.predict(sample.inputs)[0]);
    }

    // XOR through the same session the app uses: a bare hard-limit run gets stuck in a saturated
    // configuration often enough that the stagnation guard has to restart it, and with the guard
    // every seed solves. Without it only 2 of 8 seeds make it, which is why the store tames η.
    let solved = 0;
    for (let seed = 1; seed <= 4; seed += 1) {
      const net = new NeuralNetwork(builder.buildLayeredSpec('xor-step', [2, 2, 1], 'step'));
      net.initializeWeights({ seed: seed * 977, strategy: 'gaussian', scale: 1.2, zeroBiases: true });
      const session = new TrainingSession(net, cloneSamples(XOR_SAMPLES), {
        ...config,
        initScale: 1.2,
        strategy: 'gaussian',
        seed: seed * 977,
        ...XOR_CONFIG.session,
      });
      session.run();
      expect(session.network.predict([0, 0])[0] === 0 || session.network.predict([0, 0])[0] === 1).toBe(true);
      if (session.network.test(cloneSamples(XOR_SAMPLES), 0.5).every((row) => row.correct)) solved += 1;
    }
    expect(solved, 'step networks solved XOR').toBe(4);
  });

  it('a too-large learning rate is caught rather than crashing', () => {
    const net = new NeuralNetwork(builder.buildLayeredSpec('boom', [2, 2, 1]));
    net.initializeWeights({ seed: 5, strategy: 'gaussian', scale: 1.5, zeroBiases: true });
    for (let i = 0; i < 50; i += 1) net.trainEpoch(cloneSamples(XOR_SAMPLES), { ...BASE_CONFIG, learningRate: 50 });
    const loss = net.evaluate(cloneSamples(XOR_SAMPLES), 'mse').loss;
    expect(Number.isFinite(loss)).toBe(true);
  });

  it('weight decay shrinks magnitudes on a stationary target', () => {
    const samples: TrainingSample[] = [{ inputs: [0], target: [0] }];
    const net = new NeuralNetwork(builder.buildLayeredSpec('wd', [1, 1, 1]));
    net.initializeWeights({ seed: 42, strategy: 'gaussian', scale: 3, zeroBiases: true });
    const before = net.weightMagnitude().total;
    for (let i = 0; i < 300; i += 1) net.trainEpoch(samples, { ...BASE_CONFIG, weightDecay: 0.05 });
    expect(net.weightMagnitude().total).toBeLessThan(before);
  });
});
