import { activate, activationDerivative, clamp } from './activations';
import { createRandom, type RandomSource } from './random';
import {
  NetworkError,
  type ActivationName,
  type ConnectionSpec,
  type EpochStats,
  type ForwardResult,
  type GradientBundle,
  type InitStrategy,
  type InputContribution,
  type LayerKind,
  type LayerSpec,
  type LossName,
  type NeuronSpec,
  type NetworkSpec,
  type NeuronState,
  type TrainingConfig,
  type TrainingSample,
  type ValidationIssue,
} from './types';

interface InternalNeuron {
  id: string;
  layerId: string;
  label: string;
  bias: number;
  activation: ActivationName;
  position: [number, number, number];
  incoming: InternalConnection[];
  outgoing: InternalConnection[];
}

interface InternalConnection {
  id: string;
  from: string;
  to: string;
  weight: number;
  grad: number;
}

const EPS = 1e-12;

/**
 * A real, general feed-forward network (also valid for manually wired DAGs).
 *
 * Forward:  z = Σ(wᵢ·xᵢ) + b,  a = f(z)
 * Backward: δⱼ = f'(zⱼ) · Σ_k δ_k · w_jk     (output layer: δⱼ = f'(zⱼ) · ∂L/∂aⱼ)
 * Update:   w ← w − η · δⱼ·xᵢ,  b ← b − η · δⱼ
 *
 * The class has no knowledge of React or Three.js — it can be unit tested alone.
 */
export class NeuralNetwork {
  name: string;

  readonly layers: Map<string, LayerSpec> = new Map();

  readonly layerOrder: string[] = [];

  readonly neurons: Map<string, InternalNeuron> = new Map();

  readonly connections: Map<string, InternalConnection> = new Map();

  /** Neuron ids in topological (layer-forward) evaluation order. */
  private order: string[] = [];

  private inputNeurons: string[] = [];

  private outputNeurons: string[] = [];

  /** Gradient accumulators reused between epochs. */
  private gradBias: Map<string, number> = new Map();

  /** Momentum velocities, persistent inside one training run. */
  private velocityWeight: Map<string, number> = new Map();

  private velocityBias: Map<string, number> = new Map();

  constructor(spec: NetworkSpec) {
    this.name = spec.name;
    this.load(spec);
  }

  // ---------------------------------------------------------------- topology

  /** Rebuild internal structures from a spec and validate them. */
  load(spec: NetworkSpec): void {
    this.name = spec.name;
    this.layers.clear();
    this.layerOrder.length = 0;
    this.neurons.clear();
    this.connections.clear();

    spec.layers.forEach((layer) => {
      this.layers.set(layer.id, { ...layer });
      this.layerOrder.push(layer.id);
    });

    spec.neurons.forEach((n) => {
      if (!this.layers.has(n.layerId)) {
        throw new NetworkError(`Neuron "${n.id}" references unknown layer "${n.layerId}".`, [
          { code: 'missing-layer', message: `Unknown layer "${n.layerId}".` },
        ]);
      }
      this.neurons.set(n.id, {
        id: n.id,
        layerId: n.layerId,
        label: n.label,
        bias: n.bias,
        activation: n.activation,
        position: [...n.position] as [number, number, number],
        incoming: [],
        outgoing: [],
      });
    });

    spec.connections.forEach((c) => {
      const from = this.neurons.get(c.from);
      const to = this.neurons.get(c.to);
      if (!from || !to) {
        throw new NetworkError(`Connection "${c.id}" references a missing neuron.`, [
          { code: 'unknown-neuron', message: `Connection ${c.from} → ${c.to} is dangling.` },
        ]);
      }
      const internal: InternalConnection = { id: c.id, from: c.from, to: c.to, weight: c.weight, grad: 0 };
      this.connections.set(c.id, internal);
      from.outgoing.push(internal);
      to.incoming.push(internal);
    });

    const issues = this.collectIssues();
    if (issues.length > 0) throw new NetworkError(issues[0].message, issues);

    this.computeOrder();
    this.resetGradients();
  }

  /** Layer order + Kahn topological sort; detects cycles and disconnected wiring. */
  private computeOrder(): void {
    const indegree = new Map<string, number>();
    this.neurons.forEach((n) => indegree.set(n.id, n.incoming.length));

    // Seed with zero-indegree neurons, keeping layer order for a tidy left-to-right layout.
    const queue = [...indegree.entries()]
      .filter(([, d]) => d === 0)
      .map(([id]) => id)
      .sort((a, b) => this.rankOf(a) - this.rankOf(b) || a.localeCompare(b));

    const sorted: string[] = [];
    while (queue.length > 0) {
      const id = queue.shift() as string;
      sorted.push(id);
      for (const conn of (this.neurons.get(id) as InternalNeuron).outgoing) {
        const next = indegree.get(conn.to) ?? 0;
        indegree.set(conn.to, next - 1);
        if (next - 1 === 0) queue.push(conn.to);
      }
    }

    if (sorted.length !== this.neurons.size) {
      throw new NetworkError('The network contains a cycle; only feed-forward graphs are supported.', [
        { code: 'cycle', message: 'Cycle detected — signals would never settle.' },
      ]);
    }

    this.order = sorted;
    this.inputNeurons = this.neuronsOfLayerKind('input');
    this.outputNeurons = this.neuronsOfLayerKind('output');
  }

  private rankOf(neuronId: string): number {
    const neuron = this.neurons.get(neuronId);
    if (!neuron) return Number.MAX_SAFE_INTEGER;
    const index = this.layerOrder.indexOf(neuron.layerId);
    return index === -1 ? Number.MAX_SAFE_INTEGER : index;
  }

  private neuronsOfLayerKind(kind: LayerKind): string[] {
    const result: string[] = [];
    this.neurons.forEach((n) => {
      if (this.layers.get(n.layerId)?.kind === kind) result.push(n.id);
    });
    return result.sort((a, b) => this.neurons.get(a)!.label.localeCompare(this.neurons.get(b)!.label));
  }

  /** Validate a spec without mutating anything (used by the builder UI). */
  static validate(spec: NetworkSpec): ValidationIssue[] {
    try {
      // eslint-disable-next-line no-new
      new NeuralNetwork(spec);
      return [];
    } catch (error) {
      if (error instanceof NetworkError) return error.issues;
      return [{ code: 'unknown-neuron', message: (error as Error).message }];
    }
  }

  private collectIssues(): ValidationIssue[] {
    const issues: ValidationIssue[] = [];
    if (!this.neuronsOfLayerKind('input').length) {
      issues.push({ code: 'no-input', message: 'The network needs at least one input layer neuron.' });
    }
    if (!this.neuronsOfLayerKind('output').length) {
      issues.push({ code: 'no-output', message: 'The network needs at least one output layer neuron.' });
    }
    this.layers.forEach((layer) => {
      const empty = [...this.neurons.values()].every((n) => n.layerId !== layer.id);
      if (empty) issues.push({ code: 'empty-layer', message: `Layer "${layer.name}" has no neurons.` });
    });
    return issues;
  }

  // ------------------------------------------------------------------ access

  get neuronCount(): number {
    return this.neurons.size;
  }

  get connectionCount(): number {
    return this.connections.size;
  }

  get layerCount(): number {
    return this.layers.size;
  }

  get hiddenLayerCount(): number {
    return [...this.layers.values()].filter((l) => l.kind === 'hidden').length;
  }

  get evaluationOrder(): string[] {
    return this.order;
  }

  get inputNeuronIds(): string[] {
    return [...this.inputNeurons];
  }

  get outputNeuronIds(): string[] {
    return [...this.outputNeurons];
  }

  neuronIds(): string[] {
    return [...this.neurons.keys()];
  }

  connectionIds(): string[] {
    return [...this.connections.keys()];
  }

  getNeuron(id: string): NeuronSpec | undefined {
    const n = this.neurons.get(id);
    if (!n) return undefined;
    return {
      id: n.id,
      layerId: n.layerId,
      label: n.label,
      bias: n.bias,
      activation: n.activation,
      position: [...n.position] as [number, number, number],
    };
  }

  getConnection(id: string): ConnectionSpec | undefined {
    const c = this.connections.get(id);
    if (!c) return undefined;
    return { id: c.id, from: c.from, to: c.to, weight: c.weight };
  }

  connectionsOf(neuronId: string): { incoming: ConnectionSpec[]; outgoing: ConnectionSpec[] } {
    const n = this.neurons.get(neuronId);
    if (!n) return { incoming: [], outgoing: [] };
    const map = (c: InternalConnection): ConnectionSpec => ({ id: c.id, from: c.from, to: c.to, weight: c.weight });
    return { incoming: n.incoming.map(map), outgoing: n.outgoing.map(map) };
  }

  layerOf(neuronId: string): LayerSpec | undefined {
    const n = this.neurons.get(neuronId);
    return n ? this.layers.get(n.layerId) : undefined;
  }

  /** Serialise back to a plain, storable spec. */
  toSpec(): NetworkSpec {
    const neurons: NeuronSpec[] = [];
    this.neurons.forEach((n) => {
      neurons.push({
        id: n.id,
        layerId: n.layerId,
        label: n.label,
        bias: n.bias,
        activation: n.activation,
        position: [...n.position] as [number, number, number],
      });
    });
    const connections: ConnectionSpec[] = [];
    this.connections.forEach((c) => {
      connections.push({ id: c.id, from: c.from, to: c.to, weight: c.weight });
    });
    return {
      name: this.name,
      layers: this.layerOrder.map((id) => ({ ...this.layers.get(id)! })),
      neurons,
      connections,
    };
  }

  // ------------------------------------------------------------- forward pass

  /**
   * Run the network on one sample.
   * @param inputs values for the input layer, ordered by neuron label (I0, I1, …)
   */
  forward(inputs: number[]): ForwardResult {
    if (inputs.length !== this.inputNeurons.length) {
      throw new NetworkError(
        `Expected ${this.inputNeurons.length} input value(s) but received ${inputs.length}.`,
      );
    }

    const states: Record<string, NeuronState> = {};
    const activations: Record<string, number> = {};
    const signals: Record<string, number> = {};
    const inputIndex = new Map<string, number>(this.inputNeurons.map((id, i) => [id, i]));

    for (const id of this.order) {
      const neuron = this.neurons.get(id)!;
      const layer = this.layers.get(neuron.layerId)!;
      const contributions: InputContribution[] = [];
      let weightedSum = 0;
      let preActivation = 0;
      let activation = 0;

      if (layer.kind === 'input') {
        const value = inputs[inputIndex.get(id) ?? 0] ?? 0;
        preActivation = value;
        activation = value; // input neurons are identity holders
        weightedSum = value;
      } else {
        for (const conn of neuron.incoming) {
          const sourceValue = activations[conn.from] ?? 0;
          const term = conn.weight * sourceValue;
          weightedSum += term;
          contributions.push({
            from: conn.from,
            fromLabel: this.neurons.get(conn.from)?.label ?? conn.from,
            value: sourceValue,
            weight: conn.weight,
            term,
          });
          signals[conn.id] = sourceValue;
        }
        preActivation = weightedSum + neuron.bias;
        activation = activate(neuron.activation, preActivation);
      }

      activations[id] = activation;
      states[id] = {
        id: neuron.id,
        label: neuron.label,
        layerId: neuron.layerId,
        layerName: layer.name,
        kind: layer.kind,
        activationName: neuron.activation,
        contributions,
        weightedSum,
        bias: layer.kind === 'input' ? 0 : neuron.bias,
        preActivation,
        activation,
        delta: 0,
      };
    }

    const outputs = this.outputNeurons.map((id) => activations[id] ?? 0);
    return { states, activations, outputs, signals, order: this.order };
  }

  /** Convenience: run a forward pass and return only the outputs. */
  predict(inputs: number[]): number[] {
    return this.forward(inputs).outputs;
  }

  // ------------------------------------------------------------------- losses

  /** Mean loss of one sample for the given output target. */
  static lossValue(outputs: number[], target: number[], loss: LossName): number {
    const n = Math.max(1, outputs.length);
    let total = 0;
    for (let i = 0; i < n; i += 1) {
      const a = outputs[i] ?? 0;
      const y = target[i] ?? 0;
      if (loss === 'bce') {
        const p = clamp(a, EPS, 1 - EPS);
        total += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
      } else {
        const d = a - y;
        total += d * d;
      }
    }
    return total / n;
  }

  /** ∂L/∂a for each output neuron (already divided by the number of outputs). */
  private static outputLossGradient(outputs: number[], target: number[], loss: LossName): number[] {
    const n = Math.max(1, outputs.length);
    return outputs.map((a, i) => {
      const y = target[i] ?? 0;
      if (loss === 'bce') {
        const p = clamp(a, EPS, 1 - EPS);
        return (a - y) / (p * (1 - p)) / n;
      }
      return (2 * (a - y)) / n;
    });
  }

  // -------------------------------------------------------- backward pass/step

  private resetGradients(): void {
    this.gradBias.clear();
    this.neurons.forEach((n) => this.gradBias.set(n.id, 0));
    this.connections.forEach((c) => {
      c.grad = 0;
    });
  }

  /** Forget momentum so a fresh training run starts from rest. */
  resetDynamics(): void {
    this.velocityWeight.clear();
    this.velocityBias.clear();
    this.resetGradients();
  }

  /**
   * Backpropagate one sample and accumulate gradients.
   *
   * δ is computed lazily while walking the topological order backwards, so a
   * neuron always sees the finished δ of every child before it is needed:
   *   δ_hidden = f'(z) · Σ_k δ_k · w                (k = downstream neurons)
   * `scale` averages the accumulated gradients for batch updates.
   */
  accumulateGradients(
    result: ForwardResult,
    target: number[],
    loss: LossName,
    scale: number,
  ): number {
    const delta = new Map<string, number>();
    /** Raw Σ_k δ_k·w_jk contributions, before multiplying by f'(z). */
    const backSum = new Map<string, number>();
    const dLoss = NeuralNetwork.outputLossGradient(result.outputs, target, loss);

    this.outputNeurons.forEach((id, i) => {
      const state = result.states[id];
      const dA = dLoss[i] ?? 0;
      delta.set(id, dA * activationDerivative(state.activationName, state.activation));
    });

    for (let index = this.order.length - 1; index >= 0; index -= 1) {
      const id = this.order[index];
      const neuron = this.neurons.get(id)!;
      const layer = this.layers.get(neuron.layerId)!;
      if (layer.kind === 'input') continue;

      const state = result.states[id];
      let own = delta.get(id);
      if (own === undefined) {
        own =
          activationDerivative(state.activationName, state.activation) * (backSum.get(id) ?? 0);
      }
      delta.set(id, own);
      state.delta = own;

      this.gradBias.set(id, (this.gradBias.get(id) ?? 0) + own * scale);

      for (const conn of neuron.incoming) {
        const sourceActivation = result.activations[conn.from] ?? 0;
        conn.grad += own * sourceActivation * scale;
        backSum.set(conn.from, (backSum.get(conn.from) ?? 0) + own * conn.weight);
      }
    }

    return NeuralNetwork.lossValue(result.outputs, target, loss);
  }

  getGradients(): GradientBundle {
    const weights: Record<string, number> = {};
    const biases: Record<string, number> = {};
    this.connections.forEach((c) => {
      weights[c.id] = c.grad;
    });
    this.neurons.forEach((n) => {
      const layer = this.layers.get(n.layerId)!;
      biases[n.id] = layer.kind === 'input' ? 0 : (this.gradBias.get(n.id) ?? 0);
    });
    return { weights, biases };
  }

  /**
   * SGD (optionally with momentum and L2 decay) using the accumulated gradients.
   *   v ← μ·v − η·(∇L + λ·w)
   *   w ← w + v
   * Returns the total absolute parameter change.
   */
  applyGradients(learningRate: number, weightDecay = 0, momentum = 0): number {
    let delta = 0;
    this.connections.forEach((c) => {
      const v = momentum * (this.velocityWeight.get(c.id) ?? 0) - learningRate * (c.grad + weightDecay * c.weight);
      this.velocityWeight.set(c.id, v);
      c.weight += v;
      delta += Math.abs(v);
    });
    this.neurons.forEach((n, id) => {
      const layer = this.layers.get(n.layerId)!;
      if (layer.kind === 'input') return;
      const g = this.gradBias.get(id) ?? 0;
      const v = momentum * (this.velocityBias.get(id) ?? 0) - learningRate * g;
      this.velocityBias.set(id, v);
      n.bias += v;
      delta += Math.abs(v);
    });
    this.resetGradients();
    return delta;
  }

  /**
   * Train one epoch over the dataset and return statistics measured *after*
   * the weight update, so the reported loss is always the real network loss.
   */
  trainEpoch(samples: TrainingSample[], config: TrainingConfig): EpochStats {
    const started = performance.now();
    const scale = config.updateMode === 'batch' ? 1 / Math.max(1, samples.length) : 1;
    const momentum = config.momentum ?? 0;
    let weightDelta = 0;

    for (const sample of samples) {
      const result = this.forward(sample.inputs);
      this.accumulateGradients(result, sample.target, config.loss, scale);
      if (config.updateMode === 'online') {
        weightDelta += this.applyGradients(config.learningRate, config.weightDecay, momentum);
      }
    }

    if (config.updateMode === 'batch') {
      weightDelta = this.applyGradients(config.learningRate, config.weightDecay, momentum);
    }

    const metrics = this.evaluate(samples, config.loss, config.threshold);
    return {
      epoch: 0,
      loss: metrics.loss,
      accuracy: metrics.accuracy,
      mae: metrics.mae,
      weightDelta,
      durationMs: performance.now() - started,
    };
  }

  /** Evaluate loss / accuracy / MAE on a dataset without touching weights. */
  evaluate(
    samples: TrainingSample[],
    loss: LossName,
    threshold = 0.5,
  ): { loss: number; accuracy: number; mae: number } {
    if (samples.length === 0) return { loss: 0, accuracy: 0, mae: 0 };
    let lossSum = 0;
    let absSum = 0;
    let correct = 0;
    let total = 0;
    for (const sample of samples) {
      const { outputs } = this.forward(sample.inputs);
      lossSum += NeuralNetwork.lossValue(outputs, sample.target, loss);
      outputs.forEach((a, i) => {
        const y = sample.target[i] ?? 0;
        absSum += Math.abs(a - y);
        total += 1;
        if ((a >= threshold ? 1 : 0) === (y >= 0.5 ? 1 : 0)) correct += 1;
      });
    }
    return {
      loss: lossSum / samples.length,
      accuracy: total === 0 ? 0 : correct / total,
      mae: total === 0 ? 0 : absSum / total,
    };
  }

  /** Run every XOR-like combination and compare against expectations. */
  test(samples: TrainingSample[], threshold = 0.5): TestRow[] {
    return samples.map((sample) => {
      const outputs = this.predict(sample.inputs);
      const value = outputs[0] ?? 0;
      const predictedClass = value >= threshold ? 1 : 0;
      const expectedClass = (sample.target[0] ?? 0) >= 0.5 ? 1 : 0;
      return {
        label: sample.label ?? `${sample.inputs.join(', ')}`,
        inputs: [...sample.inputs],
        expected: [...sample.target],
        outputs,
        predicted: predictedClass,
        expectedClass,
        correct: predictedClass === expectedClass,
        error: Math.abs(value - (sample.target[0] ?? 0)),
      };
    });
  }

  // ----------------------------------------------------------- manual editing

  setWeight(connectionId: string, weight: number): void {
    const conn = this.connections.get(connectionId);
    if (!conn) throw new NetworkError(`Unknown connection "${connectionId}".`);
    if (!Number.isFinite(weight)) throw new NetworkError('Weight must be a finite number.');
    conn.weight = weight;
  }

  setBias(neuronId: string, bias: number): void {
    const neuron = this.neurons.get(neuronId);
    if (!neuron) throw new NetworkError(`Unknown neuron "${neuronId}".`);
    if (!Number.isFinite(bias)) throw new NetworkError('Bias must be a finite number.');
    neuron.bias = bias;
  }

  setActivation(neuronId: string, activation: ActivationName): void {
    const neuron = this.neurons.get(neuronId);
    if (!neuron) throw new NetworkError(`Unknown neuron "${neuronId}".`);
    neuron.activation = activation;
  }

  setPosition(neuronId: string, position: [number, number, number]): void {
    const neuron = this.neurons.get(neuronId);
    if (!neuron) return;
    neuron.position = [...position] as [number, number, number];
  }

  setName(name: string): void {
    this.name = name;
  }

  /**
   * Deterministically re-initialise weights and biases.
   * Same seed ⇒ same network, which is what makes the XOR demo reproducible.
   */
  initializeWeights(options: {
    seed: number;
    strategy: InitStrategy;
    /** Scale used by the plain gaussian / uniform strategies. */
    scale: number;
    zeroBiases?: boolean;
  }): void {
    const rng = createRandom(options.seed);
    const std = (fanIn: number): number => {
      switch (options.strategy) {
        case 'xavier':
          return Math.sqrt(2 / Math.max(1, fanIn + 1));
        case 'he':
          return Math.sqrt(2 / Math.max(1, fanIn));
        case 'uniform':
          return options.scale;
        case 'gaussian':
        default:
          return options.scale;
      }
    };

    this.neurons.forEach((neuron) => {
      if (!options.zeroBiases) return;
      if (this.layers.get(neuron.layerId)!.kind !== 'input') neuron.bias = 0;
    });

    for (const id of this.order) {
      const neuron = this.neurons.get(id)!;
      if (this.layers.get(neuron.layerId)!.kind === 'input') continue;
      const sigma = std(neuron.incoming.length);
      for (const conn of neuron.incoming) {
        conn.weight =
          options.strategy === 'uniform'
            ? rng.uniform(-sigma, sigma)
            : clamp(rng.gaussian(0, sigma), -8, 8);
      }
    }
    this.resetDynamics();
  }

  /** Reset accumulators (used before a fresh gradient computation). */
  zeroGradients(): void {
    this.resetGradients();
  }

  /**
   * Average gradient of the whole dataset (batch mode) — exposed for the
   * inspector and for the numerical gradient check in the unit tests.
   */
  computeBatchGradients(samples: TrainingSample[], loss: LossName): GradientBundle {
    this.resetGradients();
    const scale = 1 / Math.max(1, samples.length);
    for (const sample of samples) {
      this.accumulateGradients(this.forward(sample.inputs), sample.target, loss, scale);
    }
    return this.getGradients();
  }

  /** Total absolute weight magnitude — handy for the analytics charts. */
  weightMagnitude(): { mean: number; max: number; total: number } {
    let sum = 0;
    let max = 0;
    let count = 0;
    this.connections.forEach((c) => {
      const abs = Math.abs(c.weight);
      sum += abs;
      count += 1;
      max = Math.max(max, abs);
    });
    return { mean: count ? sum / count : 0, max, total: sum };
  }

  // ------------------------------------------------------------ wiring checks

  /**
   * Explain why a candidate connection is (in)valid. Used by the builder so the
   * user always gets a reason instead of a silent no-op.
   */
  validateConnection(fromId: string, toId: string): ValidationIssue | null {
    const from = this.neurons.get(fromId);
    const to = this.neurons.get(toId);
    if (!from || !to) {
      return { code: 'unknown-neuron', message: 'Select two existing neurons before connecting.' };
    }
    if (fromId === toId) {
      return { code: 'self-connection', message: 'A neuron cannot connect to itself.' };
    }
    const fromLayer = this.layers.get(from.layerId)!;
    const toLayer = this.layers.get(to.layerId)!;
    const fromRank = this.layerOrder.indexOf(from.layerId);
    const toRank = this.layerOrder.indexOf(to.layerId);

    if (fromLayer.kind === 'input' && toLayer.kind === 'input') {
      return { code: 'same-layer', message: 'Input neurons are sources only — they cannot feed each other.' };
    }
    if (toLayer.kind === 'input') {
      return { code: 'input-receives', message: 'Input layer neurons receive no signals; their value comes from the dataset.' };
    }
    if (fromLayer.kind === 'output') {
      return { code: 'output-emits', message: 'Output layer neurons are terminals; they cannot send signals forward.' };
    }
    if (fromRank === toRank && fromLayer.kind === 'hidden' && toLayer.kind === 'hidden') {
      return {
        code: 'reverse-layer',
        message: 'Side connections inside one hidden layer are not supported by this feed-forward engine.',
      };
    }
    if (fromRank > toRank) {
      return {
        code: 'reverse-layer',
        message: `Signals must travel forward: "${fromLayer.name}" comes after "${toLayer.name}".`,
      };
    }
    if (from.outgoing.some((c) => c.to === toId)) {
      return { code: 'duplicate', message: 'These two neurons are already connected.' };
    }
    if (this.wouldCreateCycle(fromId, toId)) {
      return { code: 'cycle', message: 'This connection would create a feedback loop.' };
    }
    return null;
  }

  private wouldCreateCycle(fromId: string, toId: string): boolean {
    // Adding from → to creates a cycle iff `from` is reachable from `to`.
    const stack = [toId];
    const seen = new Set<string>();
    while (stack.length) {
      const id = stack.pop() as string;
      if (id === fromId) return true;
      if (seen.has(id)) continue;
      seen.add(id);
      const neuron = this.neurons.get(id);
      if (!neuron) continue;
      neuron.outgoing.forEach((c) => stack.push(c.to));
    }
    return false;
  }

  /** True when every neuron of layer A connects to every neuron of layer B. */
  isFullyConnected(): boolean {
    for (let i = 1; i < this.layerOrder.length; i += 1) {
      const prev = [...this.neurons.values()].filter((n) => n.layerId === this.layerOrder[i - 1]);
      const next = [...this.neurons.values()].filter((n) => n.layerId === this.layerOrder[i]);
      for (const target of next) {
        const sources = new Set(target.incoming.map((c) => c.from));
        if (!prev.every((source) => sources.has(source.id))) return false;
      }
    }
    return true;
  }
}

export interface TestRow {
  label: string;
  inputs: number[];
  expected: number[];
  outputs: number[];
  predicted: number;
  expectedClass: number;
  correct: boolean;
  error: number;
}

export type { RandomSource };
