import { create } from 'zustand';
import {
  NeuralNetwork,
  TrainingSession,
  XOR_CONFIG,
  type SessionHistoryPoint,
  type TestRow,
  ACTIVATIONS,
  ACTIVATION_NAMES,
  builder,
  DATASETS,
  getDataset,
  type Dataset,
  type ActivationName,
  type ForwardResult,
  type GradientBundle,
  type InitStrategy,
  type LossName,
  type NetworkSpec,
  type TrainingSample,
  type UpdateMode,
} from '../engine';
import { getPreset, PRESETS } from '../engine/presets';

export type PageId = 'dashboard' | 'builder' | 'simulator' | 'training' | 'xor' | 'learning';

export type TrainingStatus = 'idle' | 'running' | 'paused' | 'finished' | 'stopped';

export interface TrainingState {
  status: TrainingStatus;
  epoch: number;
  attempt: number;
  loss: number;
  accuracy: number;
  converged: boolean;
  message: string;
}

export interface UiState {
  sidebarOpen: boolean;
  rightPanelOpen: boolean;
  leftPanelOpen: boolean;
  /**
   * The one-screen mode: only the essentials (task, epochs, activation, inputs,
   * weights) are shown. Turning it off reveals every hyper-parameter.
   */
  simpleMode: boolean;
  showNeuronLabels: boolean;
  showLayerLabels: boolean;
  showWeightLabels: boolean;
  showActivationLabels: boolean;
  showParticles: boolean;
  cameraResetToken: number;
}

/** Every UI flag except the camera counter, so `setUi` can only store booleans. */
export type UiToggleKey = { [K in keyof UiState]: UiState[K] extends boolean ? K : never }[keyof UiState];

export interface LabStore {
  // ---- network (structure + parameters are the single source of truth) ----
  spec: NetworkSpec;
  engine: NeuralNetwork;
  /** Incremented whenever the topology changes so consumers can rebuild. */
  structureVersion: number;
  error: string | null;
  /** Transient confirmation shown as a toast (structural edits, save/load). */
  notice: string | null;

  // ---- selection / wiring ----
  selectedNeuronId: string | null;
  selectedConnectionId: string | null;
  connectFromId: string | null;
  connectHint: string | null;

  // ---- runtime of the last forward pass ----
  lastForward: ForwardResult | null;
  lastGradients: GradientBundle | null;
  inputs: number[];
  /** Increments on every manual forward pass so the scene can replay the pulse. */
  pulseToken: number;

  // ---- dataset + training configuration ----
  datasetId: string;
  samples: TrainingSample[];
  config: {
    learningRate: number;
    epochs: number;
    loss: LossName;
    updateMode: UpdateMode;
    weightDecay: number;
    threshold: number;
    momentum: number;
    initStrategy: InitStrategy;
    initScale: number;
    seed: number;
    speed: number;
  };

  // ---- training runtime ----
  session: TrainingSession | null;
  training: TrainingState;
  history: SessionHistoryPoint[];
  rows: TestRow[];
  weightSeries: { epoch: number; label: string; value: number }[];

  ui: UiState;
  page: PageId;

  // ---- actions ----
  setPage: (page: PageId) => void;
  toggleUi: (key: keyof UiState) => void;
  setUi: (key: UiToggleKey, value: boolean) => void;
  resetCamera: () => void;

  applySpec: (spec: NetworkSpec, options?: { init?: boolean; message?: string }) => void;
  initializeNetwork: () => void;
  loadPreset: (id: string) => void;
  loadDataset: (id: string) => void;

  selectNeuron: (id: string | null) => void;
  selectConnection: (id: string | null) => void;
  beginConnection: (id: string) => void;
  cancelConnection: () => void;
  completeConnection: (id: string) => void;
  disconnect: (connectionId: string) => void;

  addNeuron: (layerId: string) => void;
  removeNeuron: (neuronId: string) => void;
  removeSelectedNeuron: () => void;
  addHiddenLayer: (size: number) => void;
  removeHiddenLayer: (layerId: string) => void;
  /** Pick a task (a logic gate, parity, regression) and get a network that fits it. */
  chooseTask: (datasetId: string) => void;
  /** One switch for the whole network's activation function. */
  setNetworkActivation: (activation: ActivationName) => void;
  setNeuronCount: (layerId: string, count: number) => void;
  setWeight: (connectionId: string, weight: number) => void;
  setBias: (neuronId: string, bias: number) => void;
  setActivation: (neuronId: string, activation: ActivationName) => void;
  setLayerActivation: (layerId: string, activation: ActivationName) => void;
  setNeuronPosition: (neuronId: string, position: [number, number, number]) => void;
  fullyConnect: () => void;
  clearLayerConnections: (layerId: string) => void;
  buildNetwork: (sizes: number[], activation: ActivationName, name: string) => void;
  renameNetwork: (name: string) => void;
  autoLayout: () => void;
  randomizeWeights: () => void;

  setInputs: (values: number[]) => void;
  runForward: (values?: number[]) => void;

  patchConfig: (patch: Partial<LabStore['config']>) => void;
  startTraining: () => void;
  pauseTraining: () => void;
  resumeTraining: () => void;
  stopTraining: () => void;
  resetTraining: () => void;
  stepEpoch: (count?: number) => void;
  finishTraining: () => void;

  exportJson: () => string;
  importJson: (json: string) => void;
  saveToBrowser: () => void;
  loadFromBrowser: () => boolean;
  clearMessage: () => void;
  clearNotice: () => void;
  notify: (message: string) => void;
  loadXorChallenge: () => void;
}

const MAX_NEURONS = 64;
const STORAGE_KEY = 'neural-lab.network.v1';

/**
 * Learning rate a hard Step(0/1) network can actually be trained with. A smooth neuron
 * shrinks the error it passes back (f′ ≤ 0.25 for sigmoid), a limiter passes all of it, so
 * the smooth defaults overshoot: 0/8 seeds solve XOR at η 2.0 + momentum 0.9, 8/8 at η 0.3.
 */
const STEP_SAFE_LEARNING_RATE = 0.3;

/**
 * What each task needs besides its table: a shape that can actually learn it, the
 * output activation that matches the answer, and a starting epoch budget. Linearly
 * separable gates get a plain perceptron — no hidden layer to waste — while XOR and
 * 3-bit parity get the hidden layer they provably need.
 */
const TASK_BLUEPRINTS: Record<string, { sizes: number[]; epochs: number; learningRate: number }> = {
  xor: { sizes: [2, 2, 1], epochs: 1200, learningRate: 2 },
  and: { sizes: [2, 1], epochs: 300, learningRate: 1 },
  or: { sizes: [2, 1], epochs: 300, learningRate: 1 },
  nand: { sizes: [2, 1], epochs: 300, learningRate: 1 },
  not: { sizes: [1, 1], epochs: 200, learningRate: 1 },
  parity3: { sizes: [3, 4, 1], epochs: 1500, learningRate: 2 },
  regression: { sizes: [1, 1], epochs: 600, learningRate: 0.5 },
};

/** The training loop lives outside React so it survives page navigation. */
let rafHandle: number | null = null;
let timerHandle: number | null = null;

/**
 * Browsers throttle `requestAnimationFrame` to zero while a tab is hidden, which
 * would silently stall a run the user started. Fall back to a timer in that case.
 */
const schedule = (callback: () => void): void => {
  if (typeof document !== 'undefined' && document.hidden) {
    timerHandle = window.setTimeout(callback, 16);
  } else {
    rafHandle = requestAnimationFrame(callback);
  }
};

const initialSpec = builder.buildLayeredSpec(
  'XOR Network (2-2-1)',
  XOR_CONFIG.layerSizes,
  XOR_CONFIG.activation,
);

const initialEngine = () => {
  const engine = new NeuralNetwork(initialSpec);
  engine.initializeWeights({
    seed: XOR_CONFIG.seed,
    strategy: XOR_CONFIG.initStrategy,
    scale: XOR_CONFIG.initScale,
    zeroBiases: true,
  });
  return engine;
};

const defaultConfig: LabStore['config'] = {
  learningRate: XOR_CONFIG.training.learningRate,
  epochs: XOR_CONFIG.training.epochs,
  loss: XOR_CONFIG.training.loss,
  updateMode: XOR_CONFIG.training.updateMode,
  weightDecay: XOR_CONFIG.training.weightDecay,
  threshold: XOR_CONFIG.training.threshold,
  momentum: XOR_CONFIG.training.momentum,
  initStrategy: XOR_CONFIG.initStrategy,
  initScale: XOR_CONFIG.initScale,
  seed: XOR_CONFIG.seed,
  speed: 4,
};

/** Keep imported JSON from placing the controls outside the ranges the UI supports. */
const sanitizeImportedConfig = (value: unknown): Partial<LabStore['config']> => {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return {};
  const raw = value as Record<string, unknown>;
  const result: Partial<LabStore['config']> = {};
  const number = (key: keyof LabStore['config'], min: number, max: number, integer = false): number | undefined => {
    const candidate = raw[key];
    if (typeof candidate !== 'number' || !Number.isFinite(candidate)) return undefined;
    const bounded = Math.min(max, Math.max(min, candidate));
    return integer ? Math.round(bounded) : bounded;
  };

  const learningRate = number('learningRate', 0.05, 8);
  const epochs = number('epochs', 10, 20_000, true);
  const weightDecay = number('weightDecay', 0, 0.05);
  const threshold = number('threshold', 0.05, 0.95);
  const momentum = number('momentum', 0, 0.99);
  const initScale = number('initScale', 0.05, 3);
  const seed = number('seed', -2_147_483_648, 4_294_967_295, true);
  const speed = number('speed', 1, 60, true);
  if (learningRate !== undefined) result.learningRate = learningRate;
  if (epochs !== undefined) result.epochs = epochs;
  if (weightDecay !== undefined) result.weightDecay = weightDecay;
  if (threshold !== undefined) result.threshold = threshold;
  if (momentum !== undefined) result.momentum = momentum;
  if (initScale !== undefined) result.initScale = initScale;
  if (seed !== undefined) result.seed = seed;
  if (speed !== undefined) result.speed = speed;
  if (raw.loss === 'mse' || raw.loss === 'bce') result.loss = raw.loss;
  if (raw.updateMode === 'batch' || raw.updateMode === 'online') result.updateMode = raw.updateMode;
  if (raw.initStrategy === 'gaussian' || raw.initStrategy === 'xavier' || raw.initStrategy === 'he' || raw.initStrategy === 'uniform') {
    result.initStrategy = raw.initStrategy;
  }
  return result;
};

const idleTraining: TrainingState = {
  status: 'idle',
  epoch: 0,
  attempt: 1,
  loss: 0,
  accuracy: 0,
  converged: false,
  message: '',
};

/** Track a handful of connections so the "weights over time" chart stays light. */
const weightTrackLimit = 8;

const buildWeightTrack = (engine: NeuralNetwork): string[] =>
  engine.connectionIds().slice(0, weightTrackLimit);

export const useLab = create<LabStore>()((set, get) => {
  let weightTrack: string[] = buildWeightTrack(initialEngine());

  /** Record the tracked connection weights for the "weights over time" chart. */
  const recordWeights = (epoch: number): { epoch: number; label: string; value: number }[] => {
    const engine = get().engine;
    return weightTrack.map((id) => {
      const conn = engine.getConnection(id);
      const label = conn ? `${engine.getNeuron(conn.from)?.label}→${engine.getNeuron(conn.to)?.label}` : id;
      return { epoch, label, value: conn ? Number(conn.weight.toFixed(4)) : 0 };
    });
  };

  /** Run one training chunk (up to `steps` epochs) and publish the results. */
  const runChunk = (steps: number): void => {
    const state = get();
    const session = state.session;
    if (!session) return;

    let last = null as null | ReturnType<TrainingSession['step']>;
    for (let i = 0; i < steps; i += 1) {
      if (session.isFinished) break;
      last = session.step();
    }
    if (!last) return;

    const engine = session.network;
    const history = session.history.map((point) => point);
    const demoInputs = last.demo.inputs.length ? last.demo.inputs : state.inputs;
    const safeInputs = demoInputs.length
      ? demoInputs
      : new Array(Math.max(1, engine.inputNeuronIds.length)).fill(0);
    const forward = engine.forward(safeInputs);
    const gradients = engine.computeBatchGradients(state.samples, state.config.loss);
    engine.zeroGradients();

    const appendedWeights = last.epoch % 5 === 0 ? recordWeights(last.epoch) : [];
    const weightSeries = state.weightSeries.concat(appendedWeights).slice(-1200);

    set({
      spec: engine.toSpec(),
      engine,
      session,
      history,
      rows: session.scoreboard(),
      lastForward: forward,
      lastGradients: gradients,
      inputs: safeInputs,
      weightSeries,
      training: {
        ...state.training,
        status: session.isFinished ? 'finished' : state.training.status,
        epoch: last.epoch,
        attempt: last.attempt,
        loss: last.loss,
        accuracy: last.accuracy,
        converged: session.isConverged,
        message: last.restarted
          ? `Loss stagnated in a symmetric minimum — re-initialised (attempt ${last.attempt}).`
          : state.training.message,
      },
    });

    if (session.isFinished) {
      stopLoop();
      const status = session.isConverged
        ? 'Training finished — all samples predicted correctly.'
        : 'Training stopped: budget exhausted without solving the task.';
      set((s) => ({
        training: { ...s.training, status: 'finished', message: status },
      }));
    }
  };

  const stopLoop = (): void => {
    if (rafHandle !== null) {
      cancelAnimationFrame(rafHandle);
      rafHandle = null;
    }
    if (timerHandle !== null) {
      window.clearTimeout(timerHandle);
      timerHandle = null;
    }
  };

  const startLoop = (): void => {
    stopLoop();
    const tick = (): void => {
      rafHandle = null;
      timerHandle = null;
      const state = get();
      if (state.training.status !== 'running' || !state.session) return;
      runChunk(Math.max(1, Math.round(state.config.speed)));
      if (get().training.status === 'running') schedule(tick);
    };
    schedule(tick);
  };

  /**
   * Score the loaded dataset with the network as it stands. Returns an empty table
   * when the samples no longer fit the input layer (a 3-input preset against the
   * 2-input XOR set, say) instead of letting the engine throw mid-edit.
   */
  const evaluate = (
    network: NeuralNetwork,
    sampleList: TrainingSample[],
    threshold: number,
  ): TestRow[] =>
    sampleList.length > 0 &&
    sampleList.every((sample) => sample.inputs.length === network.inputNeuronIds.length)
      ? network.test(sampleList, threshold)
      : [];

  /** Rebuild the engine from a spec, keeping training state consistent. */
  const rebuild = (
    spec: NetworkSpec,
    options: { init?: boolean; keepSelection?: boolean; message?: string } = {},
  ): void => {
    const previous = get();
    let engine: NeuralNetwork;
    try {
      engine = new NeuralNetwork(spec);
    } catch (error) {
      set({ error: (error as Error).message });
      return;
    }
    if (options.init !== false) {
      const config = previous.config;
      engine.initializeWeights({
        seed: config.seed,
        strategy: config.initStrategy,
        scale: config.initScale,
        zeroBiases: true,
      });
    }

    const inputCount = engine.inputNeuronIds.length;
    const inputs =
      previous.inputs.length === inputCount
        ? previous.inputs
        : new Array(inputCount).fill(0).map((_, i) => (i === 0 ? 1 : 0));

    const selectedNeuronId =
      options.keepSelection && engine.getNeuron(previous.selectedNeuronId ?? '')
        ? previous.selectedNeuronId
        : null;
    const selectedConnectionId =
      options.keepSelection && engine.getConnection(previous.selectedConnectionId ?? '')
        ? previous.selectedConnectionId
        : null;

    weightTrack = buildWeightTrack(engine);

    const forward = engine.forward(inputs.length ? inputs : new Array(inputCount).fill(0));

    // Keep the evaluation table honest at all times: it shows what the *current*
    // weights really answer, even before anybody presses Start.
    const rows = evaluate(engine, previous.samples, previous.config.threshold);

    set({
      spec: engine.toSpec(),
      engine,
      structureVersion: previous.structureVersion + 1,
      error: null,
      notice: options.message ?? previous.notice,
      selectedNeuronId,
      selectedConnectionId,
      connectFromId: null,
      connectHint: null,
      inputs,
      lastForward: forward,
      lastGradients: null,
      session: null,
      training: { ...idleTraining },
      history: [],
      rows,
      weightSeries: [],
      ...(options.message ? { error: null } : {}),
    });
    if (options.message) set({ error: null, training: { ...idleTraining, message: options.message } });
  };

  /**
   * Deleting a neuron from the input or output layer can silently break the match
   * with the loaded dataset. Say so out loud rather than letting the evaluation
   * table quietly empty itself.
   */
  const warnIfShapeBroke = (): void => {
    const { engine, samples, datasetId } = get();
    if (samples.length === 0) return;
    const wantedInputs = samples[0].inputs.length;
    const wantedOutputs = samples[0].target.length;
    if (engine.inputNeuronIds.length === wantedInputs && engine.outputNeuronIds.length === wantedOutputs) return;
    const datasetName = availableDatasets.find((dataset) => dataset.id === datasetId)?.name ?? 'the loaded dataset';
    set({
      error: `The network now takes ${engine.inputNeuronIds.length} input(s) and produces ${engine.outputNeuronIds.length} output(s), but "${datasetName}" needs ${wantedInputs} and ${wantedOutputs}. Add a neuron back, or load a matching dataset.`,
    });
  };

  const bootSamples = getDataset('xor').samples.map((s) => ({ ...s, inputs: [...s.inputs], target: [...s.target] }));
  const bootEngine = initialEngine();

  return {
    spec: bootEngine.toSpec(),
    engine: bootEngine,
    structureVersion: 0,
    error: null,
    notice: null,

    selectedNeuronId: null,
    selectedConnectionId: null,
    connectFromId: null,
    connectHint: null,

    lastForward: null,
    lastGradients: null,
    inputs: [1, 0],
    pulseToken: 0,

    datasetId: 'xor',
    samples: bootSamples,
    config: { ...defaultConfig },

    session: null,
    training: { ...idleTraining },
    history: [],
    rows: bootEngine.test(bootSamples, defaultConfig.threshold),
    weightSeries: [],

    ui: {
      sidebarOpen: true,
      rightPanelOpen: true,
      leftPanelOpen: true,
      simpleMode: true,
      showNeuronLabels: true,
      showLayerLabels: true,
      showWeightLabels: true,
      showActivationLabels: false,
      showParticles: true,
      cameraResetToken: 0,
    },
    page: 'dashboard',

    setPage: (page) => set({ page }),

    toggleUi: (key) => set((s) => ({ ui: { ...s.ui, [key]: !s.ui[key] } })),

    setUi: (key, value) => set((s) => (s.ui[key] === value ? s : { ui: { ...s.ui, [key]: value } })),

    resetCamera: () => set((s) => ({ ui: { ...s.ui, cameraResetToken: s.ui.cameraResetToken + 1 } })),

    applySpec: (spec, options = {}) => rebuild(spec, { init: options.init, message: options.message }),

    initializeNetwork: () => {
      const { engine, config } = get();
      engine.initializeWeights({
        seed: config.seed,
        strategy: config.initStrategy,
        scale: config.initScale,
        zeroBiases: true,
      });
      engine.resetDynamics();
      set({
        spec: engine.toSpec(),
        session: null,
        training: { ...idleTraining, message: 'Weights re-initialised.' },
        history: [],
        weightSeries: [],
        rows: evaluate(engine, get().samples, config.threshold),
        lastForward: engine.forward(get().inputs),
        lastGradients: null,
      });
    },

    loadPreset: (id) => {
      const preset = getPreset(id);
      rebuild(preset.build(), { message: `Loaded "${preset.name}".` });
    },

    loadDataset: (id) => {
      const dataset = getDataset(id);
      const sampleList: TrainingSample[] = dataset.samples.map((s) => ({
        label: s.label,
        inputs: [...s.inputs],
        target: [...s.target],
      }));
      const engine = get().engine;
      const needsResize =
        engine.inputNeuronIds.length !== dataset.inputs ||
        engine.outputNeuronIds.length !== dataset.outputs;
      set({
        datasetId: id,
        samples: sampleList,
        inputs: new Array(Math.max(1, dataset.inputs)).fill(0).map((_, i) => (i === 0 ? 1 : 0)),
        config: { ...get().config, threshold: get().config.threshold },
        error: needsResize
          ? `"${dataset.name}" expects ${dataset.inputs} inputs and ${dataset.outputs} outputs. Load a matching architecture in the builder.`
          : null,
        rows: evaluate(engine, sampleList, get().config.threshold),
      });
    },

    selectNeuron: (id) =>
      set((s) => ({
        selectedNeuronId: id,
        selectedConnectionId: null,
        connectHint: null,
        error: id ? null : s.error,
      })),

    selectConnection: (id) => set({ selectedConnectionId: id, selectedNeuronId: null, connectHint: null }),

    beginConnection: (id) =>
      set({
        connectFromId: id,
        selectedNeuronId: id,
        selectedConnectionId: null,
        connectHint: 'Now click the target neuron. Press Esc or the same neuron again to cancel.',
      }),

    cancelConnection: () => set({ connectFromId: null, connectHint: null, error: null }),

    completeConnection: (id) => {
      const { connectFromId, engine, spec } = get();
      if (!connectFromId) {
        set({ connectHint: 'Select a source neuron first (use the "Connect" action on a neuron).', error: null });
        return;
      }
      if (connectFromId === id) {
        set({ connectFromId: null, connectHint: null });
        return;
      }
      const issue = engine.validateConnection(connectFromId, id);
      if (issue) {
        set({ error: issue.message, connectFromId: null, connectHint: null });
        return;
      }
      try {
        const next = builder.connectNeurons(spec, connectFromId, id, 0.5);
        rebuild(next, { init: false, keepSelection: true, message: 'Connection added.' });
        set({ connectFromId: null, connectHint: null, selectedConnectionId: `${connectFromId}~${id}` });
      } catch (error) {
        set({ error: (error as Error).message, connectFromId: null });
      }
    },

    disconnect: (connectionId) => {
      const { spec, engine } = get();
      const issue = engine.getConnection(connectionId);
      if (!issue) return;
      rebuild(builder.disconnect(spec, connectionId), {
        init: false,
        keepSelection: true,
        message: 'Connection removed.',
      });
    },

    addNeuron: (layerId) => {
      const { spec, engine, config } = get();
      if (engine.neuronCount >= MAX_NEURONS) {
        set({ error: `Neural Lab caps the workspace at ${MAX_NEURONS} neurons to keep the 3D view readable.` });
        return;
      }
      const wasDense = engine.isFullyConnected();
      try {
        let next = builder.addNeuron(spec, layerId, 'sigmoid');
        if (wasDense) {
          // An isolated neuron learns nothing. While the network is dense, keep it
          // dense: wire the newcomer into both neighbours exactly like its siblings
          // so a single press of "add" produces a neuron that trains immediately.
          const index = builder.indexOfLayer(next, layerId);
          if (index > 0) next = builder.fullyConnectLayers(next, next.layers[index - 1].id, layerId, config.seed + index);
          if (index < next.layers.length - 1) {
            next = builder.fullyConnectLayers(next, layerId, next.layers[index + 1].id, config.seed + index + 1);
          }
        }
        rebuild(next, {
          init: false,
          keepSelection: true,
          message: wasDense
            ? 'Neuron added and wired to the neighbouring layers — it trains right away.'
            : 'Neuron added. It has no wires yet: select it and press "wire" to connect it.',
        });
      } catch (error) {
        set({ error: (error as Error).message });
      }
    },

    removeNeuron: (neuronId) => {
      const { spec, engine } = get();
      if (engine.inputNeuronIds.includes(neuronId) && engine.inputNeuronIds.length <= 1) {
        set({ error: 'The input layer needs at least one neuron.' });
        return;
      }
      try {
        const label = engine.getNeuron(neuronId)?.label ?? neuronId;
        rebuild(builder.removeNeuron(spec, neuronId), { init: false, message: `${label} removed.` });
        warnIfShapeBroke();
      } catch (error) {
        set({ error: (error as Error).message });
      }
    },

    removeSelectedNeuron: () => {
      const { selectedNeuronId } = get();
      if (!selectedNeuronId) {
        set({ error: 'Select a neuron first — click any sphere in the 3D view.' });
        return;
      }
      get().removeNeuron(selectedNeuronId);
    },

    addHiddenLayer: (size) => {
      const { spec, config, engine } = get();
      const wasDense = engine.isFullyConnected();
      try {
        let next = builder.addLayer(spec, Math.max(1, size), config.initStrategy === 'he' ? 'relu' : 'sigmoid');
        if (wasDense) {
          // The new column sits between two existing layers, so the direct links
          // between those two are removed first — otherwise inserting a layer would
          // leave a tangle of skip wires behind it.
          const insertAt = Math.max(1, spec.layers.length - 1);
          const above = spec.layers[insertAt - 1];
          const below = spec.layers[insertAt];
          if (above && below) next = builder.disconnectLayerPair(next, above.id, below.id);
          next = builder.fullyConnectAll(next, config.seed);
        }
        rebuild(next, {
          message: wasDense ? 'Hidden layer inserted and wired to both sides.' : 'Hidden layer added.',
        });
      } catch (error) {
        set({ error: (error as Error).message });
      }
    },

    removeHiddenLayer: (layerId) => {
      const { spec, engine, config } = get();
      const wasDense = engine.isFullyConnected();
      try {
        let next = builder.removeLayer(spec, layerId);
        // Close the gap the deletion leaves behind, otherwise the two neighbours end
        // up disconnected and the network silently stops propagating.
        if (wasDense) next = builder.fullyConnectAll(next, config.seed);
        rebuild(next, { message: wasDense ? 'Layer removed and its neighbours rewired.' : 'Layer removed.' });
      } catch (error) {
        set({ error: (error as Error).message });
      }
    },

    chooseTask: (datasetId) => {
      const dataset = getDataset(datasetId);
      const blueprint = TASK_BLUEPRINTS[dataset.id] ?? {
        sizes: [dataset.inputs, Math.max(2, dataset.inputs + 2), dataset.outputs],
        epochs: 800,
        learningRate: 1,
      };
      const sampleList: TrainingSample[] = dataset.samples.map((sample) => ({
        label: sample.label,
        inputs: [...sample.inputs],
        target: [...sample.target],
      }));

      let next = builder.buildLayeredSpec(
        `${dataset.name} Network (${blueprint.sizes.join('-')})`,
        blueprint.sizes,
        'sigmoid',
      );
      // The answer shape belongs to the task: sigmoid for 0/1 gates, linear for regression.
      const outputLayer = next.layers[next.layers.length - 1];
      if (outputLayer) next = builder.setLayerActivation(next, outputLayer.id, dataset.outputActivation);

      set({
        datasetId: dataset.id,
        samples: sampleList,
        inputs: [...(sampleList[0]?.inputs ?? new Array(dataset.inputs).fill(0))],
        // Switching task brings the verified defaults back, so a pick is always a working
        // starting point; only the animation speed (a viewing preference) survives.
        config: {
          ...defaultConfig,
          epochs: blueprint.epochs,
          learningRate: blueprint.learningRate,
          speed: get().config.speed,
        },
      });
      rebuild(next, {
        message: `${dataset.name} ready — ${blueprint.sizes.join('-')}, ${sampleList.length} examples. Press Start training.`,
      });
    },

    setNetworkActivation: (activation) => {
      const { spec, config } = get();
      let next = spec;
      // Input neurons just pass the value through, so only the computing layers change.
      next.layers
        .filter((layer) => layer.kind !== 'input')
        .forEach((layer) => {
          next = builder.setLayerActivation(next, layer.id, activation);
        });

      let message = `${ACTIVATIONS[activation].label} now drives every neuron.`;
      // A hard limiter has no slope, so backprop hands back the *full* error on every miss
      // (f′ = 1 by the perceptron convention). Measured on this engine the smooth-network
      // defaults overshoot: η 2.0 / momentum 0.9 solves XOR on 0 of 8 seeds, η 0.3 without
      // momentum on 8 of 8. Taming them keeps the one-screen flow honest *and* working.
      if (activation === 'step' && (config.learningRate > STEP_SAFE_LEARNING_RATE || config.momentum > 0)) {
        set({
          config: {
            ...config,
            learningRate: Math.min(config.learningRate, STEP_SAFE_LEARNING_RATE),
            momentum: 0,
          },
        });
        message += ` η → ${STEP_SAFE_LEARNING_RATE} and momentum → 0: a hard 0/1 neuron returns the whole error, so bigger values overshoot and the weights never settle.`;
      }

      rebuild(next, {
        init: false,
        keepSelection: true,
        message,
      });
    },

    setNeuronCount: (layerId, count) => {
      const { spec, config, engine } = get();
      const target = Math.max(1, Math.min(12, Math.round(count)));
      const current = builder.layerNeurons(spec, layerId).length;
      if (current === target || engine.neuronCount + (target - current) > MAX_NEURONS) {
        if (engine.neuronCount + (target - current) > MAX_NEURONS) {
          set({ error: `Neuron limit (${MAX_NEURONS}) reached.` });
        }
        return;
      }
      let next = spec;
      if (target > current) {
        for (let i = current; i < target; i += 1) next = builder.addNeuron(next, layerId, 'sigmoid');
        // Wire the new neurons into the neighbouring layers so they are trainable.
        const layers = next.layers;
        const index = builder.indexOfLayer(next, layerId);
        if (index > 0) next = builder.fullyConnectLayers(next, layers[index - 1].id, layerId, config.seed + index);
        if (index < layers.length - 1) next = builder.fullyConnectLayers(next, layerId, layers[index + 1].id, config.seed + index + 1);
      } else {
        for (let i = current; i > target; i -= 1) {
          const victims = builder.layerNeurons(next, layerId);
          next = builder.removeNeuron(next, victims[victims.length - 1].id);
        }
      }
      rebuild(next, { init: false, keepSelection: true });
      warnIfShapeBroke();
    },

    setWeight: (connectionId, weight) => {
      const { spec } = get();
      const next = builder.setWeight(spec, connectionId, weight);
      rebuild(next, { init: false, keepSelection: true });
    },

    setBias: (neuronId, bias) => {
      const { spec } = get();
      rebuild(builder.setBias(spec, neuronId, bias), { init: false, keepSelection: true });
    },

    setActivation: (neuronId, activation) => {
      const { spec } = get();
      rebuild(builder.setNeuronActivation(spec, neuronId, activation), { init: false, keepSelection: true });
    },

    setLayerActivation: (layerId, activation) => {
      const { spec } = get();
      rebuild(builder.setLayerActivation(spec, layerId, activation), { init: false, keepSelection: true });
    },

    setNeuronPosition: (neuronId, position) => {
      const { engine } = get();
      engine.setPosition(neuronId, position);
      set({ spec: engine.toSpec() });
    },

    fullyConnect: () => {
      const { spec, config } = get();
      rebuild(builder.fullyConnectAll(spec, config.seed), { message: 'Layer pairs fully connected.' });
    },

    clearLayerConnections: (layerId) => {
      const { spec } = get();
      rebuild(builder.clearLayerConnections(spec, layerId), {
        init: false,
        keepSelection: true,
        message: 'Connections touching that layer were removed.',
      });
    },

    buildNetwork: (sizes, activation, name) => {
      const clean = sizes.map((n) => Math.max(1, Math.min(12, Math.round(n)))).slice(0, 8);
      if (clean.length < 2) {
        set({ error: 'A network needs at least an input layer and an output layer.' });
        return;
      }
      const spec = builder.buildLayeredSpec(name || 'Custom Network', clean, activation);
      rebuild(spec, { message: `Built ${clean.join('–')} network.` });
    },

    renameNetwork: (name) => {
      const { engine } = get();
      engine.setName(name);
      set({ spec: engine.toSpec() });
    },

    autoLayout: () => {
      const { spec } = get();
      const gapY = spec.neurons.length > 12 ? 1.5 : 2.1;
      rebuild(builder.autoLayout(spec, { gapX: 5, gapY }), { init: false, keepSelection: true, message: 'Layout reset.' });
    },

    randomizeWeights: () => {
      const { engine, config, inputs } = get();
      engine.initializeWeights({
        seed: Math.floor(Math.random() * 1_000_000),
        strategy: config.initStrategy,
        scale: config.initScale,
        zeroBiases: true,
      });
      set({
        spec: engine.toSpec(),
        lastForward: engine.forward(inputs),
        training: { ...idleTraining, message: 'Random weights applied.' },
        session: null,
        history: [],
        rows: evaluate(engine, get().samples, config.threshold),
        weightSeries: [],
      });
    },

    setInputs: (values) => {
      const { engine } = get();
      set({ inputs: values, lastForward: engine.forward(values) });
    },

    runForward: (values) => {
      const { engine, inputs, config } = get();
      const use = values ?? inputs;
      try {
        const forward = engine.forward(use);
        set({
          lastForward: forward,
          inputs: use,
          pulseToken: get().pulseToken + 1,
          rows: evaluate(engine, get().samples, config.threshold),
          training: { ...get().training, message: `Forward pass complete → ${forward.outputs.map((o) => o.toFixed(3)).join(', ')}` },
        });
      } catch (error) {
        set({ error: (error as Error).message });
      }
    },

    patchConfig: (patch) => {
      const next = { ...get().config, ...patch };
      set({ config: next });
      const session = get().session;
      if (session) {
        // Keep the live session in sync with slider changes.
        session.configure({
          learningRate: next.learningRate,
          epochs: next.epochs,
          loss: next.loss,
          updateMode: next.updateMode,
          threshold: next.threshold,
          momentum: next.momentum,
          weightDecay: next.weightDecay,
        });
      }
    },

    startTraining: () => {
      const { spec, samples, config, engine, datasetId } = get();
      const dataset: Dataset = getDataset(datasetId);
      if (engine.inputNeuronIds.length !== dataset.inputs || engine.outputNeuronIds.length !== dataset.outputs) {
        set({
          error: `Architecture mismatch: "${dataset.name}" needs ${dataset.inputs} input and ${dataset.outputs} output neuron(s), but the network has ${engine.inputNeuronIds.length}/${engine.outputNeuronIds.length}.`,
        });
        return;
      }
      const fresh = new NeuralNetwork(spec);
      fresh.initializeWeights({
        seed: config.seed,
        strategy: config.initStrategy,
        scale: config.initScale,
        zeroBiases: true,
      });
      const session = new TrainingSession(fresh, samples, {
        learningRate: config.learningRate,
        epochs: config.epochs,
        loss: config.loss,
        updateMode: config.updateMode,
        weightDecay: config.weightDecay,
        threshold: config.threshold,
        momentum: config.momentum,
        initScale: config.initScale,
        strategy: config.initStrategy,
        seed: config.seed,
        zeroBiases: true,
        maxAttempts: XOR_CONFIG.session.maxAttempts,
        stagnationPatience: XOR_CONFIG.session.stagnationPatience,
        minImprovement: XOR_CONFIG.session.minImprovement,
        stablePassesRequired: XOR_CONFIG.session.stablePassesRequired,
        minEpochsBeforePass: XOR_CONFIG.session.minEpochsBeforePass,
        stopLoss: XOR_CONFIG.session.stopLoss,
      });
      weightTrack = buildWeightTrack(fresh);
      set({
        engine: fresh,
        session,
        spec: fresh.toSpec(),
        history: [],
        weightSeries: [],
        // What the freshly initialised network answers before a single epoch — the
        // table fills immediately and then tracks the weights as they move.
        rows: evaluate(fresh, get().samples, config.threshold),
        training: { ...idleTraining, status: 'running', message: 'Training…' },
        error: null,
      });
      startLoop();
    },

    pauseTraining: () => {
      stopLoop();
      set((s) => ({ training: { ...s.training, status: 'paused', message: 'Paused.' } }));
    },

    resumeTraining: () => {
      const { session } = get();
      if (!session) {
        get().startTraining();
        return;
      }
      if (session.isFinished) return;
      set((s) => ({ training: { ...s.training, status: 'running', message: 'Training…' } }));
      startLoop();
    },

    stopTraining: () => {
      stopLoop();
      const state = get();
      const engine = state.session?.network ?? state.engine;
      set({
        training: {
          ...state.training,
          status: 'stopped',
          message: 'Training stopped. Weights keep their last values.',
        },
        engine,
        spec: engine.toSpec(),
        lastForward: engine.forward(state.inputs),
        rows: evaluate(engine, state.samples, state.config.threshold),
      });
    },

    resetTraining: () => {
      stopLoop();
      const { engine, inputs } = get();
      engine.resetDynamics();
      get().initializeNetwork();
      set({ training: { ...idleTraining, message: 'Training reset.' }, lastForward: engine.forward(inputs) });
    },

    stepEpoch: (count = 1) => {
      const { session, training } = get();
      if (!session) {
        get().startTraining();
        const created = get().session;
        if (!created) return;
        set((s) => ({ training: { ...s.training, status: 'paused' } }));
        runChunk(count);
        return;
      }
      if (training.status === 'running') return;
      runChunk(count);
      set((s) => ({
        training: { ...s.training, status: s.training.status === 'finished' ? 'finished' : 'paused' },
      }));
    },

    finishTraining: () => {
      const { session } = get();
      if (!session) {
        get().startTraining();
      }
      stopLoop();
      const active = get().session;
      active?.run();
      const state = get();
      const engine = active?.network ?? state.engine;
      // Publish the whole run, not just the final weights: the verdict card and the
      // charts both read `history`, so "Run to completion" used to leave them empty.
      const history = active ? active.history.map((point) => point) : state.history;
      const epoch = active?.currentEpoch ?? state.training.epoch;
      set({
        engine,
        spec: engine.toSpec(),
        lastForward: engine.forward(state.inputs),
        rows: active ? active.scoreboard() : state.rows,
        history,
        weightSeries: active ? recordWeights(epoch) : state.weightSeries,
        training: {
          ...state.training,
          status: 'finished',
          epoch,
          attempt: active?.currentAttempt ?? state.training.attempt,
          loss: history.length ? history[history.length - 1].loss : state.training.loss,
          accuracy: history.length ? history[history.length - 1].accuracy : state.training.accuracy,
          converged: active?.isConverged ?? state.training.converged,
          message: active?.isConverged
            ? 'Trained: every sample is predicted on the correct side of the threshold.'
            : 'Finished without solving the task — try more epochs, another learning rate or a wider layer.',
        },
      });
    },

    exportJson: () => {
      const { spec, config, datasetId } = get();
      return JSON.stringify(
        { app: 'neural-lab', version: 1, network: spec, training: config, datasetId },
        null,
        2,
      );
    },

    importJson: (json) => {
      try {
        const parsed = JSON.parse(json) as Record<string, unknown>;
        const network = parsed.network as NetworkSpec;
        const spec = builder.parseSpec(JSON.stringify(network));
        rebuild(spec, { init: false, message: 'Network loaded from file.' });
        if (parsed.training) {
          set((s) => ({ config: { ...s.config, ...sanitizeImportedConfig(parsed.training) } }));
        }
        if (typeof parsed.datasetId === 'string') {
          if (DATASETS.some((dataset) => dataset.id === parsed.datasetId)) {
            get().loadDataset(parsed.datasetId);
          } else {
            set({ error: 'The saved dataset is not available; the network was loaded with the current dataset.' });
          }
        }
      } catch (error) {
        set({ error: (error as Error).message });
      }
    },

    saveToBrowser: () => {
      try {
        localStorage.setItem(STORAGE_KEY, get().exportJson());
        set({ notice: 'Network saved in this browser.', training: { ...get().training, message: 'Saved to this browser.' } });
      } catch (error) {
        set({ error: `Could not save: ${(error as Error).message}` });
      }
    },

    loadFromBrowser: () => {
      try {
        const raw = typeof localStorage !== 'undefined' ? localStorage.getItem(STORAGE_KEY) : null;
        if (!raw) {
          set({ error: 'No saved network in this browser.' });
          return false;
        }
        get().importJson(raw);
        return true;
      } catch (error) {
        set({ error: `Could not load: ${(error as Error).message}` });
        return false;
      }
    },

    clearMessage: () => set({ error: null, connectHint: null }),

    clearNotice: () => set({ notice: null }),

    notify: (message) => set({ notice: message }),

    loadXorChallenge: () => {
      const dataset = getDataset('xor');
      set({
        config: { ...defaultConfig },
        datasetId: dataset.id,
        samples: dataset.samples.map((s) => ({ label: s.label, inputs: [...s.inputs], target: [...s.target] })),
        inputs: [0, 1],
      });
      rebuild(builder.buildLayeredSpec('XOR Network (2-2-1)', XOR_CONFIG.layerSizes, XOR_CONFIG.activation), {
        message: 'XOR challenge network ready.',
      });
      set({
        config: { ...defaultConfig },
        datasetId: dataset.id,
        samples: dataset.samples.map((s) => ({ label: s.label, inputs: [...s.inputs], target: [...s.target] })),
      });
    },
  };
});

/** Escape hatch used by the 3D scene to know which activations are "live". */
export const selectNeuronStates = (state: LabStore): Record<string, ForwardResult['states'][string]> | null =>
  state.lastForward?.states ?? null;

export const availableActivations = ACTIVATION_NAMES;
export const availablePresets = PRESETS;
export const availableDatasets = DATASETS;
