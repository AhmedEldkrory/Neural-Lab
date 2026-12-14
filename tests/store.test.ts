import { beforeEach, describe, expect, it } from 'vitest';

/**
 * The store is the seam between the neural engine and the UI. These tests run in
 * plain Node with tiny browser stubs, and they guard the behaviour the user sees:
 * structural edits, refused connections, save/load and — importantly — that every
 * training entry point publishes the run history the charts and the verdict read.
 */
const installBrowserStubs = (): void => {
  const globals = globalThis as unknown as Record<string, unknown>;
  globals.window = {
    setTimeout: (callback: () => void, ms: number) => setTimeout(callback, ms) as unknown as number,
    clearTimeout: (handle: number) => clearTimeout(handle),
    requestAnimationFrame: (callback: () => void) => setTimeout(callback, 16) as unknown as number,
    cancelAnimationFrame: (handle: number) => clearTimeout(handle),
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    history: { replaceState: () => undefined },
    location: { hash: '', search: '' },
  };
  globals.document = {
    hidden: true,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    createElement: () => ({ getContext: () => null }),
  };
  const saved = new Map<string, string>();
  globals.localStorage = {
    getItem: (key: string) => saved.get(key) ?? null,
    setItem: (key: string, value: string) => {
      saved.set(key, value);
    },
    removeItem: (key: string) => {
      saved.delete(key);
    },
  };
};

installBrowserStubs();

const { useLab, availableDatasets } = await import('../src/store/labStore');
const { builder } = await import('../src/engine');

const state = () => useLab.getState();

describe('lab store — network editing', () => {
  beforeEach(() => {
    state().loadXorChallenge();
  });

  it('boots the 2-2-1 XOR challenge with six trainable wires', () => {
    expect(state().engine.inputNeuronIds).toHaveLength(2);
    expect(state().engine.hiddenLayerCount).toBe(1);
    expect(state().engine.outputNeuronIds).toHaveLength(1);
    expect(state().engine.connectionCount).toBe(6);
    expect(state().engine.isFullyConnected()).toBe(true);
  });

  it('adds and removes neurons without breaking the wiring', () => {
    const hiddenLayerId = state().spec.layers[1].id;
    state().addNeuron(hiddenLayerId);
    expect(state().engine.neuronCount).toBe(6);

    state().selectNeuron(builder.layerNeurons(state().spec, hiddenLayerId)[2].id);
    state().removeSelectedNeuron();
    expect(state().engine.neuronCount).toBe(5);
    expect(state().error).toBeNull();
  });

  it('inserts a hidden layer and wires it into both sides', () => {
    state().addHiddenLayer(2);

    // 2-2-1 becomes 2-2-2-1: 4 + 4 + 2 wires, and the links the new column replaces
    // are gone rather than lingering as skip connections.
    expect(state().engine.layerCount).toBe(4);
    expect(state().engine.connectionCount).toBe(10);
    expect(state().engine.isFullyConnected()).toBe(true);
    expect(state().training.message).toMatch(/wired to both sides/i);
  });

  it('wires a newly added neuron into both neighbours while the network is dense', () => {
    const hiddenLayerId = state().spec.layers[1].id;
    state().addNeuron(hiddenLayerId);

    // 2 inputs -> 3 hidden -> 1 output: the newcomer must not be a lone neuron the
    // user then has to connect by hand before it can ever train.
    expect(state().engine.connectionCount).toBe(9);
    expect(state().engine.isFullyConnected()).toBe(true);
    const fresh = builder.layerNeurons(state().spec, hiddenLayerId)[2];
    const links = state().engine.connectionsOf(fresh.id);
    expect(links.incoming).toHaveLength(2);
    expect(links.outgoing).toHaveLength(1);
    expect(state().training.message).toMatch(/wired/i);
  });

  it('leaves an added neuron unwired in a manually wired network and says so', () => {
    const hiddenLayerId = state().spec.layers[1].id;
    state().clearLayerConnections(hiddenLayerId);
    expect(state().engine.isFullyConnected()).toBe(false);

    state().addNeuron(hiddenLayerId);
    const fresh = builder.layerNeurons(state().spec, hiddenLayerId)[2];
    expect(state().engine.connectionsOf(fresh.id).incoming).toHaveLength(0);
    expect(state().training.message).toMatch(/no wires/i);
  });

  it('removes any neuron by id and warns when the dataset stops fitting', () => {
    const inputId = state().engine.inputNeuronIds[1];
    state().removeNeuron(inputId);

    expect(state().engine.inputNeuronIds).toHaveLength(1);
    expect(state().error).toMatch(/needs 2 and 1/);
    expect(state().rows).toEqual([]);
  });

  it('refuses to empty a layer and keeps the network intact', () => {
    const outputId = state().engine.outputNeuronIds[0];
    state().removeNeuron(outputId);

    expect(state().error).toMatch(/must keep at least one neuron/i);
    expect(state().engine.outputNeuronIds).toHaveLength(1);
    expect(state().engine.connectionCount).toBe(6);
  });

  it('refuses an invalid connection and explains why', () => {
    const [first, second] = state().engine.inputNeuronIds;
    state().beginConnection(first);
    state().completeConnection(second);

    expect(state().engine.connectionCount).toBe(6);
    expect(state().error).toMatch(/input neurons are sources only/i);
  });

  it('rewires the neighbours when a hidden layer is deleted from a dense network', () => {
    const hiddenLayerId = state().spec.layers[1].id;
    state().removeHiddenLayer(hiddenLayerId);

    // Deleting the middle column of a dense 2-2-1 must not leave the inputs and the
    // output floating apart: the gap is closed with real wires.
    expect(state().engine.layerCount).toBe(2);
    expect(state().engine.connectionCount).toBe(2);
    expect(state().engine.isFullyConnected()).toBe(true);
    expect(state().training.message).toMatch(/rewired/i);
  });

  it('protects the input and output layers from deletion', () => {
    const [inputLayer, , outputLayer] = state().spec.layers;
    state().removeHiddenLayer(inputLayer.id);
    expect(state().engine.layerCount).toBe(3);
    expect(state().error).toMatch(/only hidden layers/i);

    state().removeHiddenLayer(outputLayer.id);
    expect(state().engine.layerCount).toBe(3);
    expect(state().error).toMatch(/only hidden layers/i);
  });

  it('accepts a legal manual connection, including a forward skip', () => {
    const hiddenLayerId = state().spec.layers[1].id;
    state().clearLayerConnections(hiddenLayerId);
    expect(state().engine.connectionCount).toBe(0);

    const inputId = state().engine.inputNeuronIds[0];
    const outputId = state().engine.outputNeuronIds[0];
    state().beginConnection(inputId);
    state().completeConnection(outputId);

    expect(state().error).toBeNull();
    expect(state().engine.connectionCount).toBe(1);
  });

  it('edits weights and biases and reads them back from the engine', () => {
    const connectionId = state().engine.connectionIds()[0];
    state().setWeight(connectionId, 1.75);
    expect(state().engine.getConnection(connectionId)?.weight).toBeCloseTo(1.75, 10);

    const neuronId = state().engine.outputNeuronIds[0];
    state().setBias(neuronId, -0.5);
    expect(state().engine.getNeuron(neuronId)?.bias).toBeCloseTo(-0.5, 10);
  });

  it('repositions a neuron and republishes the snapshot the panels read', () => {
    const hiddenLayerId = state().spec.layers[1].id;
    const neuronId = builder.layerNeurons(state().spec, hiddenLayerId)[0].id;
    const specBefore = state().spec;
    const engineBefore = state().engine;
    const wireId = state().engine.connectionIds()[0];
    const weightBefore = state().engine.getConnection(wireId)?.weight;

    state().setNeuronPosition(neuronId, [3.5, -2.25, 1]);

    // Dragging writes through to the live engine and publishes a fresh snapshot.
    // The engine instance itself is reused on purpose (a training session holds it),
    // which is exactly why the inspector must read positions from the snapshot.
    expect(state().engine).toBe(engineBefore);
    expect(state().spec).not.toBe(specBefore);
    expect(state().engine.getNeuron(neuronId)?.position).toEqual([3.5, -2.25, 1]);
    expect(state().spec.neurons.find((n) => n.id === neuronId)?.position).toEqual([3.5, -2.25, 1]);

    // Connections and weights survive a layout change.
    expect(state().engine.connectionCount).toBe(6);
    expect(state().engine.getConnection(wireId)?.weight).toBe(weightBefore);
  });

  it('round-trips the network through its JSON export', () => {
    const connectionId = state().engine.connectionIds()[1];
    state().setWeight(connectionId, -2.25);
    const json = state().exportJson();

    state().loadXorChallenge();
    expect(state().engine.getConnection(connectionId)?.weight).not.toBeCloseTo(-2.25, 6);

    state().importJson(json);
    expect(state().engine.getConnection(connectionId)?.weight).toBeCloseTo(-2.25, 10);
    expect(state().engine.neuronCount).toBe(5);
  });

  it('survives a corrupt import instead of crashing', () => {
    state().importJson('{ this is not json');
    expect(state().error).toBeTruthy();
    expect(state().engine.neuronCount).toBe(5);
  });

  it('bounds imported training settings and ignores unknown enum and dataset values', () => {
    const network = state().spec;
    state().importJson(JSON.stringify({
      network,
      training: {
        learningRate: 99,
        epochs: -50,
        loss: 'made-up-loss',
        updateMode: 'instant',
        weightDecay: -1,
        threshold: 3,
        momentum: 2,
        initStrategy: 'mystery',
        initScale: -7,
        seed: 'not-a-number',
        speed: 0,
      },
      datasetId: 'not-a-dataset',
    }));

    expect(state().config.learningRate).toBe(8);
    expect(state().config.epochs).toBe(10);
    expect(state().config.loss).toBe('mse');
    expect(state().config.updateMode).toBe('batch');
    expect(state().config.weightDecay).toBe(0);
    expect(state().config.threshold).toBe(0.95);
    expect(state().config.momentum).toBe(0.99);
    expect(state().config.initStrategy).toBe('gaussian');
    expect(state().config.initScale).toBe(0.05);
    expect(state().config.seed).toBe(20261102);
    expect(state().config.speed).toBe(1);
    expect(state().datasetId).toBe('xor');
    expect(state().error).toMatch(/dataset is not available/i);
  });
});

describe('lab store — training runtime', () => {
  beforeEach(() => {
    state().loadXorChallenge();
  });

  it('stepEpoch advances one epoch and records it', () => {
    state().stepEpoch(1);
    expect(state().training.epoch).toBe(1);
    expect(state().history).toHaveLength(1);
    expect(state().training.status).toBe('paused');
  });

  it('run to completion publishes the whole run and a correct scoreboard', () => {
    state().finishTraining();

    const { training, history, rows } = state();
    expect(training.status).toBe('finished');
    expect(history.length).toBeGreaterThan(0);
    expect(training.epoch).toBe(history[history.length - 1].epoch);
    expect(training.loss).toBeCloseTo(history[history.length - 1].loss, 10);
    expect(rows).toHaveLength(4);
    // The verdict shown in the UI is derived from these rows only.
    expect(rows.every((row) => row.correct)).toBe(true);
    expect(training.converged).toBe(true);
  });

  it('reports an honest failure for the single-layer perceptron', () => {
    state().loadPreset('single-layer');
    state().finishTraining();

    const { training, rows, history } = state();
    expect(history.length).toBeGreaterThan(0);
    expect(training.converged).toBe(false);
    expect(rows.filter((row) => row.correct).length).toBeLessThan(4);
  });

  it('refuses to train an architecture that cannot fit the dataset', () => {
    state().buildNetwork([3, 4, 1], 'sigmoid', 'Mismatch');
    state().startTraining();

    expect(state().session).toBeNull();
    expect(state().error).toMatch(/architecture mismatch/i);
  });

  it('pause and resume keep the session alive', () => {
    state().startTraining();
    expect(state().training.status).toBe('running');

    state().pauseTraining();
    expect(state().training.status).toBe('paused');

    state().resumeTraining();
    expect(state().training.status).toBe('running');

    state().stopTraining();
    expect(state().training.status).toBe('stopped');
    expect(state().rows.length).toBeGreaterThan(0);
  });

  it('a manual forward pass fills the scoreboard from the current weights', () => {
    const before = state().pulseToken;
    state().setInputs([1, 1]);
    state().runForward();

    expect(state().lastForward?.outputs).toHaveLength(1);
    expect(state().rows).toHaveLength(4);
    expect(state().pulseToken).toBe(before + 1);
  });

  it('scores the four XOR rows the moment the challenge is loaded', () => {
    // An untrained network still has to answer, so the table shows real numbers
    // instead of an empty placeholder. The verdict, however, waits for a run.
    expect(state().history).toHaveLength(0);
    expect(state().training.status).toBe('idle');
    expect(state().rows).toHaveLength(4);
    expect(state().rows.map((row) => row.label)).toEqual(['0,0', '0,1', '1,0', '1,1']);
    expect(state().rows.every((row) => Number.isFinite(row.outputs[0]))).toBe(true);
    expect(state().rows.every((row) => row.outputs[0] >= 0 && row.outputs[0] <= 1)).toBe(true);
    // Untrained weights cannot separate XOR, so at least one row must be wrong.
    expect(state().rows.some((row) => !row.correct)).toBe(true);
  });

  it('refuses to score a dataset that does not fit the network', () => {
    const specBefore = state().spec;

    state().loadDataset('parity3');

    expect(state().error).toMatch(/expects 3 inputs/i);
    expect(state().rows).toHaveLength(0);
    expect(state().spec).toBe(specBefore);
    expect(state().samples).toHaveLength(8);

    state().loadXorChallenge();
    expect(state().rows).toHaveLength(4);
  });
});

describe('lab store — quick start (the one-screen flow)', () => {
  beforeEach(() => {
    state().loadXorChallenge();
  });

  it('starts in simple mode and switches to every control on request', () => {
    expect(state().ui.simpleMode).toBe(true);
    state().toggleUi('simpleMode');
    expect(state().ui.simpleMode).toBe(false);
  });

  it('builds a network that fits every task in the library', () => {
    for (const dataset of availableDatasets) {
      state().chooseTask(dataset.id);
      expect(state().engine.inputNeuronIds).toHaveLength(dataset.inputs);
      expect(state().engine.outputNeuronIds).toHaveLength(dataset.outputs);
      expect(state().engine.isFullyConnected()).toBe(true);
      expect(state().samples).toHaveLength(dataset.samples.length);
      expect(state().inputs).toHaveLength(dataset.inputs);
      // The scoreboard is repopulated immediately and no shape warning is raised.
      expect(state().rows).toHaveLength(dataset.samples.length);
      expect(state().error).toBeNull();
    }
  });

  it('gives separable gates a plain perceptron and XOR the hidden layer it needs', () => {
    state().chooseTask('and');
    expect(state().engine.layerCount).toBe(2);
    expect(state().engine.connectionCount).toBe(2);
    expect(state().config.epochs).toBe(300);

    state().chooseTask('xor');
    expect(state().engine.layerCount).toBe(3);
    expect(state().engine.connectionCount).toBe(6);
    expect(state().config.epochs).toBe(1200);
    expect(state().config.learningRate).toBe(2);
    expect(state().training.message).toMatch(/XOR ready/);
  });

  it('matches the output activation to the kind of answer the task expects', () => {
    state().chooseTask('regression');
    const outputId = state().engine.outputNeuronIds[0];
    expect(state().engine.getNeuron(outputId)?.activation).toBe('linear');
  });

  it('switches the activation of the whole network in one move, weights intact', () => {
    const connectionId = state().engine.connectionIds()[0];
    const weightBefore = state().engine.getConnection(connectionId)?.weight;

    state().setNetworkActivation('tanh');

    const computing = state().spec.neurons.filter((n) => state().engine.layerOf(n.id)?.kind !== 'input');
    expect(computing.every((n) => n.activation === 'tanh')).toBe(true);
    const inputs = state().spec.neurons.filter((n) => n.layerId === state().spec.layers[0].id);
    expect(inputs.every((n) => n.activation === 'sigmoid')).toBe(true);
    expect(state().engine.getConnection(connectionId)?.weight).toBe(weightBefore);
    expect(state().training.message).toMatch(/tanh/i);
  });

  it('takes any real number as an input, not only the 0/1 the dataset uses', () => {
    state().chooseTask('xor');
    state().setInputs([0.2, 8]);
    expect(state().inputs).toEqual([0.2, 8]);
    expect(state().lastForward?.outputs.every((value) => Number.isFinite(value))).toBe(true);

    state().setInputs([-3, 0]);
    expect(state().inputs).toEqual([-3, 0]);
    // The evaluation table still mirrors the dataset, which is what the verdict is computed on.
    expect(state().rows.map((row) => row.inputs.join(','))).toEqual(['0,0', '0,1', '1,0', '1,1']);
  });

  it('solves XOR and AND from the task picker alone, with no other setup', () => {
    state().chooseTask('and');
    state().finishTraining();
    expect(state().rows.every((row) => row.correct)).toBe(true);

    state().chooseTask('xor');
    state().finishTraining();
    expect(state().training.converged).toBe(true);
    expect(state().rows.every((row) => row.correct)).toBe(true);
  }, 30000);

  it('switching to the binary Step activation tames η and still solves XOR', () => {
    state().chooseTask('xor');
    expect(state().config.learningRate).toBe(2);

    state().setNetworkActivation('step');

    // A hard limiter passes the full error back, so the smooth-network defaults overshoot: the
    // store brings η down to the measured step-safe value and drops momentum entirely.
    expect(state().config.learningRate).toBeLessThanOrEqual(0.3);
    expect(state().config.momentum).toBe(0);
    expect(state().training.message).toMatch(/Step \(0 \/ 1\)/);
    const computing = state().spec.neurons.filter((n) => state().engine.layerOf(n.id)?.kind !== 'input');
    expect(computing.every((n) => n.activation === 'step')).toBe(true);

    state().finishTraining();
    expect(state().training.converged).toBe(true);
    expect(state().rows.every((row) => row.correct)).toBe(true);
    // No fuzzy probabilities left anywhere: every answer is exactly 0 or 1.
    for (const row of state().rows) {
      for (const value of row.outputs) expect([0, 1]).toContain(value);
    }
  }, 30000);
});
