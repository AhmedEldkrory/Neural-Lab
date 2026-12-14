import { hashSeed } from './random';
import type {
  ActivationName,
  ConnectionSpec,
  LayerKind,
  LayerSpec,
  NetworkSpec,
  NeuronSpec,
  ValidationIssue,
} from './types';

/** Pure helpers that edit a NetworkSpec. No React, no Three.js, no side effects. */

export const LAYER_PREFIX: Record<LayerKind, string> = { input: 'I', hidden: 'H', output: 'O' };

export const layerDisplayName = (kind: LayerKind, hiddenIndex: number): string =>
  kind === 'input' ? 'Input Layer' : kind === 'output' ? 'Output Layer' : `Hidden ${hiddenIndex}`;

const uniqueId = (base: string, taken: Set<string>): string => {
  if (!taken.has(base)) return base;
  let i = 1;
  while (taken.has(`${base}_${i}`)) i += 1;
  return `${base}_${i}`;
};

/**
 * Re-number labels inside every layer so the UI stays readable after edits
 * (I0, I1, H0 …) and keeps ids stable where possible.
 */
export function relabel(spec: NetworkSpec): NetworkSpec {
  const neurons: NeuronSpec[] = [];
  spec.layers.forEach((layer) => {
    const members = spec.neurons.filter((n) => n.layerId === layer.id);
    members.forEach((n, index) => {
      neurons.push({ ...n, label: `${LAYER_PREFIX[layer.kind]}${index}` });
    });
  });
  // Keep original ordering of any neuron not covered above (defensive).
  spec.neurons.forEach((n) => {
    if (!neurons.some((m) => m.id === n.id)) neurons.push(n);
  });
  return { ...spec, neurons };
}

/** Round to 3 decimals and normalise -0 to 0 so serialisation is byte-stable. */
const num = (value: number): number => Number(value.toFixed(3)) || 0;

/**
 * Position neurons as vertical columns spaced along X, with a mild Z arc so the
 * graph reads as a three-dimensional object instead of a flat diagram.
 */
export function autoLayout(spec: NetworkSpec, options?: { gapX?: number; gapY?: number }): NetworkSpec {
  const gapX = options?.gapX ?? 5;
  const gapY = options?.gapY ?? 2.3;
  const layerCount = Math.max(1, spec.layers.length);
  const neurons = spec.neurons.map((n) => ({ ...n }));

  spec.layers.forEach((layer, layerIndex) => {
    const members = neurons.filter((n) => n.layerId === layer.id);
    members.forEach((n, i) => {
      const x = (layerIndex - (layerCount - 1) / 2) * gapX;
      const y = (i - (members.length - 1) / 2) * gapY;
      const z = -Math.cos(((layerIndex / Math.max(1, layerCount - 1)) - 0.5) * Math.PI) * 1.1;
      n.position = [num(x), num(y), num(z)];
    });
  });

  return { ...spec, neurons };
}

/** Create a fresh layered network, fully connected between consecutive layers. */
export function buildLayeredSpec(
  name: string,
  layerSizes: number[],
  activation: ActivationName = 'sigmoid',
): NetworkSpec {
  const layers: LayerSpec[] = [];
  const neurons: NeuronSpec[] = [];
  const connections: ConnectionSpec[] = [];
  let hiddenSeen = 0;

  layerSizes.forEach((size, layerIndex) => {
    const kind: LayerKind = layerIndex === 0 ? 'input' : layerIndex === layerSizes.length - 1 ? 'output' : 'hidden';
    if (kind === 'hidden') hiddenSeen += 1;
    const id = uniqueId(kind === 'hidden' ? `hidden-${hiddenSeen}` : kind, new Set(layers.map((l) => l.id)));
    layers.push({ id, name: layerDisplayName(kind, hiddenSeen), kind });

    for (let i = 0; i < size; i += 1) {
      neurons.push({
        id: uniqueId(`${id}:${i}`, new Set(neurons.map((n) => n.id))),
        layerId: id,
        label: `${LAYER_PREFIX[kind]}${i}`,
        bias: 0,
        activation,
        position: [0, 0, 0],
      });
    }
  });

  // Full connectivity between consecutive layers.
  for (let layerIndex = 1; layerIndex < layers.length; layerIndex += 1) {
    const sources = neurons.filter((n) => n.layerId === layers[layerIndex - 1].id);
    const targets = neurons.filter((n) => n.layerId === layers[layerIndex].id);
    targets.forEach((target) => {
      sources.forEach((source) => {
        connections.push({ id: `${source.id}~${target.id}`, from: source.id, to: target.id, weight: 0 });
      });
    });
  }

  return autoLayout(relabel({ name, layers, neurons, connections }));
}

export const findLayer = (spec: NetworkSpec, layerId: string): LayerSpec | undefined =>
  spec.layers.find((l) => l.id === layerId);

export const layerNeurons = (spec: NetworkSpec, layerId: string): NeuronSpec[] =>
  spec.neurons.filter((n) => n.layerId === layerId);

export const indexOfLayer = (spec: NetworkSpec, layerId: string): number =>
  spec.layers.findIndex((l) => l.id === layerId);

/** Validate a candidate connection directly on a spec (no engine instance needed). */
export function validateSpecConnection(spec: NetworkSpec, fromId: string, toId: string): ValidationIssue | null {
  const from = spec.neurons.find((n) => n.id === fromId);
  const to = spec.neurons.find((n) => n.id === toId);
  if (!from || !to) return { code: 'unknown-neuron', message: 'Select two existing neurons to connect.' };
  if (fromId === toId) return { code: 'self-connection', message: 'A neuron cannot connect to itself.' };

  const fromLayer = findLayer(spec, from.layerId);
  const toLayer = findLayer(spec, to.layerId);
  if (!fromLayer || !toLayer) return { code: 'missing-layer', message: 'One of the neurons has no layer.' };

  const fromRank = indexOfLayer(spec, from.layerId);
  const toRank = indexOfLayer(spec, to.layerId);

  if (toLayer.kind === 'input') {
    return { code: 'input-receives', message: 'Input neurons take their value from the dataset, never from another neuron.' };
  }
  if (fromLayer.kind === 'output') {
    return { code: 'output-emits', message: 'Output neurons are the end of the signal path.' };
  }
  if (fromRank === toRank) {
    return { code: 'reverse-layer', message: 'Lateral connections within one layer are not part of this feed-forward engine.' };
  }
  if (fromRank > toRank) {
    return {
      code: 'reverse-layer',
      message: `Signals must flow forward: "${fromLayer.name}" is after "${toLayer.name}".`,
    };
  }
  if (spec.connections.some((c) => c.from === fromId && c.to === toId)) {
    return { code: 'duplicate', message: 'These neurons are already connected.' };
  }
  if (createsCycle(spec, fromId, toId)) {
    return { code: 'cycle', message: 'That link would loop back on itself (feedback is not supported).' };
  }
  return null;
}

function createsCycle(spec: NetworkSpec, fromId: string, toId: string): boolean {
  const stack = [toId];
  const seen = new Set<string>();
  while (stack.length) {
    const id = stack.pop() as string;
    if (id === fromId) return true;
    if (seen.has(id)) continue;
    seen.add(id);
    spec.connections.filter((c) => c.from === id).forEach((c) => stack.push(c.to));
  }
  return false;
}

export function connectNeurons(spec: NetworkSpec, fromId: string, toId: string, weight = 0.5): NetworkSpec {
  const issue = validateSpecConnection(spec, fromId, toId);
  if (issue) throw new Error(issue.message);
  return {
    ...spec,
    connections: [...spec.connections, { id: `${fromId}~${toId}`, from: fromId, to: toId, weight }],
  };
}

export function disconnect(spec: NetworkSpec, connectionId: string): NetworkSpec {
  return { ...spec, connections: spec.connections.filter((c) => c.id !== connectionId) };
}

export function setWeight(spec: NetworkSpec, connectionId: string, weight: number): NetworkSpec {
  if (!Number.isFinite(weight)) return spec;
  return { ...spec, connections: spec.connections.map((c) => (c.id === connectionId ? { ...c, weight } : c)) };
}

export function setBias(spec: NetworkSpec, neuronId: string, bias: number): NetworkSpec {
  if (!Number.isFinite(bias)) return spec;
  return { ...spec, neurons: spec.neurons.map((n) => (n.id === neuronId ? { ...n, bias } : n)) };
}

export function setNeuronActivation(spec: NetworkSpec, neuronId: string, activation: ActivationName): NetworkSpec {
  return { ...spec, neurons: spec.neurons.map((n) => (n.id === neuronId ? { ...n, activation } : n)) };
}

export function setLayerActivation(spec: NetworkSpec, layerId: string, activation: ActivationName): NetworkSpec {
  return {
    ...spec,
    neurons: spec.neurons.map((n) => (n.layerId === layerId ? { ...n, activation } : n)),
  };
}

export function setNeuronPosition(spec: NetworkSpec, neuronId: string, position: [number, number, number]): NetworkSpec {
  return { ...spec, neurons: spec.neurons.map((n) => (n.id === neuronId ? { ...n, position } : n)) };
}

export function addNeuron(spec: NetworkSpec, layerId: string, activation: ActivationName): NetworkSpec {
  const layer = findLayer(spec, layerId);
  if (!layer) throw new Error('Unknown layer.');
  const id = uniqueId(`${layerId}:${layerNeurons(spec, layerId).length}`, new Set(spec.neurons.map((n) => n.id)));
  const neuron: NeuronSpec = { id, layerId, label: '', bias: 0, activation, position: [0, 0, 0] };
  return autoLayout(relabel({ ...spec, neurons: [...spec.neurons, neuron] }), { gapX: 5, gapY: 1.9 });
}

export function removeNeuron(spec: NetworkSpec, neuronId: string): NetworkSpec {
  const neuron = spec.neurons.find((n) => n.id === neuronId);
  if (!neuron) throw new Error('Unknown neuron.');
  const siblings = layerNeurons(spec, neuron.layerId);
  if (siblings.length <= 1) {
    throw new Error(`"${findLayer(spec, neuron.layerId)?.name}" must keep at least one neuron.`);
  }
  return autoLayout(
    relabel({
      ...spec,
      neurons: spec.neurons.filter((n) => n.id !== neuronId),
      connections: spec.connections.filter((c) => c.from !== neuronId && c.to !== neuronId),
    }),
    { gapX: 5, gapY: 1.9 },
  );
}

export function addLayer(spec: NetworkSpec, size: number, activation: ActivationName, afterLayerId?: string): NetworkSpec {
  const hiddenCount = spec.layers.filter((l) => l.kind === 'hidden').length;
  const insertAt = afterLayerId ? indexOfLayer(spec, afterLayerId) + 1 : Math.max(1, spec.layers.length - 1);
  const id = uniqueId(`hidden-${hiddenCount + 1}`, new Set(spec.layers.map((l) => l.id)));
  const layer: LayerSpec = { id, name: layerDisplayName('hidden', hiddenCount + 1), kind: 'hidden' };
  const neurons: NeuronSpec[] = [];
  for (let i = 0; i < Math.max(1, size); i += 1) {
    neurons.push({
      id: uniqueId(`${id}:${i}`, new Set([...spec.neurons.map((n) => n.id), ...neurons.map((n) => n.id)])),
      layerId: id,
      label: `H${i}`,
      bias: 0,
      activation,
      position: [0, 0, 0],
    });
  }
  const layers = [...spec.layers];
  layers.splice(Math.min(insertAt, layers.length - 1), 0, layer);
  return autoLayout(relabel({ ...spec, layers, neurons: [...spec.neurons, ...neurons] }), { gapX: 4.2, gapY: 1.9 });
}

export function removeLayer(spec: NetworkSpec, layerId: string): NetworkSpec {
  const layer = findLayer(spec, layerId);
  if (!layer) throw new Error('Unknown layer.');
  if (layer.kind !== 'hidden') throw new Error('Only hidden layers can be deleted.');
  // Deleting the last hidden layer is allowed on purpose: it turns the workspace
  // into a single-layer perceptron, which is the network that cannot solve XOR.
  const removedNeurons = new Set(layerNeurons(spec, layerId).map((n) => n.id));
  return autoLayout(
    relabel({
      ...spec,
      layers: spec.layers.filter((l) => l.id !== layerId),
      neurons: spec.neurons.filter((n) => n.layerId !== layerId),
      connections: spec.connections.filter((c) => !removedNeurons.has(c.from) && !removedNeurons.has(c.to)),
    }),
    { gapX: 4.6, gapY: 2.1 },
  );
}

/**
 * Drop every wire that runs straight from one layer into another. Used when a new
 * column is inserted between two layers: the links it now replaces would otherwise
 * linger as unintended skip connections.
 */
export function disconnectLayerPair(spec: NetworkSpec, fromLayerId: string, toLayerId: string): NetworkSpec {
  const sources = new Set(layerNeurons(spec, fromLayerId).map((n) => n.id));
  const targets = new Set(layerNeurons(spec, toLayerId).map((n) => n.id));
  return {
    ...spec,
    connections: spec.connections.filter((c) => !(sources.has(c.from) && targets.has(c.to))),
  };
}

/** Connect every neuron of `fromLayerId` to every neuron of `toLayerId`. */
export function fullyConnectLayers(
  spec: NetworkSpec,
  fromLayerId: string,
  toLayerId: string,
  weightSeed = 1,
): NetworkSpec {
  const sources = layerNeurons(spec, fromLayerId);
  const targets = layerNeurons(spec, toLayerId);
  const existing = new Set(spec.connections.map((c) => `${c.from}~${c.to}`));
  const rng = seededUnit(weightSeed);
  const added: ConnectionSpec[] = [];
  targets.forEach((target) => {
    sources.forEach((source) => {
      const id = `${source.id}~${target.id}`;
      if (existing.has(id)) return;
      added.push({ id, from: source.id, to: target.id, weight: Number((rng() * 2 - 1).toFixed(4)) });
    });
  });
  return { ...spec, connections: [...spec.connections, ...added] };
}

export function fullyConnectAll(spec: NetworkSpec, weightSeed = 1): NetworkSpec {
  let next = spec;
  for (let i = 1; i < spec.layers.length; i += 1) {
    next = fullyConnectLayers(next, spec.layers[i - 1].id, spec.layers[i].id, weightSeed + i);
  }
  return next;
}

export function clearLayerConnections(spec: NetworkSpec, layerId: string): NetworkSpec {
  const ids = new Set(layerNeurons(spec, layerId).map((n) => n.id));
  return { ...spec, connections: spec.connections.filter((c) => !ids.has(c.from) && !ids.has(c.to)) };
}

function seededUnit(seed: number): () => number {
  let state = hashSeed(String(seed)) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Parse + sanity-check a saved network file. Throws with a readable message. */
export function parseSpec(json: string): NetworkSpec {
  const data = JSON.parse(json) as Partial<NetworkSpec>;
  if (!data || !Array.isArray(data.layers) || !Array.isArray(data.neurons) || !Array.isArray(data.connections)) {
    throw new Error('This file is not a valid Neural Lab network.');
  }
  const neuronIds = new Set(data.neurons.map((n) => n.id));
  const layerIds = new Set(data.layers.map((l) => l.id));
  data.neurons.forEach((n) => {
    if (!layerIds.has(n.layerId)) throw new Error(`Neuron "${n.id}" points at a missing layer.`);
  });
  data.connections.forEach((c) => {
    if (!neuronIds.has(c.from) || !neuronIds.has(c.to)) throw new Error(`Connection ${c.from}→${c.to} is dangling.`);
  });
  const spec: NetworkSpec = {
    name: typeof data.name === 'string' ? data.name : 'Loaded network',
    layers: data.layers,
    neurons: data.neurons.map((n) => ({
      ...n,
      activation: n.activation ?? 'sigmoid',
      bias: Number.isFinite(n.bias) ? n.bias : 0,
      position: Array.isArray(n.position) && n.position.length === 3 ? n.position : [0, 0, 0],
    })),
    connections: data.connections.map((c) => ({ ...c, weight: Number.isFinite(c.weight) ? c.weight : 0 })),
  };
  if (!spec.layers.some((l) => l.kind === 'input')) throw new Error('Network has no input layer.');
  if (!spec.layers.some((l) => l.kind === 'output')) throw new Error('Network has no output layer.');
  return spec;
}
