import type { NeuronState } from './types';

export interface ExplanationLine {
  /** Short label shown on the left. */
  step: string;
  /** Formula or plain sentence. */
  text: string;
  /** Numeric result of the step, when relevant. */
  value?: number;
}

export const fmt = (value: number, digits = 4): string => {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 1e-4 || abs > 1e6)) return value.toExponential(2);
  return value.toFixed(digits);
};

/**
 * Turn a real `NeuronState` (produced by an actual forward pass) into a
 * beginner-friendly, step-by-step walkthrough of that neuron's arithmetic.
 */
export function explainNeuron(state: NeuronState, decisionThreshold = 0.5): ExplanationLine[] {
  const lines: ExplanationLine[] = [];

  if (state.kind === 'input') {
    lines.push({
      step: '1. Input neuron',
      text: `Input neurons do not compute anything: they simply hold the value coming from the dataset. ${state.label} = ${fmt(
        state.activation,
        2,
      )}.`,
      value: state.activation,
    });
    lines.push({
      step: '2. Broadcast',
      text: 'This value is multiplied by the weight of every wire leaving the neuron, one copy per connection.',
    });
    return lines;
  }

  if (state.contributions.length === 0) {
    lines.push({
      step: '1. No inputs',
      text: `${state.label} has no incoming connections, so its weighted sum is 0 and only the bias matters. Connect a source neuron to give it a signal.`,
    });
  } else {
    lines.push({
      step: '1. Multiply each input by its weight',
      text: state.contributions
        .map((c) => `${fmt(c.value, 3)} × ${fmt(c.weight, 3)} = ${fmt(c.term, 3)}`)
        .join('   |   '),
    });
    lines.push({
      step: '2. Sum them (Σ wᵢxᵢ)',
      text: `Σ wᵢxᵢ = ${fmt(state.weightedSum)}`,
      value: state.weightedSum,
    });
  }

  lines.push({
    step: '3. Add the bias',
    text: `z = Σ wᵢxᵢ + b = ${fmt(state.weightedSum)} + (${fmt(state.bias)}) = ${fmt(state.preActivation)}`,
    value: state.preActivation,
  });

  lines.push({
    step: `4. Apply ${state.activationName}`,
    text: `a = f(z) = f(${fmt(state.preActivation)}) = ${fmt(state.activation)}`,
    value: state.activation,
  });

  if (state.kind === 'output') {
    const predicted = state.activation >= decisionThreshold ? 1 : 0;
    lines.push({
      step: '5. Read the answer',
      text: `With a decision threshold of ${fmt(decisionThreshold, 2)}, ${state.label} = ${fmt(
        state.activation,
        3,
      )} is interpreted as ${predicted}.`,
      value: predicted,
    });
  } else {
    lines.push({
      step: '5. Pass it on',
      text: `${state.label} sends ${fmt(state.activation)} along every outgoing wire.`,
      value: state.activation,
    });
  }

  if (state.delta !== 0) {
    lines.push({
      step: 'Backprop error δ',
      text: `δ = ${fmt(state.delta, 6)} — how much this neuron is blamed for the current error. Its incoming weights are pushed by −learningRate × δ × (input value).`,
      value: state.delta,
    });
  }

  return lines;
}

/** Compact textual trace of a full forward pass, layer by layer. */
export function explainForwardPass(order: string[], states: Record<string, NeuronState>): string[] {
  return order.map((id) => {
    const s = states[id];
    return `${s.layerName} · ${s.label}: z=${fmt(s.preActivation, 3)} → a=${fmt(s.activation, 3)}`;
  });
}
