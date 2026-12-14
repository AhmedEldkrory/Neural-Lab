import { useMemo } from 'react';
import { useLab } from '../../store/labStore';
import { ACTIVATIONS, explainForwardPass, explainNeuron, fmt, type ActivationName } from '../../engine';
import { Badge, Button, EmptyState, Panel } from '../ui/primitives';
import { Icon } from '../ui/icons';

/**
 * Beginner-friendly walkthrough built from the *actual* NeuronState produced by
 * the last real forward pass — never from canned text.
 */
export function ExplainPanel() {
  const engine = useLab((s) => s.engine);
  const selectedId = useLab((s) => s.selectedNeuronId);
  const lastForward = useLab((s) => s.lastForward);
  const threshold = useLab((s) => s.config.threshold);
  const inputs = useLab((s) => s.inputs);
  const runForward = useLab((s) => s.runForward);

  const state = selectedId && lastForward ? lastForward.states[selectedId] : undefined;
  const lines = useMemo(
    () => (state ? explainNeuron(state, threshold) : []),
    [state, threshold],
  );
  const trace = useMemo(
    () => (lastForward ? explainForwardPass(lastForward.order, lastForward.states) : []),
    [lastForward],
  );

  return (
    <Panel
      title="Step-by-step calculation"
      subtitle={state ? `${state.layerName} · ${state.label}` : 'Whole-network trace'}
      actions={
        <Button size="sm" variant="ghost" onClick={() => runForward(inputs)} title="Run the forward pass again with the current inputs and weights">
          <Icon name="reset" size={12} />
          Recompute
        </Button>
      }
    >
      {!lastForward ? (
        <EmptyState title="No forward pass yet">Press Recompute to evaluate the network with the current inputs.</EmptyState>
      ) : !state ? (
        <div className="space-y-2">
          <p className="text-[11.5px] leading-relaxed text-lab-muted">
            Nothing selected — here is the order the engine really used, computed by topologically sorting the graph.
            Click a neuron to unfold its arithmetic.
          </p>
          <ol className="space-y-1">
            {trace.map((line, index) => (
              <li key={index} className="rounded-control border border-lab-border/50 bg-lab-well px-2 py-1.5 font-mono text-[11px] tabular-nums text-lab-text">
                <span className="text-lab-muted">{index + 1}. </span>
                {line}
              </li>
            ))}
          </ol>
          <p className="rounded-control border border-lab-border/50 bg-lab-bg/50 px-2 py-1.5 font-mono text-[10.5px] tabular-nums leading-relaxed text-lab-muted">
            Outputs: {lastForward.outputs.map((value) => fmt(value, 4)).join(' · ')} — network response for inputs{' '}
            {inputs.map((value) => fmt(value, 2)).join(', ')}.
          </p>
        </div>
      ) : (
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            {/* Same hue language as the 3D scene: sage input, gold hidden, ember output. */}
            <Badge tone={state.kind === 'input' ? 'sage' : state.kind === 'output' ? 'accent' : 'gold'}>{state.kind}</Badge>
            <span className="font-mono text-[11px] tabular-nums text-lab-muted">
              inputs {inputs.map((value) => fmt(value, 2)).join(', ')}
            </span>
          </div>
          <ol className="space-y-1.5">
            {lines.map((line, index) => (
              <li key={index} className="rounded-control border border-lab-border/50 bg-lab-well px-2.5 py-2">
                <div className="label-xs text-lab-accent">{line.step}</div>
                <p className="mt-0.5 font-mono text-[11px] leading-relaxed tabular-nums text-lab-text">{line.text}</p>
              </li>
            ))}
          </ol>
          <ActivationNote name={state.activationName} />
          <p className="text-[10.5px] leading-relaxed text-lab-muted">
            {state.kind === 'input'
              ? 'Input neurons are wired straight from the dataset; they are the only neurons that never learn.'
              : `This neuron is blamed by backpropagation in proportion to δ, and each incoming weight moves opposite that gradient.`}
          </p>
          <p className="font-mono text-[10.5px] tabular-nums leading-relaxed text-lab-muted">
            Source values used: {engine.inputNeuronIds.map((id) => `${engine.getNeuron(id)?.label}=${fmt(lastForward.activations[id] ?? 0, 2)}`).join('  ')}
          </p>
        </div>
      )}
    </Panel>
  );
}

function ActivationNote({ name }: { name: ActivationName }) {
  const fn = ACTIVATIONS[name];
  return (
    <div className="rounded-control border border-lab-gold/25 bg-lab-gold/5 px-2.5 py-2">
      <div className="flex items-center gap-2">
        <span className="text-ui font-semibold text-lab-gold">{fn.label}</span>
        <span className="font-mono text-[10.5px] text-lab-muted">{fn.formula}</span>
        <span className="ml-auto font-mono text-[10px] text-lab-muted">
          range [{fn.range[0]}, {fn.range[1]}]
        </span>
      </div>
      <p className="mt-1 text-[11px] leading-relaxed text-lab-muted">{fn.description}</p>
    </div>
  );
}

export { ActivationNote };
