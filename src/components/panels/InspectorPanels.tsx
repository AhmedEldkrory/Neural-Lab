import { useMemo, useState } from 'react';
import { useLab } from '../../store/labStore';
import {
  ACTIVATION_NAMES,
  ACTIVATIONS,
  fmt,
  type ActivationName,
  type NeuronSpec,
} from '../../engine';
import { Badge, Button, EmptyState, NumberField, Panel, Select, Slider } from '../ui/primitives';
import { Icon } from '../ui/icons';
import { formatNumber, weightColor } from '../../lib/colors';

const ACTIVATION_OPTIONS = ACTIVATION_NAMES.map((name) => ({
  value: name,
  label: ACTIVATIONS[name].label,
}));

/** Same hue language as the 3D scene: sage input, gold hidden, ember output. */
const kindTone = (kind: 'input' | 'hidden' | 'output') =>
  kind === 'input' ? 'sage' : kind === 'output' ? 'accent' : 'gold';

export function NeuronInspector() {
  const engine = useLab((s) => s.engine);
  const spec = useLab((s) => s.spec);
  const selectedId = useLab((s) => s.selectedNeuronId);
  const lastForward = useLab((s) => s.lastForward);
  const connectFromId = useLab((s) => s.connectFromId);
  const threshold = useLab((s) => s.config.threshold);

  const selectNeuron = useLab((s) => s.selectNeuron);
  const selectConnection = useLab((s) => s.selectConnection);
  const beginConnection = useLab((s) => s.beginConnection);
  const cancelConnection = useLab((s) => s.cancelConnection);
  const completeConnection = useLab((s) => s.completeConnection);
  const setBias = useLab((s) => s.setBias);
  const setActivation = useLab((s) => s.setActivation);
  const addNeuron = useLab((s) => s.addNeuron);
  const removeSelectedNeuron = useLab((s) => s.removeSelectedNeuron);
  const removeHiddenLayer = useLab((s) => s.removeHiddenLayer);
  const disconnect = useLab((s) => s.disconnect);
  const autoLayout = useLab((s) => s.autoLayout);

  const [targetId, setTargetId] = useState('');

  // Read the neuron out of the published snapshot rather than the engine itself:
  // dragging a neuron updates its position in place for smoothness, and only the
  // snapshot is guaranteed to be a fresh reference the UI can react to.
  const neuron = selectedId ? spec.neurons.find((candidate) => candidate.id === selectedId) : undefined;
  const state = neuron && lastForward ? lastForward.states[neuron.id] : undefined;
  const links = neuron ? engine.connectionsOf(neuron.id) : { incoming: [], outgoing: [] };
  const layer = neuron ? engine.layerOf(neuron.id) : undefined;

  const allowedTargets = useMemo(() => {
    if (!neuron) return [] as NeuronSpec[];
    return engine
      .neuronIds()
      .map((id) => engine.getNeuron(id))
      .filter((candidate): candidate is NeuronSpec => Boolean(candidate))
      .filter((candidate) => engine.validateConnection(neuron.id, candidate.id) === null);
  }, [engine, neuron]);

  if (!neuron) {
    return (
      <Panel title="Neuron inspector" subtitle="Nothing selected">
        <EmptyState title="Click a neuron in the 3D workspace" icon="target">
          The inspector then shows this neuron's live bias, activation function, connections and the exact
          arithmetic it performed on the last forward pass.
        </EmptyState>
      </Panel>
    );
  }

  const kind = layer?.kind ?? 'hidden';
  // A layer may never become empty, so the delete affordances are disabled on the
  // last remaining neuron rather than throwing at the engine.
  const siblings = spec.neurons.filter((candidate) => candidate.layerId === neuron.layerId).length;
  const canRemove = siblings > 1;

  return (
    <Panel
      title={
        <span className="flex items-center gap-2">
          <span className="font-mono">{neuron.label}</span>
          <Badge tone={kindTone(kind)}>{kind}</Badge>
        </span>
      }
      subtitle={`${layer?.name ?? '—'} · id ${neuron.id}`}
      actions={
        <div className="flex items-center gap-1">
          <Button
            size="sm"
            variant="outline"
            className="px-2"
            title={`Add a neuron to ${layer?.name ?? 'this layer'}`}
            aria-label={`Add a neuron to ${layer?.name ?? 'this layer'}`}
            onClick={() => addNeuron(neuron.layerId)}
          >
            <Icon name="plus" size={12} />
          </Button>
          <Button
            size="sm"
            variant="danger"
            className="px-2"
            title={canRemove ? `Delete ${neuron.label}` : `${layer?.name ?? 'This layer'} must keep at least one neuron`}
            aria-label={`Delete ${neuron.label}`}
            disabled={!canRemove}
            onClick={removeSelectedNeuron}
          >
            <Icon name="trash" size={12} />
          </Button>
          {kind === 'hidden' && layer ? (
            <Button
              size="sm"
              variant="danger"
              title={`Delete the whole “${layer.name}” layer (${siblings} neurons) and rewire its neighbours together`}
              onClick={() => removeHiddenLayer(layer.id)}
            >
              <Icon name="trash" size={12} />
              Layer
            </Button>
          ) : null}
          <Button size="sm" variant="ghost" onClick={() => selectNeuron(null)}>
            Clear
          </Button>
        </div>
      }
    >
      <div className="space-y-3">
        <div className="grid grid-cols-2 gap-2 rounded-card border border-lab-border/60 bg-lab-well p-2.5">
          <LiveCell label="Bias b" value={fmt(neuron.bias, 4)} />
          <LiveCell label="Activation" value={ACTIVATIONS[neuron.activation].label} />
          <LiveCell label="Weighted sum Σwx" value={state ? fmt(state.weightedSum, 4) : '—'} />
          <LiveCell label="z = Σwx + b" value={state ? fmt(state.preActivation, 4) : '—'} />
          <LiveCell label="a = f(z)" value={state ? fmt(state.activation, 4) : '—'} accent />
          <LiveCell label="Error δ" value={state && state.delta !== 0 ? fmt(state.delta, 4) : '—'} />
        </div>

        {kind !== 'input' ? (
          <div className="grid grid-cols-2 gap-2.5">
            <NumberField label="Bias" value={neuron.bias} step={0.05} onChange={(value) => setBias(neuron.id, value)} />
            <Select
              label="Activation fn"
              value={neuron.activation}
              options={ACTIVATION_OPTIONS}
              onChange={(value) => setActivation(neuron.id, value as ActivationName)}
            />
          </div>
        ) : (
          <p className="rounded-card border border-lab-border/60 bg-lab-well px-2.5 py-2 text-[11px] leading-relaxed text-lab-muted">
            Input neurons are the interface to the data: they simply publish the value you feed them (here{' '}
            <span className="font-mono text-lab-text">{state ? fmt(state.activation, 3) : '—'}</span>) and have no weights or bias of
            their own.
          </p>
        )}

        <div>
          <div className="label-xs mb-1">
            Incoming ({links.incoming.length})
          </div>
          {links.incoming.length === 0 ? (
            <p className="text-[11px] text-lab-muted">No inputs — this neuron only uses its bias.</p>
          ) : (
            <ul className="space-y-1">
              {links.incoming.map((conn) => {
                const from = engine.getNeuron(conn.from);
                const signal = lastForward?.activations[conn.from] ?? 0;
                return (
                  <li key={conn.id} className="flex items-center gap-2 rounded-control border border-lab-border/50 bg-lab-well pr-1.5 text-lab-text transition hover:border-lab-border-strong">
                    <button
                      type="button"
                      onClick={() => selectConnection(conn.id)}
                      className="flex min-w-0 flex-1 items-center gap-2 py-1.5 pl-2 text-left"
                      title="Inspect this connection"
                    >
                      <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: weightColor(conn.weight) }} />
                      <span className="min-w-0 truncate font-mono text-[11px]">{from?.label ?? conn.from}</span>
                      <span className="truncate text-[10px] text-lab-muted">× {formatNumber(signal, 2)}</span>
                      <span className="ml-auto shrink-0 font-mono text-[11px] tabular-nums" style={{ color: weightColor(conn.weight) }}>
                        {formatNumber(conn.weight, 3)}
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => disconnect(conn.id)}
                      className="grid h-5 w-5 shrink-0 place-items-center rounded-control border border-lab-border/60 text-lab-muted transition hover:border-lab-danger/60 hover:text-lab-danger"
                      title="Disconnect"
                      aria-label={`Disconnect input ${from?.label ?? conn.from}`}
                    >
                      <Icon name="close" size={10} />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <div>
          <div className="label-xs mb-1">Outgoing ({links.outgoing.length})</div>
          {links.outgoing.length === 0 ? (
            <p className="text-[11px] text-lab-muted">
              {kind === 'output' ? 'Output layer — nothing downstream, as expected.' : 'This neuron currently sends no signal.'}
            </p>
          ) : (
            <ul className="space-y-1">
              {links.outgoing.map((conn) => {
                const to = engine.getNeuron(conn.to);
                return (
                  <li key={conn.id} className="flex items-center gap-2 rounded-control border border-lab-border/50 bg-lab-well pr-1.5">
                    <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: weightColor(conn.weight) }} />
                    <span className="min-w-0 truncate font-mono text-[11px] text-lab-text">
                      <Icon name="arrowRight" size={10} className="mr-1 inline align-[-1.5px] text-lab-muted" />
                      {to?.label ?? conn.to}
                    </span>
                    <span className="ml-auto shrink-0 font-mono text-[11px] tabular-nums" style={{ color: weightColor(conn.weight) }}>
                      {formatNumber(conn.weight, 3)}
                    </span>
                    <button
                      type="button"
                      onClick={() => disconnect(conn.id)}
                      className="grid h-5 w-5 shrink-0 place-items-center rounded-control border border-lab-border/60 text-lab-muted transition hover:border-lab-danger/60 hover:text-lab-danger"
                      title="Disconnect"
                      aria-label={`Disconnect output ${to?.label ?? conn.to}`}
                    >
                      <Icon name="close" size={10} />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <div className="space-y-2 rounded-card border border-lab-border/60 bg-lab-well p-2.5">
          <div className="label-xs">Manual wiring</div>
          {connectFromId === neuron.id ? (
            <div className="flex items-center gap-2">
              <p className="flex flex-1 items-start gap-2 text-[11px] leading-snug text-lab-gold">
                <Icon name="wire" size={13} className="mt-px shrink-0" />
                Click the target neuron in the 3D view to finish the connection.
              </p>
              <Button size="sm" variant="ghost" onClick={cancelConnection}>
                Cancel
              </Button>
            </div>
          ) : (
            <div className="flex gap-2">
              <Button size="sm" variant="outline" onClick={() => beginConnection(neuron.id)} disabled={kind === 'output'}>
                <Icon name="wire" size={12} />
                Connect from here
              </Button>
              <Select
                value={targetId}
                options={[{ value: '', label: 'pick target…' }, ...allowedTargets.map((n) => ({ value: n.id, label: n.label }))]}
                onChange={setTargetId}
              />
              <Button
                size="sm"
                variant="primary"
                disabled={!targetId}
                onClick={() => {
                  completeConnection(targetId);
                  setTargetId('');
                }}
              >
                <Icon name="check" size={12} />
                Wire
              </Button>
            </div>
          )}
          <p className="text-[10px] leading-relaxed text-lab-muted">
            Only {allowedTargets.length} neuron{allowedTargets.length === 1 ? '' : 's'} can receive a signal from{' '}
            {neuron.label}: connections backwards, within a layer, or into the input layer are rejected (with a reason)
            because they would break the feed-forward order.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 border-t border-lab-border/50 pt-2.5">
          <Button size="sm" variant="danger" onClick={removeSelectedNeuron} disabled={!canRemove}>
            <Icon name="trash" size={12} />
            Delete this neuron
          </Button>
          <Button size="sm" variant="ghost" onClick={autoLayout}>
            <Icon name="layers" size={12} />
            Re-layout
          </Button>
          <span className="ml-auto font-mono text-[10px] tabular-nums text-lab-muted">
            x {neuron.position[0].toFixed(1)} · y {neuron.position[1].toFixed(1)} · z {neuron.position[2].toFixed(1)}
          </span>
        </div>
        {kind === 'output' ? (
          <p className="text-[10.5px] leading-relaxed text-lab-muted">
            Decision: output &gt; {threshold.toFixed(2)} means <span className="font-mono text-lab-sage">1</span>, otherwise{' '}
            <span className="font-mono text-lab-danger">0</span>.
          </p>
        ) : null}
      </div>
    </Panel>
  );
}

function LiveCell({ label, value, accent = false }: { label: string; value: string; accent?: boolean }) {
  return (
    <div className="min-w-0">
      <div className="label-xs truncate text-[9.5px] tracking-[0.14em]">{label}</div>
      <div className={`truncate font-mono text-[13px] tabular-nums ${accent ? 'text-lab-accent' : 'text-lab-text'}`}>{value}</div>
    </div>
  );
}

export function ConnectionInspector() {
  const engine = useLab((s) => s.engine);
  const selectedId = useLab((s) => s.selectedConnectionId);
  const lastForward = useLab((s) => s.lastForward);
  const lastGradients = useLab((s) => s.lastGradients);
  const setWeight = useLab((s) => s.setWeight);
  const disconnect = useLab((s) => s.disconnect);
  const selectNeuron = useLab((s) => s.selectNeuron);

  const connection = selectedId ? engine.getConnection(selectedId) : undefined;
  if (!connection) return null;

  const from = engine.getNeuron(connection.from);
  const to = engine.getNeuron(connection.to);
  const signal = lastForward?.activations[connection.from] ?? 0;
  const gradient = lastGradients?.weights[connection.id];

  return (
    <Panel
      title="Connection inspector"
      subtitle={`${from?.label ?? connection.from} → ${to?.label ?? connection.to}`}
      actions={
        <Button size="sm" variant="ghost" onClick={() => selectNeuron(null)}>
          Close
        </Button>
      }
    >
      <div className="space-y-3">
        <div className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full" style={{ background: weightColor(connection.weight) }} />
          {/* Sage = excitatory, ember = inhibitory: the same pair the 3D wires use. */}
          <Badge tone={connection.weight >= 0 ? 'sage' : 'accent'}>
            {connection.weight >= 0 ? 'excitatory' : 'inhibitory'}
          </Badge>
          <span className="ml-auto font-mono text-[11px] text-lab-muted">id {connection.id}</span>
        </div>

        <NumberField
          label="Weight w"
          value={connection.weight}
          step={0.05}
          onChange={(value) => setWeight(connection.id, value)}
          hint="Positive weights amplify the incoming signal, negative weights oppose it. Width and colour in the 3D view follow this value."
        />
        <Slider
          label="Fine adjust"
          value={Math.max(-6, Math.min(6, connection.weight))}
          min={-6}
          max={6}
          step={0.05}
          onChange={(value) => setWeight(connection.id, value)}
          format={(value) => value.toFixed(2)}
        />

        <dl className="grid grid-cols-2 gap-2 rounded-card border border-lab-border/60 bg-lab-well p-2.5 text-[11px]">
          <div>
            <dt className="label-xs text-[9.5px] tracking-[0.14em]">Signal in</dt>
            <dd className="font-mono tabular-nums text-lab-text">{fmt(signal, 4)}</dd>
          </div>
          <div>
            <dt className="label-xs text-[9.5px] tracking-[0.14em]">Contribution</dt>
            <dd className="font-mono tabular-nums text-lab-accent">{fmt(signal * connection.weight, 4)}</dd>
          </div>
          <div className="col-span-2">
            <dt className="label-xs text-[9.5px] tracking-[0.14em]">∂Loss/∂w (batch gradient)</dt>
            <dd className="font-mono tabular-nums text-lab-text">{gradient === undefined ? 'run a forward pass to compute' : fmt(gradient, 5)}</dd>
          </div>
        </dl>

        <Button size="sm" variant="danger" onClick={() => disconnect(connection.id)}>
          <Icon name="trash" size={12} />
          Disconnect these neurons
        </Button>
      </div>
    </Panel>
  );
}

/** Two dropdowns that explain *why* a candidate connection is legal or not. */
export function ConnectionValidator() {
  const engine = useLab((s) => s.engine);
  const spec = useLab((s) => s.spec);
  const completeConnection = useLab((s) => s.completeConnection);
  const selectConnection = useLab((s) => s.selectConnection);

  const [fromId, setFromId] = useState(spec.neurons[0]?.id ?? '');
  const [toId, setToId] = useState(spec.neurons[1]?.id ?? '');

  const options = spec.neurons.map((n) => ({ value: n.id, label: `${n.label}` }));
  const issue = fromId && toId && fromId !== toId ? engine.validateConnection(fromId, toId) : null;
  const fromLabel = spec.neurons.find((n) => n.id === fromId)?.label ?? fromId;
  const toLabel = spec.neurons.find((n) => n.id === toId)?.label ?? toId;

  return (
    <Panel title="Connection checker" subtitle="Try a pair and read the verdict">
      <div className="space-y-2.5">
        <div className="grid grid-cols-2 gap-2">
          <Select label="From" value={fromId} options={options} onChange={setFromId} />
          <Select label="To" value={toId} options={options} onChange={setToId} />
        </div>
        {fromId === toId ? (
          <p className="flex items-start gap-2 rounded-card border border-lab-gold/30 bg-lab-gold/10 px-2.5 py-2 text-[11px] text-lab-text">
            <Icon name="info" size={13} className="mt-px shrink-0 text-lab-gold" />
            Pick two different neurons.
          </p>
        ) : issue ? (
          <div className="flex items-start gap-2 rounded-card border border-lab-danger/30 bg-lab-danger/10 px-2.5 py-2 text-[11px] leading-relaxed">
            <Icon name="alert" size={13} className="mt-px shrink-0 text-lab-danger" />
            <p>
              <span className="font-mono text-[10px] text-lab-danger">{issue.code}</span>
              <br />
              <span className="text-lab-text">{issue.message}</span>
            </p>
          </div>
        ) : (
          <div className="space-y-2 rounded-card border border-lab-sage/30 bg-lab-sage/10 px-2.5 py-2">
            <p className="flex items-start gap-2 text-[11px] leading-relaxed text-lab-text">
              <Icon name="check" size={13} className="mt-px shrink-0 text-lab-sage" />
              <span>
                Allowed: <span className="font-mono">{fromLabel}</span> → <span className="font-mono">{toLabel}</span>{' '}
                keeps the graph feed-forward, so backpropagation can still order the neurons.
              </span>
            </p>
            <Button
              size="sm"
              variant="success"
              onClick={() => {
                completeConnection(toId);
                selectConnection(`${fromId}~${toId}`);
              }}
            >
              <Icon name="wire" size={12} />
              Create connection
            </Button>
          </div>
        )}
      </div>
    </Panel>
  );
}
