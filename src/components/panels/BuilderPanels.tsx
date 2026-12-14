import { useRef, useState } from 'react';
import { useLab } from '../../store/labStore';
import {
  ACTIVATION_NAMES,
  ACTIVATIONS,
  builder,
  fmt,
  type ActivationName,
  XOR_CONFIG,
} from '../../engine';
import { availableDatasets, availablePresets } from '../../store/labStore';
import { Badge, Button, EmptyState, Field, NumberField, Panel, Select, Toggle } from '../ui/primitives';
import { Icon } from '../ui/icons';
import { weightColor } from '../../lib/colors';

const ACTIVATION_OPTIONS = ACTIVATION_NAMES.map((name) => ({ value: name, label: ACTIVATIONS[name].label }));

/** Layer + neuron management: the heart of the network editor. */
export function LayerManager() {
  const spec = useLab((s) => s.spec);
  const engine = useLab((s) => s.engine);
  const addNeuron = useLab((s) => s.addNeuron);
  const removeNeuron = useLab((s) => s.removeNeuron);
  const setNeuronCount = useLab((s) => s.setNeuronCount);
  const setLayerActivation = useLab((s) => s.setLayerActivation);
  const addHiddenLayer = useLab((s) => s.addHiddenLayer);
  const removeHiddenLayer = useLab((s) => s.removeHiddenLayer);
  const clearLayerConnections = useLab((s) => s.clearLayerConnections);
  const datasetId = useLab((s) => s.datasetId);
  const fullyConnect = useLab((s) => s.fullyConnect);
  const autoLayout = useLab((s) => s.autoLayout);
  const selectNeuron = useLab((s) => s.selectNeuron);

  const [newLayerSize, setNewLayerSize] = useState(3);

  const hiddenCount = engine.hiddenLayerCount;
  const architecture = spec.layers.map((layer) => builder.layerNeurons(spec, layer.id).length).join('-');
  const datasetInputs = availableDatasets.find((dataset) => dataset.id === datasetId)?.inputs ?? '—';

  return (
    <Panel
      title="Layer manager"
      subtitle={`Architecture ${architecture} · ${hiddenCount} hidden layer(s)`}
      collapsible
      actions={
        <div className="flex gap-1.5">
          <Button size="sm" variant="ghost" onClick={autoLayout}>
            <Icon name="layers" size={12} />
            Layout
          </Button>
          <Button size="sm" variant="outline" onClick={fullyConnect}>
            <Icon name="wire" size={12} />
            Fully connect
          </Button>
        </div>
      }
    >
      <div className="space-y-2.5">
        {!engine.isFullyConnected() ? (
          <p className="flex items-start gap-2 rounded-card border border-lab-gold/30 bg-lab-gold/10 px-2.5 py-1.5 text-[11px] leading-relaxed text-lab-text">
            <Icon name="wire" size={13} className="mt-px shrink-0 text-lab-gold" />
            <span>
              Custom (manually wired) architecture. Training still works — gradients follow exactly the connections you
              created. Use <span className="font-mono">Fully connect</span> to turn every consecutive layer pair into a
              dense block.
            </span>
          </p>
        ) : (
          <p className="text-[11px] text-lab-muted">Fully connected feed-forward: every neuron reaches the next layer.</p>
        )}

        <ul className="space-y-2">
          {spec.layers.map((layer, index) => {
            const neurons = builder.layerNeurons(spec, layer.id);
            return (
              <li key={layer.id} className="rounded-card border border-lab-border/60 bg-lab-well p-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={layer.kind === 'input' ? 'sage' : layer.kind === 'output' ? 'accent' : 'gold'}>
                    {layer.kind}
                  </Badge>
                  <span className="text-[12px] font-medium text-lab-text">{layer.name}</span>
                  <span className="ml-auto font-mono text-[10px] tabular-nums text-lab-muted">{neurons.length} neurons</span>
                </div>

                <div className="mt-2 flex flex-wrap items-end gap-2">
                  {/* One-click resize: the stepper is the fastest way to shape a layer. */}
                  <div className="flex items-center gap-1 rounded-control border border-lab-border/70 bg-lab-well p-1">
                    <button
                      type="button"
                      onClick={() => setNeuronCount(layer.id, neurons.length - 1)}
                      disabled={neurons.length <= 1}
                      title={`Remove the last neuron of ${layer.name}`}
                      aria-label={`Remove a neuron from ${layer.name}`}
                      className="grid h-7 w-7 place-items-center rounded-control border border-lab-border/60 text-lab-text transition hover:border-lab-danger/50 hover:text-lab-danger disabled:cursor-not-allowed disabled:opacity-30"
                    >
                      <Icon name="minus" size={12} />
                    </button>
                    <span className="w-8 text-center font-mono text-[13px] tabular-nums text-lab-text" title={`${neurons.length} neurons`}>
                      {neurons.length}
                    </span>
                    <button
                      type="button"
                      onClick={() => addNeuron(layer.id)}
                      title={`Add a wired neuron to ${layer.name}`}
                      aria-label={`Add a neuron to ${layer.name}`}
                      className="grid h-7 w-7 place-items-center rounded-control border border-lab-border/60 text-lab-text transition hover:border-lab-accent/60 hover:text-lab-accent"
                    >
                      <Icon name="plus" size={12} />
                    </button>
                  </div>
                  <Select
                    label="Activation"
                    value={neurons[0]?.activation ?? 'sigmoid'}
                    options={ACTIVATION_OPTIONS}
                    onChange={(value) => setLayerActivation(layer.id, value as ActivationName)}
                  />
                  <Button size="sm" variant="ghost" title="Remove every wire touching this layer" onClick={() => clearLayerConnections(layer.id)}>
                    <Icon name="bolt" size={12} />
                    Cut links
                  </Button>
                  {layer.kind === 'hidden' ? (
                    <Button size="sm" variant="danger" onClick={() => removeHiddenLayer(layer.id)}>
                      <Icon name="trash" size={12} />
                      Delete layer
                    </Button>
                  ) : null}
                </div>

                <div className="mt-2 flex flex-wrap gap-1">
                  {neurons.map((neuron) => (
                    <span
                      key={neuron.id}
                      className="flex items-stretch overflow-hidden rounded-control border border-lab-border/60 bg-lab-well"
                    >
                      <button
                        type="button"
                        onClick={() => selectNeuron(neuron.id)}
                        className="px-1.5 py-0.5 font-mono text-[10px] text-lab-muted transition hover:text-lab-text"
                        title={`bias ${fmt(neuron.bias, 3)} · ${neuron.activation}`}
                      >
                        {neuron.label}
                      </button>
                      <button
                        type="button"
                        disabled={neurons.length <= 1}
                        onClick={() => removeNeuron(neuron.id)}
                        title={neurons.length > 1 ? `Delete ${neuron.label}` : `${layer.name} must keep at least one neuron`}
                        aria-label={`Delete ${neuron.label}`}
                        className="grid place-items-center border-l border-lab-border/40 px-1 text-lab-muted transition hover:bg-lab-danger/20 hover:text-lab-danger disabled:cursor-not-allowed disabled:opacity-30"
                      >
                        <Icon name="close" size={9} />
                      </button>
                    </span>
                  ))}
                </div>
                {index === 0 ? (
                  <p className="mt-1.5 text-[10px] leading-relaxed text-lab-muted">
                    Input layer mirrors the dataset width ({datasetInputs} values for the
                    selected task).
                  </p>
                ) : null}
              </li>
            );
          })}
        </ul>

        <div className="flex items-end gap-2 border-t border-lab-border/50 pt-2.5">
          <NumberField label="Neurons in the new layer" value={newLayerSize} step={1} min={1} max={12} onChange={setNewLayerSize} />
          <Button size="sm" variant="primary" onClick={() => addHiddenLayer(newLayerSize)}>
            <Icon name="plus" size={12} />
            Insert hidden layer
          </Button>
        </div>
      </div>
    </Panel>
  );
}

/**
 * The one-line builder. Floats over the 3D canvas so adding or removing a neuron
 * is one click, wherever the window or the panels happen to be.
 */
export function QuickBuilder() {
  const spec = useLab((s) => s.spec);
  const engine = useLab((s) => s.engine);
  const selectedNeuronId = useLab((s) => s.selectedNeuronId);
  const addNeuron = useLab((s) => s.addNeuron);
  const removeNeuron = useLab((s) => s.removeNeuron);
  const addHiddenLayer = useLab((s) => s.addHiddenLayer);
  const removeHiddenLayer = useLab((s) => s.removeHiddenLayer);
  const fullyConnect = useLab((s) => s.fullyConnect);
  const autoLayout = useLab((s) => s.autoLayout);

  const [pickedLayer, setPickedLayer] = useState('');

  const selectedNeuron = selectedNeuronId ? spec.neurons.find((n) => n.id === selectedNeuronId) : undefined;
  const lastHidden = [...spec.layers].reverse().find((layer) => layer.kind !== 'output');
  // Respect an explicit choice, otherwise follow whatever is selected in the scene,
  // and if there is nothing to follow land on the last hidden layer.
  const targetLayer =
    spec.layers.find((layer) => layer.id === pickedLayer) ??
    (selectedNeuron ? spec.layers.find((layer) => layer.id === selectedNeuron.layerId) : undefined) ??
    spec.layers.find((layer) => layer.kind === 'hidden') ??
    lastHidden ??
    spec.layers[0];
  const targetSize = targetLayer ? builder.layerNeurons(spec, targetLayer.id).length : 0;
  const selectedLayerSize = selectedNeuron ? builder.layerNeurons(spec, selectedNeuron.layerId).length : 0;
  const architecture = spec.layers
    .map((layer) => builder.layerNeurons(spec, layer.id).length)
    .join('-');
  // Only hidden columns are removable, so the button explains which rule is holding it back.
  const canDeleteTargetLayer = targetLayer?.kind === 'hidden';

  return (
    <div className="pointer-events-auto absolute bottom-3 left-1/2 z-20 flex max-w-[calc(100%-1.5rem)] -translate-x-1/2 flex-wrap items-center justify-center gap-1.5 rounded-card border border-lab-border bg-lab-panel/95 px-2 py-1.5 shadow-lift">
      <span className="chip font-mono" title="neurons · wires · layers">
        {architecture} · {engine.neuronCount} neurons · {engine.connectionCount} wires
      </span>

      <select
        value={targetLayer?.id ?? ''}
        onChange={(event) => setPickedLayer(event.target.value)}
        title="Which layer the add / delete buttons act on"
        className="rounded-control border border-lab-border/70 bg-lab-well px-2 py-1 font-sans text-[11.5px] text-lab-text"
      >
        {spec.layers.map((layer) => (
          <option key={layer.id} value={layer.id}>
            {layer.name}
          </option>
        ))}
      </select>

      <Button
        size="sm"
        variant="primary"
        onClick={() => targetLayer && addNeuron(targetLayer.id)}
        disabled={!targetLayer}
        title={`Adds a neuron to “${targetLayer?.name ?? '—'}”, which now holds ${targetSize} neuron(s)`}
      >
        <Icon name="plus" size={12} />
        Add neuron
      </Button>
      <Button
        size="sm"
        variant="danger"
        disabled={!selectedNeuron || selectedLayerSize <= 1}
        title={
          !selectedNeuron
            ? 'Click a sphere in the 3D view first'
            : selectedLayerSize <= 1
              ? 'A layer must keep at least one neuron'
              : `Delete the selected ${selectedNeuron.label}`
        }
        onClick={() => selectedNeuron && removeNeuron(selectedNeuron.id)}
      >
        <Icon name="trash" size={12} />
        Delete{selectedNeuron ? ` ${selectedNeuron.label}` : ''}
      </Button>

      <span className="mx-0.5 h-5 w-px bg-lab-border/70" />

      <Button size="sm" variant="outline" title="Insert a fully wired hidden layer" onClick={() => addHiddenLayer(2)}>
        <Icon name="plus" size={12} />
        Add layer
      </Button>
      <Button
        size="sm"
        variant="danger"
        disabled={!canDeleteTargetLayer}
        title={
          canDeleteTargetLayer
            ? `Delete “${targetLayer?.name}” (${targetSize} neurons) and rewire its neighbours together`
            : targetLayer?.kind === 'input'
              ? `“${targetLayer?.name}” must stay: it is what the dataset feeds in. Use the − stepper to shrink it instead.`
              : `“${targetLayer?.name}” must stay: it is the network's answer. Pick a hidden layer in the list to delete it.`
        }
        onClick={() => targetLayer && removeHiddenLayer(targetLayer.id)}
      >
        <Icon name="trash" size={12} />
        Remove layer
      </Button>
      <Button size="sm" variant="outline" title="Wire every neuron to the next layer" onClick={fullyConnect}>
        <Icon name="wire" size={12} />
        Fully connect
      </Button>
      <Button size="sm" variant="ghost" title="Spread the neurons out again" onClick={autoLayout}>
        <Icon name="layers" size={12} />
        Tidy layout
      </Button>
    </div>
  );
}


/** Presets, blank-slate builder and save / load / export / import. */
export function StructurePanel() {
  const spec = useLab((s) => s.spec);
  const engine = useLab((s) => s.engine);
  const loadPreset = useLab((s) => s.loadPreset);
  const buildNetwork = useLab((s) => s.buildNetwork);
  const renameNetwork = useLab((s) => s.renameNetwork);
  const applySpec = useLab((s) => s.applySpec);
  const saveToBrowser = useLab((s) => s.saveToBrowser);
  const loadFromBrowser = useLab((s) => s.loadFromBrowser);
  const exportJson = useLab((s) => s.exportJson);
  const importJson = useLab((s) => s.importJson);
  const loadXorChallenge = useLab((s) => s.loadXorChallenge);
  const notify = useLab((s) => s.notify);

  const [sizes, setSizes] = useState('2,2,1');
  const [activation, setActivation] = useState<ActivationName>('sigmoid');
  const [importText, setImportText] = useState('');
  const fileRef = useRef<HTMLInputElement>(null);

  const parseSizes = (raw: string): number[] =>
    raw
      .split(/[^0-9]+/)
      .filter(Boolean)
      .map((part) => Number.parseInt(part, 10))
      .filter((n) => Number.isFinite(n) && n > 0);

  return (
    <Panel title="Architecture" subtitle={spec.name} collapsible>
      <div className="space-y-3">
        <Field label="Network name">
          <input type="text" className="w-full text-[13px]" value={spec.name} onChange={(e) => renameNetwork(e.target.value)} />
        </Field>

        <div>
          <div className="label-xs mb-1.5">Presets</div>
          <div className="flex flex-wrap gap-1.5">
            {availablePresets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                onClick={() => loadPreset(preset.id)}
                title={preset.description}
                className="rounded-control border border-lab-border/70 bg-lab-well px-2 py-1 text-[11px] text-lab-text transition-colors duration-[130ms] ease-lab hover:border-lab-accent/50 hover:text-lab-text"
              >
                {preset.name}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-2 rounded-card border border-lab-border/60 bg-lab-well p-2.5">
          <div className="label-xs">Build from scratch</div>
          <Field label="Layer sizes" hint="Comma separated, e.g. 2,4,1 — first is input, last is output.">
            <input type="text" className="w-full font-mono text-[13px]" value={sizes} onChange={(e) => setSizes(e.target.value)} />
          </Field>
          <div className="flex items-end gap-2">
            <Select label="Hidden activation" value={activation} options={ACTIVATION_OPTIONS} onChange={(v) => setActivation(v as ActivationName)} />
            <Button size="sm" variant="primary" onClick={() => buildNetwork(parseSizes(sizes), activation, 'Custom Network')}>
              <Icon name="bolt" size={12} />
              Build
            </Button>
          </div>
          <p className="text-[10px] leading-relaxed text-lab-muted">
            Building replaces the network and re-initialises weights ({engine.neuronCount} neurons /{' '}
            {engine.connectionCount} connections live now).
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5 border-t border-lab-border/50 pt-2.5">
          <Button size="sm" variant="outline" onClick={saveToBrowser}>
            <Icon name="save" size={12} />
            Save
          </Button>
          <Button size="sm" variant="outline" onClick={() => loadFromBrowser()}>
            <Icon name="arrowDown" size={12} />
            Load
          </Button>
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              const blob = new Blob([exportJson()], { type: 'application/json' });
              const url = URL.createObjectURL(blob);
              const link = document.createElement('a');
              link.href = url;
              link.download = `${spec.name.replace(/\s+/g, '-').toLowerCase()}.json`;
              link.click();
              URL.revokeObjectURL(url);
              notify('Network configuration exported.');
            }}
          >
            <Icon name="arrowRight" size={12} />
            Export JSON
          </Button>
          <Button size="sm" variant="ghost" onClick={() => fileRef.current?.click()}>
            <Icon name="arrowDown" size={12} />
            Import file
          </Button>
          <Button
            size="sm"
            variant="danger"
            onClick={() => {
              applySpec(builder.autoLayout(builder.buildLayeredSpec('Empty Sandbox', [2, 2, 1], 'sigmoid'), {}), {
                message: 'Fresh 2-2-1 sandbox created.',
              });
            }}
          >
            <Icon name="reset" size={12} />
            Reset network
          </Button>
          <Button size="sm" variant="success" onClick={loadXorChallenge}>
            <Icon name="target" size={12} />
            Reload XOR default
          </Button>
          <input
            ref={fileRef}
            type="file"
            accept="application/json,.json"
            className="hidden"
            onChange={async (event) => {
              const file = event.target.files?.[0];
              if (!file) return;
              importJson(await file.text());
              event.target.value = '';
            }}
          />
        </div>

        <div className="space-y-1.5 rounded-card border border-lab-border/60 bg-lab-well p-2.5">
          <div className="label-xs">Paste configuration</div>
          <textarea
            rows={3}
            className="w-full resize-y font-mono text-[10.5px] leading-snug"
            placeholder='{"network": …}'
            value={importText}
            onChange={(e) => setImportText(e.target.value)}
          />
          <Button
            size="sm"
            variant="outline"
            disabled={!importText.trim()}
            onClick={() => {
              importJson(importText);
              setImportText('');
            }}
          >
            <Icon name="arrowDown" size={12} />
            Import pasted JSON
          </Button>
          <p className="text-[10px] text-lab-muted">
            Default XOR seed is {XOR_CONFIG.seed} with σ {XOR_CONFIG.initScale} — deterministic, so demos reproduce.
          </p>
        </div>
      </div>
    </Panel>
  );
}

/** Feed the network any input vector and read the real outputs. */
export function InputPanel() {
  const engine = useLab((s) => s.engine);
  const inputs = useLab((s) => s.inputs);
  const lastForward = useLab((s) => s.lastForward);
  const threshold = useLab((s) => s.config.threshold);
  const samples = useLab((s) => s.samples);
  const datasetId = useLab((s) => s.datasetId);
  const setInputs = useLab((s) => s.setInputs);
  const runForward = useLab((s) => s.runForward);

  const inputIds = engine.inputNeuronIds;
  if (inputIds.length === 0) {
    return (
      <Panel title="Forward propagation">
        <EmptyState title="The network has no input layer" icon="layers">
          Build or load an architecture with at least one input neuron, then feed it values here.
        </EmptyState>
      </Panel>
    );
  }

  const outputs = lastForward?.outputs ?? [];

  return (
    <Panel
      title="Forward propagation"
      subtitle="Custom inputs → live computation"
      actions={
        <Button size="sm" variant="primary" onClick={() => runForward()}>
          <Icon name="arrowRight" size={12} />
          Run
        </Button>
      }
    >
      <div className="space-y-2.5">
        <div className="space-y-1.5">
          {inputIds.map((id, index) => {
            const neuron = engine.getNeuron(id);
            const value = inputs[index] ?? 0;
            return (
              <div key={id} className="flex items-center gap-2">
                <span className="w-9 shrink-0 font-mono text-[11px] text-lab-muted">{neuron?.label ?? id}</span>
                <input
                  type="range"
                  min={-2}
                  max={2}
                  step={0.01}
                  value={value}
                  onChange={(event) => {
                    const next = [...inputs];
                    next[index] = Number(event.target.value);
                    setInputs(next);
                  }}
                />
                <input
                  type="number"
                  step={0.05}
                  className="shrink-0 font-mono text-[12px]"
                  style={{ width: 68 }}
                  value={Number(value.toFixed(2))}
                  onChange={(event) => {
                    const next = [...inputs];
                    next[index] = Number(event.target.value) || 0;
                    setInputs(next);
                  }}
                />
              </div>
            );
          })}
        </div>

        {datasetId === 'xor' ? (
          <div className="flex flex-wrap gap-1.5">
            {samples.map((sample, index) => (
              <button
                key={index}
                type="button"
                onClick={() => {
                  setInputs([...sample.inputs]);
                  runForward([...sample.inputs]);
                }}
                className="rounded-control border border-lab-border/60 bg-lab-well px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-lab-muted transition hover:border-lab-accent/50 hover:text-lab-text"
              >
                {sample.inputs.join(',')}
              </button>
            ))}
          </div>
        ) : null}

        <div className="rounded-card border border-lab-border/60 bg-lab-well p-2.5">
          <div className="label-xs mb-1">Outputs</div>
          <ul className="space-y-1">
            {engine.outputNeuronIds.map((id, index) => {
              const neuron = engine.getNeuron(id);
              const value = outputs[index] ?? 0;
              const decision = value > threshold ? 1 : 0;
              return (
                <li key={id} className="flex items-center gap-2 text-[12px]">
                  <span className="font-mono text-lab-muted">{neuron?.label ?? id}</span>
                  <span className="font-mono tabular-nums text-lab-accent">{fmt(value, 4)}</span>
                  <span className={`ml-auto inline-flex items-center gap-1 rounded-control border px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${decision ? 'border-lab-sage/35 bg-lab-sage/12 text-lab-sage' : 'border-lab-danger/35 bg-lab-danger/12 text-lab-danger'}`}>
                    <Icon name={decision ? 'check' : 'close'} size={9} />
                    {decision}
                  </span>
                </li>
              );
            })}
          </ul>
        </div>
        <p className="text-[10.5px] leading-relaxed text-lab-muted">
          Moving a slider immediately re-runs the engine; the 3D view recolours neurons by their real activation.
        </p>
      </div>
    </Panel>
  );
}

/** Compact table of every weight, useful when the workspace is too dense. */
export function WeightTable() {
  const engine = useLab((s) => s.engine);
  const setWeight = useLab((s) => s.setWeight);
  const selectConnection = useLab((s) => s.selectConnection);
  const rows = engine.connectionIds().slice(0, 60);

  if (rows.length === 0) {
    return (
      <Panel title="Weights" subtitle="No connections yet" collapsible defaultOpen={false}>
        <EmptyState title="This network has no wires" icon="wire">
          Use <span className="text-lab-text">Wire inputs → hidden → output</span> in the builder toolbar to connect
          every layer at once, or pick a neuron and drag to another one to draw a single connection.
        </EmptyState>
      </Panel>
    );
  }

  return (
    <Panel title="Weights" subtitle={`${engine.connectionCount} connections${rows.length === 60 ? ' (showing 60)' : ''}`} collapsible defaultOpen={false}>
      <div className="max-h-72 overflow-y-auto">
        <table className="w-full text-left text-[11px]">
          <thead className="sticky top-0 z-10 bg-lab-panel text-[10px] uppercase tracking-[0.16em] text-lab-muted">
            <tr>
              <th className="py-1.5 font-mono font-medium">From → To</th>
              <th className="py-1.5 font-mono font-medium">w</th>
              <th className="py-1.5 font-mono font-medium">Edit</th>
            </tr>
          </thead>
          <tbody className="font-mono tabular-nums">
            {rows.map((id) => {
              const conn = engine.getConnection(id);
              if (!conn) return null;
              const from = engine.getNeuron(conn.from);
              const to = engine.getNeuron(conn.to);
              return (
                <tr key={id} className="cursor-pointer border-t border-lab-border/40 transition-colors hover:bg-lab-raised/50" onClick={() => selectConnection(id)}>
                  <td className="py-1 text-lab-text">
                    {from?.label}
                    <span className="mx-1 text-lab-muted">→</span>
                    {to?.label}
                  </td>
                  <td className="py-1" style={{ color: weightColor(conn.weight) }}>
                    {conn.weight.toFixed(3)}
                  </td>
                  <td className="py-1">
                    <input
                      type="number"
                      step={0.05}
                      className="w-20 rounded-control bg-lab-well px-1 py-0.5 font-mono text-[11px] tabular-nums"
                      defaultValue={conn.weight}
                      onClick={(event) => event.stopPropagation()}
                      onBlur={(event) => {
                        const value = Number(event.target.value);
                        if (Number.isFinite(value)) setWeight(id, value);
                      }}
                    />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

/** Bias table with live editing (biases are as trainable as weights). */
export function BiasTable() {
  const engine = useLab((s) => s.engine);
  const spec = useLab((s) => s.spec);
  const setBias = useLab((s) => s.setBias);
  const editable = spec.neurons.filter((neuron) => engine.layerOf(neuron.id)?.kind !== 'input');

  if (editable.length === 0) {
    return (
      <Panel title="Biases" subtitle="Nothing trainable" collapsible defaultOpen={false}>
        <EmptyState title="Only input neurons so far" icon="layers">
          Biases belong to the neurons that compute. Add a hidden or output layer and each of its neurons gets one.
        </EmptyState>
      </Panel>
    );
  }

  return (
    <Panel title="Biases" subtitle={`${editable.length} trainable bias(es)`} collapsible defaultOpen={false}>
      <ul className="max-h-60 space-y-1 overflow-y-auto">
        {editable.map((neuron) => (
          <li key={neuron.id} className="flex items-center gap-2 rounded-control border border-lab-border/50 bg-lab-well px-2 py-1.5">
            <span className="font-mono text-[11px] text-lab-text">{neuron.label}</span>
            <Badge tone={neuron.activation === 'linear' ? 'gold' : 'neutral'}>{ACTIVATIONS[neuron.activation].label}</Badge>
            <input
              type="number"
              step={0.05}
              className="ml-auto w-24 rounded-control border border-lab-border/60 bg-lab-bg/60 px-1 py-0.5 text-right font-mono text-[11px] tabular-nums"
              value={Number(neuron.bias.toFixed(3))}
              onChange={(event) => {
                const value = Number(event.target.value);
                if (Number.isFinite(value)) setBias(neuron.id, value);
              }}
            />
          </li>
        ))}
      </ul>
    </Panel>
  );
}

/** Convenience switch used by the builder sidebar. */
export function ViewOptionsPanel() {
  const ui = useLab((s) => s.ui);
  const toggleUi = useLab((s) => s.toggleUi);
  const resetCamera = useLab((s) => s.resetCamera);

  const items: { key: keyof typeof ui; label: string; hint: string }[] = [
    { key: 'showNeuronLabels', label: 'Neuron labels', hint: 'Layer name + neuron id chips' },
    { key: 'showLayerLabels', label: 'Layer plates', hint: 'Floating layer headers' },
    { key: 'showWeightLabels', label: 'Weight labels', hint: 'Numbers on wires (≤24 connections)' },
    { key: 'showActivationLabels', label: 'Activation values', hint: 'Live a = f(z) under each neuron' },
    { key: 'showParticles', label: 'Signal particles', hint: 'Flow along connections' },
  ];

  return (
    <Panel title="View options" subtitle="Rendering of the workspace" collapsible>
      <div className="space-y-1.5">
        {items.map((item) => (
          <Toggle
            key={item.key}
            label={item.label}
            hint={item.hint}
            checked={Boolean(ui[item.key])}
            onChange={() => toggleUi(item.key)}
          />
        ))}
        <Button size="sm" variant="outline" className="mt-1 w-full" onClick={resetCamera}>
          <Icon name="reset" size={12} />
          Reset camera
        </Button>
      </div>
    </Panel>
  );
}
