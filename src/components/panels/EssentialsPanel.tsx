import { useEffect, useState, type ReactNode } from 'react';
import { useLab, availableDatasets } from '../../store/labStore';
import { ACTIVATIONS, ACTIVATION_NAMES, type ActivationName, fmt } from '../../engine';
import { AnimatedNumber, Badge, Button, NumberField, Panel, ProgressBar, Select } from '../ui/primitives';
import { Icon } from '../ui/icons';
import { formatPercent, PALETTE } from '../../lib/colors';

/**
 * The lab in one card: choose a task, feed it inputs, nudge a weight, set the
 * activation and the epoch budget, press Train. Every control here writes through
 * the same store actions the dedicated pages use, so nothing is a second, softer
 * copy of the simulator — it is the same network, seen from the front desk.
 */
export function EssentialsPanel() {
  const spec = useLab((s) => s.spec);
  const engine = useLab((s) => s.engine);
  const datasetId = useLab((s) => s.datasetId);
  const samples = useLab((s) => s.samples);
  const inputs = useLab((s) => s.inputs);
  const config = useLab((s) => s.config);
  const training = useLab((s) => s.training);
  const history = useLab((s) => s.history);
  const lastForward = useLab((s) => s.lastForward);
  const simpleMode = useLab((s) => s.ui.simpleMode);

  const chooseTask = useLab((s) => s.chooseTask);
  const setNetworkActivation = useLab((s) => s.setNetworkActivation);
  const setInputs = useLab((s) => s.setInputs);
  const setWeight = useLab((s) => s.setWeight);
  const setBias = useLab((s) => s.setBias);
  const patchConfig = useLab((s) => s.patchConfig);
  const startTraining = useLab((s) => s.startTraining);
  const pauseTraining = useLab((s) => s.pauseTraining);
  const resumeTraining = useLab((s) => s.resumeTraining);
  const resetTraining = useLab((s) => s.resetTraining);
  const toggleUi = useLab((s) => s.toggleUi);

  const dataset = availableDatasets.find((item) => item.id === datasetId) ?? availableDatasets[0];
  // 0/1 tasks get click-friendly switches; continuous ones keep their real range.
  const isBinary = (values: number[]) => values.every((value) => value === 0 || value === 1);
  const allInputs = samples.flatMap((sample) => sample.inputs);
  const allTargets = samples.flatMap((sample) => sample.target);
  const binaryTask = allInputs.length > 0 && isBinary(allInputs) && isBinary(allTargets);
  // The 0/1 chips are a shortcut for the gates; the slider has to cover whatever the user types.
  const inputMin = binaryTask ? 0 : Math.min(0, ...allInputs, ...inputs);
  const inputMax = binaryTask ? 1 : Math.max(1, ...allInputs, ...inputs);

  const computingNeurons = spec.neurons.filter((neuron) => engine.layerOf(neuron.id)?.kind !== 'input');
  const activationsInUse = Array.from(new Set(computingNeurons.map((neuron) => neuron.activation)));
  const networkActivation = activationsInUse.length === 1 ? activationsInUse[0] : 'mixed';

  const running = training.status === 'running';
  const progress = config.epochs > 0 ? Math.min(1, training.epoch / config.epochs) : 0;
  const outputs = engine.outputNeuronIds.map((id) => {
    const neuron = engine.getNeuron(id);
    const value = lastForward?.states[id]?.activation ?? 0;
    return { id, label: neuron?.label ?? id, value, answer: value >= config.threshold ? 1 : 0 };
  });

  return (
    <Panel
      title="Quick start"
      subtitle={`${dataset.name} · ${engine.neuronCount} neurons · ${engine.connectionCount} wires`}
      actions={
        <Button size="sm" variant="ghost" onClick={() => toggleUi('simpleMode')} title="Show every hyper-parameter: momentum, loss, update mode, initialisation, seed, threshold, speed.">
          <Icon name={simpleMode ? 'sliders' : 'eye'} size={11} />
          {simpleMode ? 'Show all controls' : 'Show fewer controls'}
        </Button>
      }
    >
      <div className="space-y-3.5">
        <div>
          <StepHeading index={1} title="Choose a task" hint="the network is rebuilt to fit it" />
          <div className="flex flex-wrap gap-1.5">
            {availableDatasets.map((item) => {
              const active = item.id === dataset.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => chooseTask(item.id)}
                  title={item.description}
                  aria-pressed={active}
                  className={`inline-flex items-center gap-1.5 rounded-control border px-2.5 py-1 text-[11.5px] transition-colors duration-[130ms] ${
                    active
                      ? 'border-lab-accent/60 bg-lab-accent/12 text-lab-text'
                      : 'border-lab-border/70 bg-lab-well text-lab-muted hover:border-lab-border-strong hover:text-lab-text'
                  }`}
                >
                  <span className={`h-1.5 w-1.5 rounded-full ${active ? 'bg-lab-accent' : 'bg-lab-border'}`} />
                  {item.name}
                </button>
              );
            })}
          </div>
        </div>

        <div className="grid gap-2.5 sm:grid-cols-[130px_minmax(0,1fr)_auto] sm:items-end">
          <NumberField
            label={<StepLabel index={2} title="Epochs" />}
            value={config.epochs}
            step={50}
            min={50}
            max={20000}
            onChange={(value) => patchConfig({ epochs: Math.max(10, Math.round(value)) })}
          />
          <Select
            label={<StepLabel index={3} title="Activation function" />}
            value={networkActivation}
            options={[
              ...(networkActivation === 'mixed' ? [{ value: 'mixed', label: 'mixed (set per neuron)' }] : []),
              ...ACTIVATION_NAMES.map((name) => ({ value: name, label: ACTIVATIONS[name].label })),
            ]}
            onChange={(value) => {
              if (value !== 'mixed') setNetworkActivation(value as ActivationName);
            }}
          />
          <div className="flex gap-1.5">
            {running ? (
              <Button size="sm" variant="outline" onClick={pauseTraining}>
                <Icon name="pause" size={11} />
                Pause
              </Button>
            ) : (
              <Button size="sm" variant="primary" onClick={training.status === 'paused' && history.length ? resumeTraining : startTraining}>
                <Icon name="play" size={11} />
                {training.status === 'paused' && history.length ? 'Resume' : 'Train'}
              </Button>
            )}
            <Button size="sm" variant="ghost" onClick={resetTraining} title="Reset the run" aria-label="Reset the run">
              <Icon name="reset" size={12} />
            </Button>
          </div>
        </div>

        <div className="space-y-1.5 rounded-card border border-lab-border/60 bg-lab-well px-2.5 py-2">
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span className="font-mono tabular-nums text-lab-muted">
              epoch <span className="text-lab-text">{training.epoch}</span> / {config.epochs}
            </span>
            <span className="font-mono tabular-nums text-lab-accent">
              loss <AnimatedNumber value={training.loss} format={(v) => v.toFixed(5)} />
            </span>
            <Badge tone={training.converged ? 'sage' : running ? 'accent' : training.status === 'finished' ? 'gold' : 'neutral'}>
              {training.converged ? 'solved' : `${training.status} · ${formatPercent(training.accuracy)}`}
            </Badge>
          </div>
          <ProgressBar value={progress} tone={training.converged ? 'sage' : 'accent'} busy={running} />
          {training.message ? <p className="text-[10.5px] leading-relaxed text-lab-muted">{training.message}</p> : null}
        </div>

        <div className="grid gap-3 md:grid-cols-2">
          <div className="min-w-0 space-y-2 rounded-card border border-lab-border/60 bg-lab-well p-2.5">
            <StepHeading index={4} title="Inputs" hint="type any number, or tap 0 / 1" />
            {inputs.map((value, index) => (
              <div key={`input-${index}`} className="flex items-center gap-2">
                <span className="w-10 shrink-0 font-mono text-[10.5px] uppercase tracking-[0.16em] text-lab-muted">
                  {dataset.headers[index] ?? `x${index}`}
                </span>
                {binaryTask ? (
                  <div className="flex gap-1">
                    {[0, 1].map((option) => (
                      <button
                        key={option}
                        type="button"
                        onClick={() => setInputs(inputs.map((current, i) => (i === index ? option : current)))}
                        aria-pressed={value === option}
                        className={`h-7 w-9 rounded-control border font-mono text-[12px] tabular-nums transition-colors duration-[130ms] ${
                          value === option
                            ? 'border-lab-accent/60 bg-lab-accent/15 text-lab-text'
                            : 'border-lab-border/70 bg-lab-well text-lab-muted hover:border-lab-border-strong'
                        }`}
                      >
                        {option}
                      </button>
                    ))}
                  </div>
                ) : (
                  <input
                    type="range"
                    className="flex-1"
                    min={inputMin}
                    max={inputMax}
                    step={0.05}
                    value={value}
                    onChange={(event) =>
                      setInputs(inputs.map((current, i) => (i === index ? Number(event.target.value) : current)))
                    }
                  />
                )}
                <InputValueField
                  value={value}
                  onCommit={(next) => setInputs(inputs.map((current, i) => (i === index ? next : current)))}
                />
              </div>
            ))}
            <div className="flex flex-wrap items-center gap-1.5 border-t border-lab-border/40 pt-2 text-[11px]">
              <span className="label-xs">output</span>
              {outputs.map((output) => (
                <span
                  key={output.id}
                  className={`rounded-control border px-1.5 py-0.5 font-mono tabular-nums ${
                    binaryTask
                      ? output.answer === 1
                        ? 'border-lab-sage/40 bg-lab-sage/8 text-lab-sage'
                        : 'border-lab-border/70 bg-lab-well text-lab-dim'
                      : 'border-lab-accent/40 bg-lab-accent/8 text-lab-accent'
                  }`}
                >
                  {output.label} {fmt(output.value, 4)}
                  {binaryTask ? <span className="ml-1 opacity-80">⇒ {output.answer}</span> : null}
                </span>
              ))}
            </div>
          </div>

          <div className="min-w-0 space-y-2 rounded-card border border-lab-border/60 bg-lab-well p-2.5">
            <StepHeading index={5} title="Weights and biases" hint="editing one stops the current run" />
            <ul className="max-h-[168px] space-y-1 overflow-y-auto pr-1">
              {engine.connectionIds().map((id) => {
                const connection = engine.getConnection(id);
                if (!connection) return null;
                const from = engine.getNeuron(connection.from);
                const to = engine.getNeuron(connection.to);
                const positive = connection.weight >= 0;
                return (
                  <li key={id} className="flex items-center gap-2">
                    <span className="w-20 shrink-0 truncate font-mono text-[10.5px] text-lab-muted">
                      {from?.label}→{to?.label}
                    </span>
                    <input
                      type="number"
                      className="w-[92px] shrink-0 px-1.5 py-1 text-[11.5px]"
                      step={0.05}
                      value={Number.isFinite(connection.weight) ? Number(connection.weight.toFixed(3)) : 0}
                      onChange={(event) => {
                        const next = Number(event.target.value);
                        if (Number.isFinite(next)) setWeight(id, next);
                      }}
                    />
                    {/* Signed magnitude meter: sage right for positive, ember right for negative. */}
                    <span className="relative h-1.5 flex-1 overflow-hidden rounded-full bg-lab-well shadow-well">
                      <span className="absolute left-1/2 top-0 h-full w-px bg-lab-border" />
                      <span
                        className="absolute top-0 h-full rounded-full"
                        style={{
                          width: `${Math.min(50, Math.abs(connection.weight) * 12.5)}%`,
                          left: positive ? '50%' : undefined,
                          right: positive ? undefined : '50%',
                          background: positive ? PALETTE.positive : PALETTE.negative,
                          opacity: 0.75,
                        }}
                      />
                    </span>
                  </li>
                );
              })}
              {computingNeurons.length > 0 ? (
                <li className="flex flex-wrap items-center gap-1.5 border-t border-lab-border/40 pt-2">
                  <span className="font-mono text-[10.5px] uppercase tracking-[0.16em] text-lab-muted">biases</span>
                  {computingNeurons.map((neuron) => (
                    <label key={neuron.id} className="flex items-center gap-1 font-mono text-[10.5px] text-lab-muted">
                      {neuron.label}
                      <input
                        type="number"
                        className="w-[82px] px-1.5 py-1 text-[11px]"
                        step={0.05}
                        value={Number.isFinite(neuron.bias) ? Number(neuron.bias.toFixed(3)) : 0}
                        onChange={(event) => {
                          const next = Number(event.target.value);
                          if (Number.isFinite(next)) setBias(neuron.id, next);
                        }}
                      />
                    </label>
                  ))}
                </li>
              ) : null}
            </ul>
          </div>
        </div>
      </div>
    </Panel>
  );
}

/* -------------------------------------------------------------------------- */

/** The numbered step marker that gives the quick-start card its reading order. */
function StepLabel({ index, title }: { index: number; title: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className="grid h-[15px] w-[15px] place-items-center rounded-[3px] border border-lab-accent/40 bg-lab-accent/10 font-mono text-[9px] text-lab-accent">
        {index}
      </span>
      {title}
    </span>
  );
}

function StepHeading({ index, title, hint }: { index: number; title: string; hint?: ReactNode }) {
  return (
    <div className="mb-1.5 flex flex-wrap items-center gap-x-2 gap-y-1">
      <span className="label-xs">
        <StepLabel index={index} title={title} />
      </span>
      {hint ? <span className="text-[10.5px] text-lab-muted">— {hint}</span> : null}
    </div>
  );
}

/**
 * A freely typed input value — 0.2, 8, −3, whatever the user has in mind. The 0/1 chips are only a
 * shortcut for the gates, so this field is always present. It keeps its own text state so typing
 * "0." or "-" is not fought by the store's re-render, and commits on every parseable keystroke so
 * the 3D view and the output chip stay live.
 */
function InputValueField({ value, onCommit }: { value: number; onCommit: (next: number) => void }) {
  const [text, setText] = useState(String(value));

  useEffect(() => {
    // Follow the store when something else moved this number: a task pick, a slider, a preset.
    if (Number(text) !== value) setText(String(value));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);

  return (
    <input
      type="number"
      step={0.1}
      title="Type any value — the network accepts any real number"
      className="w-[78px] shrink-0 px-1.5 py-1 text-[11.5px]"
      value={text}
      onChange={(event) => {
        const raw = event.target.value;
        setText(raw);
        const next = Number(raw);
        if (raw.trim() !== '' && Number.isFinite(next)) onCommit(next);
      }}
      onBlur={() => setText(String(value))}
    />
  );
}
