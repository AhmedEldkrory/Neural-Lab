import { useMemo } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { useLab } from '../../store/labStore';
import { availableDatasets, availablePresets } from '../../store/labStore';
import { XOR_CONFIG, fmt, type LossName, type UpdateMode, type InitStrategy } from '../../engine';
import { Badge, Button, EmptyState, NumberField, Panel, ProgressBar, Select, Slider, Stat, AnimatedNumber, EASE } from '../ui/primitives';
import { Icon } from '../ui/icons';
import { formatNumber, formatPercent } from '../../lib/colors';

/** Start / pause / resume / stop / reset / single-step + animation speed. */
export function TrainingControls({ compact = false }: { compact?: boolean }) {
  const training = useLab((s) => s.training);
  const config = useLab((s) => s.config);
  const history = useLab((s) => s.history);
  const startTraining = useLab((s) => s.startTraining);
  const pauseTraining = useLab((s) => s.pauseTraining);
  const resumeTraining = useLab((s) => s.resumeTraining);
  const stopTraining = useLab((s) => s.stopTraining);
  const resetTraining = useLab((s) => s.resetTraining);
  const stepEpoch = useLab((s) => s.stepEpoch);
  const finishTraining = useLab((s) => s.finishTraining);
  const patchConfig = useLab((s) => s.patchConfig);

  const progress = config.epochs > 0 ? Math.min(1, training.epoch / config.epochs) : 0;
  const running = training.status === 'running';
  const finished = training.status === 'finished';

  return (
    <Panel
      title="Training controls"
      subtitle="Real backpropagation, one epoch at a time"
      actions={
        <Badge tone={training.converged ? 'sage' : running ? 'accent' : finished ? 'gold' : 'neutral'}>
          {training.converged ? 'solved' : training.status}
        </Badge>
      }
    >
      <div className="space-y-3">
        <div className="flex flex-wrap gap-1.5">
          {running ? (
            <Button size="sm" variant="outline" onClick={pauseTraining}>
              <Icon name="pause" size={12} />
              Pause
            </Button>
          ) : (
            <Button size="sm" variant="primary" onClick={training.status === 'paused' && history.length ? resumeTraining : startTraining}>
              <Icon name="play" size={12} />
              {training.status === 'paused' && history.length ? 'Resume' : 'Start training'}
            </Button>
          )}
          <Button size="sm" variant="outline" onClick={() => stepEpoch(1)} disabled={running} title="Run exactly one epoch, then stop">
            <Icon name="arrowRight" size={12} />
            Step 1 epoch
          </Button>
          <Button size="sm" variant="ghost" onClick={() => stepEpoch(10)} disabled={running} title="Run 10 epochs">
            +10
          </Button>
          <Button size="sm" variant="ghost" onClick={() => stepEpoch(50)} disabled={running} title="Run 50 epochs">
            +50
          </Button>
          <Button size="sm" variant="danger" onClick={stopTraining} disabled={!running}>
            <Icon name="stop" size={12} />
            Stop
          </Button>
          <Button size="sm" variant="ghost" onClick={resetTraining} title="Reset the run">
            <Icon name="reset" size={12} />
            Reset
          </Button>
          <Button size="sm" variant="ghost" onClick={finishTraining} disabled={running || finished}>
            <Icon name="bolt" size={12} />
            Run to completion
          </Button>
        </div>

        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-mono tabular-nums text-lab-muted">
              epoch <span className="text-lab-text">{training.epoch}</span> / {config.epochs}
            </span>
            <AnimatedNumber
              className="font-mono text-[11px] text-lab-accent"
              value={training.loss}
              format={(value) => formatNumber(value, 5)}
            />
          </div>
          <ProgressBar value={progress} tone={training.converged ? 'sage' : 'accent'} busy={running} />
          <div className="flex items-center justify-between font-mono text-[10px] tabular-nums text-lab-muted">
            <span>accuracy {formatPercent(training.accuracy)}</span>
            <span>{history.length} epochs recorded</span>
          </div>
        </div>

        <Slider
          label="Training speed"
          value={config.speed}
          min={1}
          max={60}
          step={1}
          onChange={(value) => patchConfig({ speed: value })}
          format={(value) => `${value.toFixed(0)} ep/f`}
          hint="Epochs executed per animation frame. Lower values make the signal animation readable."
        />

        {!compact ? (
          <AnimatePresence initial={false}>
            {training.message ? (
              <motion.p
                key={training.message}
                initial={{ opacity: 0, y: -4 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.18, ease: EASE }}
                className="rounded-card border border-lab-border/60 bg-lab-well px-2.5 py-1.5 text-[11px] leading-relaxed text-lab-muted"
              >
                {training.message}
                {training.attempt > 1 ? (
                  <span className="ml-1 font-mono text-lab-gold">attempt {training.attempt}</span>
                ) : null}
              </motion.p>
            ) : null}
          </AnimatePresence>
        ) : null}
      </div>
    </Panel>
  );
}

const LOSS_OPTIONS: { value: LossName; label: string }[] = [
  { value: 'mse', label: 'Mean Squared Error' },
  { value: 'bce', label: 'Binary Cross Entropy' },
];

const MODE_OPTIONS: { value: UpdateMode; label: string }[] = [
  { value: 'batch', label: 'Batch gradient descent' },
  { value: 'online', label: 'Online / stochastic' },
];

const STRATEGY_OPTIONS: { value: InitStrategy; label: string }[] = [
  { value: 'gaussian', label: 'Gaussian (σ = scale)' },
  { value: 'xavier', label: 'Xavier / Glorot' },
  { value: 'he', label: 'He' },
  { value: 'uniform', label: 'Uniform (±scale)' },
];

/** Dataset choice plus every hyper-parameter the engine honours. */
export function TrainingConfigPanel() {
  const config = useLab((s) => s.config);
  const datasetId = useLab((s) => s.datasetId);
  const samples = useLab((s) => s.samples);
  const engine = useLab((s) => s.engine);
  const loadDataset = useLab((s) => s.loadDataset);
  const patchConfig = useLab((s) => s.patchConfig);
  const initializeNetwork = useLab((s) => s.initializeNetwork);
  const loadPreset = useLab((s) => s.loadPreset);

  const dataset = availableDatasets.find((item) => item.id === datasetId) ?? availableDatasets[0];
  const mismatch =
    engine.inputNeuronIds.length !== dataset.inputs || engine.outputNeuronIds.length !== dataset.outputs;

  return (
    <Panel title="Training configuration" subtitle={`${dataset.name} · ${samples.length} samples`} collapsible>
      <div className="space-y-3">
        <Select
          label="Dataset / task"
          value={datasetId}
          options={availableDatasets.map((item) => ({ value: item.id, label: `${item.name} (${item.samples.length} samples)` }))}
          onChange={loadDataset}
          hint={mismatch ? undefined : dataset.description}
        />

        {mismatch ? (
          <div className="space-y-2 rounded-card border border-lab-danger/30 bg-lab-danger/10 px-2.5 py-2">
            <p className="flex items-start gap-2 text-[11px] leading-relaxed text-lab-text">
              <Icon name="alert" size={13} className="mt-px shrink-0 text-lab-danger" />
              <span>
                This network is {builderArchitectureLabel(engine)} but <span className="font-mono">{dataset.name}</span>{' '}
                needs {dataset.inputs} inputs and {dataset.outputs} output(s).
              </span>
            </p>
            <div className="flex flex-wrap gap-1.5">
              {availablePresets
                .filter((preset) => preset.layerSizes[0] === dataset.inputs && preset.layerSizes[preset.layerSizes.length - 1] === dataset.outputs)
                .map((preset) => (
                  <Button key={preset.id} size="sm" variant="outline" onClick={() => loadPreset(preset.id)}>
                    <Icon name="layers" size={12} />
                    Use {preset.name}
                  </Button>
                ))}
            </div>
          </div>
        ) : null}

        <Slider
          label="Learning rate η"
          value={config.learningRate}
          min={0.05}
          max={8}
          step={0.05}
          onChange={(value) => patchConfig({ learningRate: value })}
          format={(value) => value.toFixed(2)}
          hint="Step size of gradient descent. Too small → crawling; too large → oscillation."
        />

        <Slider
          label="Momentum"
          value={config.momentum}
          min={0}
          max={0.99}
          step={0.01}
          onChange={(value) => patchConfig({ momentum: value })}
          format={(value) => value.toFixed(2)}
          hint="v ← μv − η∇L. Essential for escaping the flat XOR saddle."
        />

        <div className="grid grid-cols-2 gap-2.5">
          <NumberField
            label="Epochs"
            value={config.epochs}
            step={50}
            min={50}
            max={20000}
            onChange={(value) => patchConfig({ epochs: Math.max(10, Math.round(value)) })}
          />
          <NumberField
            label="Decision threshold"
            value={config.threshold}
            step={0.05}
            min={0.05}
            max={0.95}
            onChange={(value) => patchConfig({ threshold: Math.min(0.95, Math.max(0.05, value)) })}
            hint="Output above it counts as 1."
          />
        </div>

        <div className="grid grid-cols-2 gap-2.5">
          <Select label="Loss function" value={config.loss} options={LOSS_OPTIONS} onChange={(v) => patchConfig({ loss: v as LossName })} />
          <Select label="Update mode" value={config.updateMode} options={MODE_OPTIONS} onChange={(v) => patchConfig({ updateMode: v as UpdateMode })} />
        </div>

        <Slider
          label="L2 weight decay λ"
          value={config.weightDecay}
          min={0}
          max={0.05}
          step={0.001}
          onChange={(value) => patchConfig({ weightDecay: value })}
          format={(value) => value.toFixed(3)}
          hint="Adds λw to each gradient, shrinking weights towards zero."
        />

        <div className="space-y-2 rounded-card border border-lab-border/60 bg-lab-well p-2.5">
          <div className="label-xs">Weight initialisation</div>
          <div className="grid grid-cols-2 gap-2.5">
            <Select label="Strategy" value={config.initStrategy} options={STRATEGY_OPTIONS} onChange={(v) => patchConfig({ initStrategy: v as InitStrategy })} />
            <NumberField label="Seed" value={config.seed} step={1} onChange={(value) => patchConfig({ seed: Math.round(value) })} />
          </div>
          <Slider
            label="Scale"
            value={config.initScale}
            min={0.05}
            max={3}
            step={0.05}
            onChange={(value) => patchConfig({ initScale: value })}
            format={(value) => value.toFixed(2)}
            hint="σ (gaussian) or bound (uniform). Kept small so sigmoids do not saturate."
          />
          <Button size="sm" variant="outline" className="w-full" onClick={initializeNetwork}>
            <Icon name="reset" size={12} />
            Re-initialise weights with these settings
          </Button>
        </div>

        <p className="font-mono text-[10px] leading-relaxed text-lab-muted">
          Defaults come from the verified XOR recipe: η {XOR_CONFIG.training.learningRate}, momentum{' '}
          {XOR_CONFIG.training.momentum}, {XOR_CONFIG.training.loss.toUpperCase()}, seed {XOR_CONFIG.seed}.
        </p>
      </div>
    </Panel>
  );
}

const builderArchitectureLabel = (engine: { layerCount: number; neuronCount: number }) =>
  `${engine.layerCount} layer(s) / ${engine.neuronCount} neurons`;

/** Per-sample scoreboard computed from the live weights. */
export function ScoreboardTable({ headers, title = 'Evaluation' }: { headers?: string[]; title?: string }) {
  const rows = useLab((s) => s.rows);
  const threshold = useLab((s) => s.config.threshold);
  const samples = useLab((s) => s.samples);

  const content = useMemo(() => {
    if (rows.length === 0) {
      return (
        <EmptyState title="No evaluation yet" icon="sparkline">
          Run training (or a forward pass) and every sample gets checked here: predicted output versus expected output,
          computed from the actual weights.
        </EmptyState>
      );
    }
    return (
      <div className="overflow-x-auto">
        <table className="w-full text-left text-[11.5px]">
          <thead className="label-xs text-[10px]">
            <tr>
              <th className="py-1 pr-2 font-medium">{headers?.[0] ?? 'Inputs'}</th>
              <th className="py-1 pr-2 font-medium">Expected</th>
              <th className="py-1 pr-2 font-medium">Predicted</th>
              <th className="py-1 pr-2 font-medium">|error|</th>
              <th className="py-1 font-medium">Status</th>
            </tr>
          </thead>
          <tbody className="font-mono tabular-nums">
            {rows.map((row, index) => (
              <tr key={index} className="border-t border-lab-border/40 transition-colors hover:bg-lab-raised/40">
                <td className="py-1.5 pr-2 text-lab-text">{row.inputs.map((v) => fmt(v, 2)).join(', ')}</td>
                <td className="py-1.5 pr-2 text-lab-muted">{row.expected.join(', ')}</td>
                <td className="py-1.5 pr-2">
                  <span className="text-lab-accent">{row.outputs.map((v) => fmt(v, 3)).join(', ')}</span>
                  <span className={`ml-2 inline-flex items-center gap-1 rounded-control border px-1 py-0.5 text-[10px] ${row.predicted ? 'border-lab-sage/35 bg-lab-sage/12 text-lab-sage' : 'border-lab-danger/35 bg-lab-danger/12 text-lab-danger'}`}>
                    {row.predicted}
                  </span>
                </td>
                <td className="py-1.5 pr-2 text-lab-muted">{fmt(row.error, 3)}</td>
                <td className="py-1.5">
                  <Badge tone={row.correct ? 'sage' : 'danger'}>{row.correct ? 'PASS' : 'FAIL'}</Badge>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-2 font-mono text-[10px] tabular-nums text-lab-muted">
          {rows.filter((row) => row.correct).length}/{rows.length} correct · threshold {threshold.toFixed(2)} ·
          dataset has {samples.length} samples
        </p>
      </div>
    );
  }, [rows, headers, threshold, samples.length]);

  return (
    <Panel
      title={title}
      subtitle="Live predictions from the current weights"
      actions={
        rows.length ? (
          <Badge tone={rows.every((row) => row.correct) ? 'sage' : 'gold'}>
            {rows.filter((row) => row.correct).length}/{rows.length}
          </Badge>
        ) : null
      }
    >
      {content}
    </Panel>
  );
}

/** Dashboard KPI grid. */
export function StatsGrid() {
  const engine = useLab((s) => s.engine);
  const training = useLab((s) => s.training);
  const config = useLab((s) => s.config);
  const weight = engine.weightMagnitude();

  return (
    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 xl:grid-cols-6">
      <Stat label="Neurons" value={<AnimatedNumber value={engine.neuronCount} format={(v) => v.toFixed(0)} />} hint={`${engine.layerCount} layers`} tone="accent" />
      <Stat label="Connections" value={<AnimatedNumber value={engine.connectionCount} format={(v) => v.toFixed(0)} />} hint={engine.isFullyConnected() ? 'fully connected' : 'custom wiring'} tone="sage" />
      <Stat label="Layers" value={engine.layerCount} hint={`${engine.hiddenLayerCount} hidden`} tone="neutral" />
      <Stat label="Current epoch" value={<AnimatedNumber value={training.epoch} format={(v) => v.toFixed(0)} />} hint={`of ${config.epochs}`} tone="neutral" />
      <Stat
        label="Loss"
        value={<AnimatedNumber value={training.loss} format={(v) => formatNumber(v, 4)} />}
        hint={config.loss === 'mse' ? 'mean squared error' : 'binary cross entropy'}
        tone={training.loss < 0.02 ? 'sage' : training.loss > 0.3 ? 'gold' : 'accent'}
      />
      <Stat label="Learning rate" value={config.learningRate.toFixed(2)} hint={`mean |w| ${formatNumber(weight.mean, 2)}`} tone="gold" />
    </div>
  );
}

/** Compact dataset table used by the training lab. */
export function DatasetPanel() {
  const datasetId = useLab((s) => s.datasetId);
  const samples = useLab((s) => s.samples);
  const dataset = availableDatasets.find((item) => item.id === datasetId) ?? availableDatasets[0];

  return (
    <Panel title="Dataset" subtitle={dataset.description} collapsible>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-[11.5px]">
          <thead className="label-xs text-[10px]">
            <tr>
              {dataset.headers.map((header) => (
                <th key={header} className="py-1 pr-3 font-medium">
                  {header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="font-mono tabular-nums">
            {samples.slice(0, 16).map((sample, index) => (
              <tr key={index} className="border-t border-lab-border/40">
                {sample.inputs.map((value, i) => (
                  <td key={`i${i}`} className="py-1 pr-3 text-lab-text">
                    {value}
                  </td>
                ))}
                <td className={`py-1 pr-3 ${sample.target[0] ? 'text-lab-sage' : 'text-lab-danger'}`}>{sample.target.join(', ')}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {samples.length > 16 ? <p className="mt-1 font-mono text-[10px] text-lab-muted">…{samples.length - 16} more rows</p> : null}
      </div>
    </Panel>
  );
}
