import { useMemo } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { useLab } from '../store/labStore';
import { Workspace } from '../components/three/Workspace';
import { LossChart } from '../components/charts/AnalyticsCharts';
import { TrainingControls } from '../components/panels/TrainingPanels';
import { InputPanel } from '../components/panels/BuilderPanels';
import { DecisionSurface } from '../components/visuals/Visuals';
import { AnimatedNumber, Badge, Button, EASE, Panel, ProgressBar, Slider, Stat } from '../components/ui/primitives';
import { Icon } from '../components/ui/icons';
import { XOR_CONFIG, fmt } from '../engine';
import { formatNumber, weightColor } from '../lib/colors';

export default function XorChallengePage() {
  const engine = useLab((s) => s.engine);
  const rows = useLab((s) => s.rows);
  const history = useLab((s) => s.history);
  const samples = useLab((s) => s.samples);
  const training = useLab((s) => s.training);
  const config = useLab((s) => s.config);
  const datasetId = useLab((s) => s.datasetId);
  const spec = useLab((s) => s.spec);
  const patchConfig = useLab((s) => s.patchConfig);
  const loadXorChallenge = useLab((s) => s.loadXorChallenge);
  const loadPreset = useLab((s) => s.loadPreset);
  const setPage = useLab((s) => s.setPage);

  const architecture = spec.layers.map((layer) => layer.name).join(' → ');
  const inputs = spec.layers[0] ? engine.inputNeuronIds : [];
  const isXorShape =
    inputs.length === 2 && engine.outputNeuronIds.length === 1 && engine.hiddenLayerCount >= 1;

  /** The verdict is derived from the real trained model, never from a flag. */
  const verdict = useMemo(() => {
    if (rows.length === 0) return { state: 'pending' as const, correct: 0, total: 0 };
    const correct = rows.filter((row) => row.correct).length;
    const trained = history.length > 0;
    if (!trained) return { state: 'pending' as const, correct, total: rows.length };
    if (correct === rows.length) return { state: 'pass' as const, correct, total: rows.length };
    if (training.status === 'finished') return { state: 'fail' as const, correct, total: rows.length };
    return { state: 'progress' as const, correct, total: rows.length };
  }, [rows, history.length, training.status]);

  const parameters = useMemo(() => {
    const weights = engine.connectionIds().map((id) => {
      const connection = engine.getConnection(id)!;
      return {
        id,
        label: `${engine.getNeuron(connection.from)?.label} → ${engine.getNeuron(connection.to)?.label}`,
        value: connection.weight,
      };
    });
    const biases = engine.neuronIds().map((id) => {
      const neuron = engine.getNeuron(id)!;
      return { id, label: neuron.label, value: neuron.bias, input: engine.layerOf(id)?.kind === 'input' };
    });
    return { weights, biases: biases.filter((bias) => !bias.input) };
  }, [engine, spec]);

  return (
    <div className="h-full overflow-y-auto p-4 xl:p-5">
      <div className="mx-auto max-w-[1500px] space-y-4">
        <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.22, ease: EASE }}>
          <Panel
            title="The mandatory task: make a real network learn exclusive-or"
            subtitle={`${architecture} · sigmoid · ${config.loss.toUpperCase()} · η ${config.learningRate} · momentum ${config.momentum}`}
            actions={
              <div className="flex gap-1.5">
                <Button size="sm" variant="outline" onClick={loadXorChallenge}>
                  <Icon name="reset" size={12} />
                  Reset to 2-2-1 default
                </Button>
                <Button size="sm" variant="ghost" onClick={() => loadPreset('single-layer')} title="A 2-1 network cannot separate XOR — load it and watch it fail honestly">
                  <Icon name="layers" size={12} />
                  Load impossible 2-1
                </Button>
              </div>
            }
          >
            <div className="grid gap-3 md:grid-cols-[1fr_auto] md:items-center">
              <div className="space-y-2">
                <p className="text-[12px] leading-relaxed text-lab-muted">
                  XOR is not linearly separable, so the two hidden neurons must build the feature space themselves. This
                  page trains an actual network: every number below comes out of the forward pass and the backpropagation
                  updates of <span className="font-mono text-lab-text">src/engine/NeuralNetwork.ts</span>. Nothing is
                  hardcoded, and PASS appears only when the four predictions of the trained model are all on the correct
                  side of the threshold.
                </p>
                <div className="flex flex-wrap gap-1.5">
                  <Badge tone="accent">seed {config.seed}</Badge>
                  <Badge tone="gold">gaussian σ {config.initScale}</Badge>
                  <Badge tone={isXorShape ? 'sage' : 'gold'}>
                    {isXorShape ? 'correct 2-in / 1-out shape' : 'shape does not match XOR'}
                  </Badge>
                  <Badge tone="neutral">{datasetId.toUpperCase()} dataset · {samples.length} samples</Badge>
                  {training.attempt > 1 ? <Badge tone="gold">attempt {training.attempt}</Badge> : null}
                </div>
              </div>

              <div
                className={`relative min-w-[220px] overflow-hidden rounded-plate border px-4 py-3 text-center transition-colors duration-[220ms] ease-lab ${
                  verdict.state === 'pass'
                    ? 'border-lab-sage/55 bg-lab-sage/10'
                    : verdict.state === 'fail'
                      ? 'border-lab-danger/50 bg-lab-danger/10'
                      : 'border-lab-border/70 bg-lab-well'
                }`}
              >
                {/* One hairline at the top carries the verdict colour; no glow, no gradient. */}
                <span
                  className={`absolute left-0 top-0 h-[2px] w-full ${
                    verdict.state === 'pass' ? 'bg-lab-sage' : verdict.state === 'fail' ? 'bg-lab-danger' : 'bg-lab-accent/60'
                  }`}
                />
                <div className="label-xs">Result</div>
                <div
                  className={`mt-1.5 font-display text-[30px] font-bold leading-none tracking-[0.02em] ${
                    verdict.state === 'pass'
                      ? 'text-lab-sage'
                      : verdict.state === 'fail'
                        ? 'text-lab-danger'
                        : verdict.state === 'progress'
                          ? 'text-lab-gold'
                          : 'text-lab-muted'
                  }`}
                >
                  {verdict.state === 'pass' ? 'PASS' : verdict.state === 'fail' ? 'FAIL' : verdict.state === 'progress' ? 'TRAINING' : 'NOT RUN'}
                </div>
                <div className="mt-1.5 font-mono text-[11px] tabular-nums text-lab-muted">
                  {verdict.correct}/{verdict.total} cases correct
                </div>
                <div className="mt-2">
                  <ProgressBar
                    value={verdict.total ? verdict.correct / verdict.total : 0}
                    tone={verdict.state === 'pass' ? 'sage' : verdict.state === 'fail' ? 'danger' : 'accent'}
                    busy={training.status === 'running'}
                  />
                </div>
                <p className="mt-2 text-[10px] leading-relaxed text-lab-muted">
                  {verdict.state === 'pass'
                    ? `Verified after ${training.epoch} epochs and ${history.length} logged updates.`
                    : verdict.state === 'fail'
                      ? 'Budget exhausted — the trained model does not answer all four rows correctly.'
                      : 'Press Start training. The verdict updates live as the weights change.'}
                </p>
              </div>
            </div>
          </Panel>
        </motion.div>

        <div className="grid gap-3 lg:grid-cols-[300px_minmax(0,1fr)] xl:grid-cols-[320px_minmax(0,1fr)_360px]">
          <div className="space-y-3">
            <Panel title="Dataset" subtitle="The four binary combinations">
              <table className="w-full text-left text-[11.5px]">
                <thead className="label-xs text-[10px]">
                  <tr>
                    <th className="py-1 font-medium">A</th>
                    <th className="py-1 font-medium">B</th>
                    <th className="py-1 font-medium">Expected</th>
                    <th className="py-1 font-medium">Network</th>
                    <th className="py-1 font-medium">Verdict</th>
                  </tr>
                </thead>
                <tbody className="font-mono tabular-nums">
                  {(rows.length ? rows : samples.map((sample) => ({
                    label: sample.label ?? '',
                    inputs: sample.inputs,
                    expected: sample.target,
                    outputs: [] as number[],
                    predicted: 0,
                    expectedClass: 0,
                    correct: false,
                    error: 0,
                  }))).map((row, index) => (
                    <tr key={index} className="border-t border-lab-border/40">
                      <td className="py-1.5 text-lab-text">{row.inputs[0]}</td>
                      <td className="py-1.5 text-lab-text">{row.inputs[1]}</td>
                      <td className={`py-1.5 ${row.expected[0] ? 'text-lab-sage' : 'text-lab-danger'}`}>{row.expected[0]}</td>
                      <td className="py-1.5 text-lab-accent">{row.outputs.length ? fmt(row.outputs[0], 4) : '—'}</td>
                      <td className="py-1.5">
                        {row.outputs.length ? <Badge tone={row.correct ? 'sage' : 'danger'}>{row.correct ? 'ok' : 'wrong'}</Badge> : <span className="text-lab-muted">—</span>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="mt-2 text-[10.5px] leading-relaxed text-lab-muted">
                A row counts as correct when the raw output crosses {config.threshold.toFixed(2)} on the same side as the
                expected value. Adjust the threshold below — the verdict is recomputed instantly from the same weights.
              </p>
            </Panel>

            <Panel title="Challenge settings">
              <div className="space-y-2.5">
                <Slider
                  label="Success threshold"
                  value={config.threshold}
                  min={0.05}
                  max={0.95}
                  step={0.01}
                  onChange={(value) => patchConfig({ threshold: value })}
                  format={(value) => value.toFixed(2)}
                  hint="Default 0.5. Raise it to demand confident predictions."
                />
                <Slider
                  label="Learning rate η"
                  value={config.learningRate}
                  min={0.1}
                  max={6}
                  step={0.1}
                  onChange={(value) => patchConfig({ learningRate: value })}
                  format={(value) => value.toFixed(1)}
                />
                <Slider
                  label="Momentum"
                  value={config.momentum}
                  min={0}
                  max={0.98}
                  step={0.01}
                  onChange={(value) => patchConfig({ momentum: value })}
                  format={(value) => value.toFixed(2)}
                  hint="0.9 lets the optimiser roll through the flat symmetric saddle of a 2-2-1 sigmoid net."
                />
                <p className="rounded-card border border-lab-border/60 bg-lab-well px-2.5 py-2 text-[10.5px] leading-relaxed text-lab-muted">
                  Verified recipe: {XOR_CONFIG.layerSizes.join('-')} sigmoid, gaussian σ{XOR_CONFIG.initScale}, seed{' '}
                  {XOR_CONFIG.seed}, η {XOR_CONFIG.training.learningRate}, momentum {XOR_CONFIG.training.momentum},{' '}
                  {XOR_CONFIG.training.epochs} epochs, {XOR_CONFIG.training.loss.toUpperCase()}. If a run lands in the
                  symmetric minimum (both hidden neurons learning the same feature, loss stuck at 0.125) the session
                  re-initialises honestly and keeps training — up to {XOR_CONFIG.session.maxAttempts} attempts — and only
                  reports success from the resulting outputs.
                </p>
              </div>
            </Panel>

            <div className="grid grid-cols-2 gap-2.5">
              <Stat label="Epochs" value={<AnimatedNumber value={training.epoch} format={(v) => v.toFixed(0)} />} hint={`budget ${config.epochs}`} tone="accent" />
              <Stat
                label="Loss"
                value={<AnimatedNumber value={training.loss} format={(v) => formatNumber(v, 4)} />}
                hint={config.loss === 'mse' ? 'MSE' : 'BCE'}
                tone={training.loss < 0.02 ? 'sage' : 'gold'}
              />
              <Stat label="Max error" value={formatNumber(rows.reduce((acc, row) => Math.max(acc, row.error), 0), 3)} hint="worst of 4 rows" tone="gold" />
              <Stat label="Attempts" value={training.attempt} hint="re-init on stagnation" tone="neutral" />
            </div>
          </div>

          <div className="space-y-3">
            <div className="panel h-[380px] overflow-hidden xl:h-[440px]">
              <Workspace
                overlay={
                  <div className="pointer-events-auto absolute left-3 top-3 flex flex-wrap gap-2">
                    <span className="chip">live weights · {engine.connectionCount} wires</span>
                    <span className={`chip ${training.status === 'running' ? 'text-lab-accent' : ''}`}>
                      {training.converged ? 'solved' : training.status}
                    </span>
                  </div>
                }
              />
            </div>

            <LossChart data={history} stopLoss={XOR_CONFIG.session.stopLoss} />

            <Panel title="Learned parameters" subtitle="Every weight and bias of the trained model">
              <div className="grid gap-2 sm:grid-cols-2">
                <div>
                  <div className="label-xs mb-1">Weights</div>
                  <ul className="space-y-1">
                    {parameters.weights.map((item) => (
                      <li key={item.id} className="flex items-center gap-2 rounded-control border border-lab-border/50 bg-lab-well px-2 py-1 font-mono text-[11px] tabular-nums">
                        <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: weightColor(item.value) }} />
                        <span className="truncate text-lab-text">{item.label}</span>
                        <span className="ml-auto" style={{ color: weightColor(item.value) }}>
                          {fmt(item.value, 3)}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
                <div>
                  <div className="label-xs mb-1">Biases</div>
                  <ul className="space-y-1">
                    {parameters.biases.map((item) => (
                      <li key={item.id} className="flex items-center gap-2 rounded-control border border-lab-border/50 bg-lab-well px-2 py-1 font-mono text-[11px] tabular-nums">
                        <span className="truncate text-lab-text">b · {item.label}</span>
                        <span className="ml-auto text-lab-gold">{fmt(item.value, 3)}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </Panel>

            <AnimatePresence>
              {verdict.state === 'fail' ? (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.22, ease: EASE }}
                >
                  <Panel title="Why it failed" subtitle="Diagnosis, not excuses">
                    <ul className="space-y-1.5 text-[11.5px] leading-relaxed text-lab-muted">
                      {[
                        `The run exhausted its epoch budget or its ${XOR_CONFIG.session.maxAttempts} re-initialisations.`,
                        'Loss frozen at 0.125 with both hidden activations equal means a symmetric saddle: widen the hidden layer (2-4-1) or raise momentum.',
                        'Very high η (above ~5) with sigmoid saturates the output; the network oscillates instead of converging.',
                        'A 2-1 network can never pass — that is the theorem this challenge demonstrates.',
                      ].map((line) => (
                        <li key={line} className="flex items-start gap-2">
                          <span className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-lab-danger/80" />
                          <span>{line}</span>
                        </li>
                      ))}
                    </ul>
                    <Button size="sm" variant="outline" className="mt-2" onClick={() => setPage('learning')}>
                      <Icon name="book" size={12} />
                      Read the XOR geometry explainer
                    </Button>
                  </Panel>
                </motion.div>
              ) : null}
            </AnimatePresence>
          </div>

          <div className="space-y-3">
            <TrainingControls compact />
            <InputPanel />
            <DecisionSurface />
            <Panel title="What to try next" subtitle="Experiments that teach something">
              <ul className="space-y-1.5 text-[11.5px] leading-relaxed text-lab-muted">
                {[
                  ['Momentum off.', 'Set it to 0, train, and watch how often the loss plateaus at 0.125 before a restart rescues it.'],
                  ['Threshold 0.98.', 'The network must produce decisive outputs, not merely correct ones — borderline runs turn FAIL.'],
                  ['Single layer 2-1.', 'Load it, train, and confirm the impossible: all four outputs collapse to the same value.'],
                  ['Feed it a new point.', 'Use the forward panel with A = 0.6, B = 0.2 to see the smooth interpolation between the corners.'],
                ].map(([heading, body], index) => (
                  <li key={heading} className="relative rounded-control border border-lab-border/50 bg-lab-well px-2.5 py-2 pl-8">
                    <span className="absolute left-2.5 top-[9px] font-mono text-[10px] tabular-nums text-lab-accent">
                      {index + 1}
                    </span>
                    <span className="text-lab-text">{heading}</span> {body}
                  </li>
                ))}
              </ul>
            </Panel>
          </div>
        </div>
      </div>
    </div>
  );
}
