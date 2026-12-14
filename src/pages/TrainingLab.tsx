import { useLab } from '../store/labStore';
import { Workspace } from '../components/three/Workspace';
import { AccuracyChart, LossChart, WeightChart, WeightDeltaChart } from '../components/charts/AnalyticsCharts';
import {
  DatasetPanel,
  ScoreboardTable,
  StatsGrid,
  TrainingConfigPanel,
  TrainingControls,
} from '../components/panels/TrainingPanels';
import { ExplainPanel } from '../components/panels/ExplainPanel';
import { EssentialsPanel } from '../components/panels/EssentialsPanel';
import { Badge, Button, Panel } from '../components/ui/primitives';
import { Icon } from '../components/ui/icons';
import { fmt } from '../engine';

export default function TrainingLabPage() {
  const engine = useLab((s) => s.engine);
  const history = useLab((s) => s.history);
  const weightSeries = useLab((s) => s.weightSeries);
  const training = useLab((s) => s.training);
  const lastForward = useLab((s) => s.lastForward);
  const inputs = useLab((s) => s.inputs);
  const datasetId = useLab((s) => s.datasetId);
  const threshold = useLab((s) => s.config.threshold);
  const runForward = useLab((s) => s.runForward);
  const autoLayout = useLab((s) => s.autoLayout);
  // Simple mode is the default: one card with the essentials, charts and the table.
  const simpleMode = useLab((s) => s.ui.simpleMode);

  const hiddenStates = engine.neuronIds().filter((id) => engine.layerOf(id)?.kind !== 'input');

  return (
    <div className="h-full overflow-y-auto p-4 xl:p-5">
      <div className="mx-auto max-w-[1500px] space-y-4">
        <StatsGrid />

        <div className={`grid gap-3 ${simpleMode ? '' : 'xl:grid-cols-[minmax(0,1fr)_360px]'}`}>
          <div className="space-y-3">
            {/* First on the page in both modes: it is the card that carries the whole flow, and
                it must never sit below the fold behind the scene and four charts. */}
            <EssentialsPanel />

            <div className="panel h-[420px] overflow-hidden">
              <Workspace
                overlay={
                  <div className="pointer-events-auto absolute left-3 top-3 flex flex-wrap items-center gap-2">
                    <span className="chip">{datasetId.toUpperCase()} · {engine.isFullyConnected() ? 'dense' : 'custom'}</span>
                    <span className={`chip ${training.status === 'running' ? 'text-lab-accent' : ''}`}>
                      epoch {training.epoch} · loss {fmt(training.loss, 5)} · acc {Math.round(training.accuracy * 100)}%
                    </span>
                    <Button size="sm" variant="ghost" onClick={() => runForward()}>
                      <Icon name="arrowRight" size={12} />
                      Forward pass
                    </Button>
                    <Button size="sm" variant="ghost" onClick={autoLayout}>
                      <Icon name="layers" size={12} />
                      Tidy layout
                    </Button>
                  </div>
                }
              />
            </div>

            <div className="grid gap-3 md:grid-cols-2">
              <LossChart data={history} />
              <AccuracyChart data={history} />
              <WeightChart series={weightSeries} />
              <WeightDeltaChart data={history} />
            </div>

            <div className="grid gap-3 md:grid-cols-2">
              <ScoreboardTable title="Live evaluation" />
              <Panel
                title="Neuron activations"
                subtitle="Hidden and output values for the current inputs"
                actions={<Badge tone="accent">{inputs.map((value) => fmt(value, 2)).join(', ')}</Badge>}
              >
                <ul className="space-y-1">
                  {hiddenStates.map((id) => {
                    const neuron = engine.getNeuron(id);
                    const state = lastForward?.states[id];
                    const layer = engine.layerOf(id);
                    return (
                      <li key={id} className="flex items-center gap-2 rounded-control border border-lab-border/50 bg-lab-well px-2 py-1.5 font-mono text-[11px] tabular-nums">
                        <span className="w-8 shrink-0 text-lab-text">{neuron?.label}</span>
                        <span className="w-14 shrink-0 text-[10px] uppercase tracking-[0.16em] text-lab-muted">{layer?.kind}</span>
                        <span className="text-lab-muted">z {state ? fmt(state.preActivation, 3) : '—'}</span>
                        <span className="ml-auto text-lab-accent">a {state ? fmt(state.activation, 3) : '—'}</span>
                        <span className={`w-12 shrink-0 rounded-control border px-1 text-center text-[10px] ${state && state.delta !== 0 ? 'border-lab-gold/35 bg-lab-gold/12 text-lab-gold' : 'border-lab-border/40 text-lab-muted'}`}>
                          δ {state ? fmt(state.delta, 2) : '—'}
                        </span>
                      </li>
                    );
                  })}
                </ul>
                <p className="mt-2 text-[10.5px] leading-relaxed text-lab-muted">
                  δ — the backpropagated error — is written by the engine during training; a δ of 0 means this neuron
                  is currently blameless, either because it is correct or because its gradient is saturated.
                </p>
              </Panel>
            </div>
          </div>

          {!simpleMode ? (
            <div className="space-y-3">
              <TrainingControls />
              <TrainingConfigPanel />
              <DatasetPanel />
              <ExplainPanel />
              <Panel title="Decision rule" subtitle="How a number becomes a label">
                <p className="text-[11.5px] leading-relaxed text-lab-muted">
                  Outputs above <span className="font-mono text-lab-accent">{threshold.toFixed(2)}</span> are read as{' '}
                  <Badge tone="sage">1</Badge>, below as <Badge tone="danger">0</Badge>. The evaluation table is recomputed
                  from the live weights after every epoch — nothing here is cached from a previous run.
                </p>
              </Panel>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
