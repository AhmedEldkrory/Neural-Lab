import { motion } from 'framer-motion';
import { useLab } from '../store/labStore';
import { builder } from '../engine';
import { AccuracyChart, LossChart, WeightChart, WeightDeltaChart } from '../components/charts/AnalyticsCharts';
import { StatsGrid, ScoreboardTable } from '../components/panels/TrainingPanels';
import { EssentialsPanel } from '../components/panels/EssentialsPanel';
import { Badge, Button, EASE, Panel } from '../components/ui/primitives';
import { Icon } from '../components/ui/icons';
import { formatNumber, formatPercent, weightColor } from '../lib/colors';

export default function DashboardPage() {
  const spec = useLab((s) => s.spec);
  const engine = useLab((s) => s.engine);
  const history = useLab((s) => s.history);
  const weightSeries = useLab((s) => s.weightSeries);
  const training = useLab((s) => s.training);
  const config = useLab((s) => s.config);
  const setPage = useLab((s) => s.setPage);
  const simpleMode = useLab((s) => s.ui.simpleMode);
  const loadXorChallenge = useLab((s) => s.loadXorChallenge);

  const architecture = spec.layers.map((layer) => builder.layerNeurons(spec, layer.id).length).join(' – ');
  const biggest = engine
    .connectionIds()
    .map((id) => engine.getConnection(id)!)
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
    .slice(0, 6);

  return (
    <div className="h-full overflow-y-auto p-4 xl:p-5">
      <div className="mx-auto max-w-[1500px] space-y-4">
        <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.22, ease: EASE }}>
          <div className="panel flex flex-wrap items-center gap-3 px-4 py-3">
            <div className="min-w-0">
              <div className="label-xs">Neural Lab · current network</div>
              <h2 className="mt-1 text-page text-lab-text">{spec.name}</h2>
              {/* The architecture line is a spec sheet: mono, tabular, separated by hairline dots. */}
              <p className="mt-1 font-mono text-[11px] tabular-nums text-lab-muted">
                <span className="text-lab-dim">{architecture}</span>
                <span className="mx-1.5 text-lab-border">·</span>
                {engine.isFullyConnected() ? 'fully connected' : 'manually wired'}
                <span className="mx-1.5 text-lab-border">·</span>
                {config.loss.toUpperCase()} loss
                <span className="mx-1.5 text-lab-border">·</span>
                η {config.learningRate.toFixed(2)}
                <span className="mx-1.5 text-lab-border">·</span>
                momentum {config.momentum.toFixed(2)}
              </p>
            </div>
            <div className="ml-auto flex flex-wrap gap-1.5">
              {/* Forward pass and training live in the Quick start card below — the hero only
                  offers the one jump that changes what you are looking at. */}
              <Button
                size="sm"
                variant="primary"
                onClick={() => {
                  loadXorChallenge();
                  setPage('xor');
                }}
              >
                <Icon name="target" size={12} />
                XOR challenge
              </Button>
            </div>
          </div>
        </motion.div>

        <StatsGrid />

        <EssentialsPanel />

        {/* Simple mode keeps the landing page to the card that does everything plus the
            answers it produces; the analytics appear on request. */}
        {simpleMode ? <ScoreboardTable title="Answers" /> : null}

        {!simpleMode ? (
        <div className="grid gap-3 xl:grid-cols-[1.4fr_1fr]">
          <div className="space-y-3">
            <LossChart data={history} />
            <div className="grid gap-3 md:grid-cols-2">
              <AccuracyChart data={history} />
              <WeightDeltaChart data={history} />
            </div>
            <WeightChart series={weightSeries} />
          </div>

          <div className="space-y-3">
            <Panel title="Run status" subtitle="Live values from the engine">
              <div className="space-y-2.5">
                <Row label="Status">
                  <Badge tone={training.converged ? 'sage' : training.status === 'running' ? 'accent' : training.status === 'finished' ? 'gold' : 'neutral'}>
                    {training.converged ? 'solved' : training.status}
                  </Badge>
                </Row>
                <Row label="Epoch">{training.epoch} / {config.epochs}</Row>
                <Row label="Loss">{formatNumber(training.loss, 5)}</Row>
                <Row label="Accuracy">{formatPercent(training.accuracy)}</Row>
                <Row label="Attempts">{training.attempt}</Row>
                <Row label="Threshold">{config.threshold.toFixed(2)}</Row>
                <Row label="Update mode">{config.updateMode === 'batch' ? 'batch gradient descent' : 'online (stochastic)'}</Row>
                <Row label="Speed">{config.speed} epochs / frame</Row>
                {training.message ? (
                  <p className="rounded-card border border-lab-border/60 bg-lab-well px-2.5 py-2 text-[11px] leading-relaxed text-lab-muted">
                    {training.message}
                  </p>
                ) : null}
              </div>
            </Panel>

            <Panel title="Strongest connections" subtitle="By |weight|, right now">
              <ul className="space-y-1">
                {biggest.map((connection) => {
                  const from = engine.getNeuron(connection.from);
                  const to = engine.getNeuron(connection.to);
                  const tone = weightColor(connection.weight);
                  return (
                    <li key={connection.id} className="flex items-center gap-2 rounded-control border border-lab-border/50 bg-lab-well px-2 py-1.5 font-mono text-[11px]">
                      <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: tone }} />
                      <span className="truncate text-lab-text">
                        {from?.label}
                        <span className="mx-1 text-lab-muted">→</span>
                        {to?.label}
                      </span>
                      <span className="ml-auto tabular-nums" style={{ color: tone }}>
                        {connection.weight.toFixed(3)}
                      </span>
                    </li>
                  );
                })}
              </ul>
            </Panel>

            <ScoreboardTable />
          </div>
        </div>
        ) : null}
      </div>
    </div>
  );
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-lab-border/40 pb-1.5 text-[11.5px] last:border-0">
      <span className="text-lab-muted">{label}</span>
      <span className="font-mono tabular-nums text-lab-text">{children}</span>
    </div>
  );
}
