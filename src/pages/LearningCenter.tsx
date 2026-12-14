import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { CONCEPTS, GLOSSARY } from '../content/concepts';
import { ActivationGallery, DecisionSurface } from '../components/visuals/Visuals';
import { ExplainPanel } from '../components/panels/ExplainPanel';
import { Badge, Button, EASE, Panel } from '../components/ui/primitives';
import { Icon } from '../components/ui/icons';
import { useLab } from '../store/labStore';
import { NeuralNetwork, builder, XOR_CONFIG } from '../engine';

/**
 * Concept accents use the same semantic hues as the rest of the app: burnt orange for the
 * core mechanism, gold for training detail, sage for what a network can do, brick for its
 * limits. Keys match the `accent` field in src/content/concepts.ts.
 */
const ACCENT: Record<string, { border: string; text: string; bg: string }> = {
  accent: { border: 'border-lab-accent/35', text: 'text-lab-accent', bg: 'bg-lab-accent/5' },
  gold: { border: 'border-lab-gold/35', text: 'text-lab-gold', bg: 'bg-lab-gold/5' },
  sage: { border: 'border-lab-sage/35', text: 'text-lab-sage', bg: 'bg-lab-sage/5' },
  danger: { border: 'border-lab-danger/35', text: 'text-lab-danger', bg: 'bg-lab-danger/5' },
};

export default function LearningCenterPage() {
  const [open, setOpen] = useState<string[]>(['neuron']);
  const loadPreset = useLab((s) => s.loadPreset);
  const loadDataset = useLab((s) => s.loadDataset);
  const setPage = useLab((s) => s.setPage);
  const startTraining = useLab((s) => s.startTraining);

  const toggle = (id: string) =>
    setOpen((value) => (value.includes(id) ? value.filter((item) => item !== id) : [...value, id]));

  return (
    <div className="h-full overflow-y-auto p-4 xl:p-5">
      <div className="mx-auto max-w-[1200px] space-y-4">
        <Panel
          title="Learning Center"
          subtitle={`${CONCEPTS.length} questions, answered with the network you are looking at`}
        >
          <p className="text-ui leading-relaxed text-lab-muted">
            Every explanation below is tied to a real action in Neural Lab. Numbers quoted in the walkthroughs come from
            the engine, not from a script: the same code that trains XOR is what produces the values you see in the
            inspectors. Work through the cards in order — together they explain why a hidden layer is the difference
            between a network that can never solve XOR and one that solves it in a few hundred epochs.
          </p>
          <div className="mt-3 flex flex-wrap gap-1.5">
            <Button
              size="sm"
              variant="outline"
              onClick={() => {
                loadDataset('xor');
                loadPreset('single-layer');
                setPage('xor');
              }}
            >
              <Icon name="target" size={12} />
              Set up the impossible 2-1 experiment
            </Button>
            <Button
              size="sm"
              variant="primary"
              onClick={() => {
                loadPreset('xor-minimal');
                startTraining();
                setPage('xor');
              }}
            >
              <Icon name="play" size={12} />
              Train the 2-2-1 solution now
            </Button>
          </div>
        </Panel>

        <div className="space-y-2.5">
          {CONCEPTS.map((concept, index) => {
            const accent = ACCENT[concept.accent] ?? ACCENT.accent;
            const expanded = open.includes(concept.id);
            return (
              <motion.article key={concept.id} layout className={`panel border ${accent.border}`}>
                <button
                  type="button"
                  onClick={() => toggle(concept.id)}
                  className="flex w-full items-center gap-3 px-3.5 py-3 text-left"
                >
                  <span className={`grid h-7 w-7 shrink-0 place-items-center rounded-control border ${accent.border} ${accent.bg} font-mono text-[11px] tabular-nums ${accent.text}`}>
                    {index + 1}
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-ui font-semibold text-lab-text">{concept.title}</span>
                    <span className="block truncate text-[11.5px] text-lab-muted">{concept.question}</span>
                  </span>
                  {concept.formula ? <Badge tone="neutral">{concept.formula.split(' ')[0]}</Badge> : null}
                  <Icon name={expanded ? 'chevronUp' : 'chevronDown'} size={14} className="shrink-0 text-lab-muted" />
                </button>
                <AnimatePresence initial={false}>
                  {expanded ? (
                    <motion.div
                      key="body"
                      initial={{ height: 0, opacity: 0 }}
                      animate={{ height: 'auto', opacity: 1 }}
                      exit={{ height: 0, opacity: 0 }}
                      transition={{ duration: 0.2, ease: EASE }}
                      className="overflow-hidden"
                    >
                      <div className="space-y-2.5 border-t border-lab-border/50 px-3.5 py-3">
                        {concept.formula ? (
                          <p className={`rounded-card border ${accent.border} ${accent.bg} px-3 py-2 font-mono text-[12.5px] ${accent.text}`}>
                            {concept.formula}
                          </p>
                        ) : null}
                        {concept.body.map((paragraph, i) => (
                          <p key={i} className="text-ui leading-relaxed text-lab-text/85">
                            {paragraph}
                          </p>
                        ))}
                        <p className="rounded-control border border-lab-border/60 bg-lab-well px-3 py-2 text-[11.5px] leading-relaxed text-lab-muted">
                          <span className="font-mono text-[10px] uppercase tracking-[0.16em] text-lab-accent">Try it · </span>
                          {concept.tryIt}
                        </p>
                      </div>
                    </motion.div>
                  ) : null}
                </AnimatePresence>
              </motion.article>
            );
          })}
        </div>

        <ActivationGallery />

        <div className="grid gap-3 lg:grid-cols-2">
          <ExplainPanel />
          <DecisionSurface />
        </div>

        <SeparabilityDemo />

        <Panel title="Glossary" subtitle="Words the course will keep using">
          <dl className="grid gap-2 sm:grid-cols-2">
            {GLOSSARY.map((item) => (
              <div key={item.term} className="rounded-control border border-lab-border/60 bg-lab-well px-2.5 py-2">
                <dt className="text-ui font-semibold text-lab-text">{item.term}</dt>
                <dd className="mt-0.5 text-[11.5px] leading-relaxed text-lab-muted">{item.definition}</dd>
              </div>
            ))}
          </dl>
        </Panel>
      </div>
    </div>
  );
}

/**
 * Runs both architectures from scratch, synchronously, and prints the truth:
 * the single-layer perceptron cannot solve XOR, the 2-2-1 network can.
 */
function SeparabilityDemo() {
  const [result, setResult] = useState<{ single: string; hidden: string; ms: number } | null>(null);
  const [busy, setBusy] = useState(false);

  const run = () => {
    setBusy(true);
    window.setTimeout(() => {
      const dataset = [
        { inputs: [0, 0], target: [0] },
        { inputs: [0, 1], target: [1] },
        { inputs: [1, 0], target: [1] },
        { inputs: [1, 1], target: [0] },
      ];
      const start = performance.now();

      const trainOne = (sizes: number[]) => {
        const net = new NeuralNetwork(builder.buildLayeredSpec('demo', sizes, 'sigmoid'));
        net.initializeWeights({ seed: XOR_CONFIG.seed, strategy: 'gaussian', scale: XOR_CONFIG.initScale, zeroBiases: true });
        let loss = Number.NaN;
        for (let epoch = 0; epoch < 4000; epoch += 1) {
          const stats = net.trainEpoch(dataset, {
            learningRate: XOR_CONFIG.training.learningRate,
            epochs: 4000,
            loss: 'mse',
            updateMode: 'batch',
            weightDecay: 0,
            threshold: 0.5,
            momentum: sizes.length > 2 ? XOR_CONFIG.training.momentum : 0,
          });
          loss = stats.loss;
        }
        const rows = net.test(dataset, 0.5);
        const correct = rows.filter((row) => row.correct).length;
        return `${correct}/4 correct · MSE ${loss.toFixed(4)} · outputs ${rows.map((row) => row.outputs[0]?.toFixed(2)).join(' ')}`;
      };

      setResult({ single: trainOne([2, 1]), hidden: trainOne([2, 2, 1]), ms: Math.round(performance.now() - start) });
      setBusy(false);
    }, 16);
  };

  return (
    <Panel
      title="Proof by experiment"
      subtitle="Both networks are trained here and now, in your browser"
      actions={
        <Button size="sm" variant="primary" onClick={run} disabled={busy}>
          <Icon name={busy ? 'bolt' : 'play'} size={12} />
          {busy ? 'Training…' : 'Run the comparison'}
        </Button>
      }
    >
      <div className="space-y-2">
        <p className="text-ui leading-relaxed text-lab-muted">
          This trains a 2-1 perceptron and a 2-2-1 multilayer network on the same XOR data with the same engine (4000
          epochs each, real backpropagation), then reports how many of the four rows each gets right. Expect the
          single-layer result to sit at 2/4 with every output near 0.5 — that is Minsky &amp; Papert&apos;s limitation
          visible in your own browser, not a claim.
        </p>
        {result ? (
          <div className="grid gap-2 sm:grid-cols-2">
            <div className="rounded-control border border-lab-danger/30 bg-lab-danger/5 px-3 py-2">
              <div className="label-xs">2-1 perceptron (no hidden layer)</div>
              <p className="mt-1 font-mono text-[11.5px] tabular-nums text-lab-text">{result.single}</p>
            </div>
            <div className="rounded-control border border-lab-sage/30 bg-lab-sage/5 px-3 py-2">
              <div className="label-xs">2-2-1 multilayer network</div>
              <p className="mt-1 font-mono text-[11.5px] tabular-nums text-lab-text">{result.hidden}</p>
            </div>
            <p className="font-mono text-[10.5px] tabular-nums text-lab-muted">Computed in {result.ms} ms on this machine.</p>
          </div>
        ) : null}
      </div>
    </Panel>
  );
}
