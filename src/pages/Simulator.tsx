import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { useLab } from '../store/labStore';
import { Workspace } from '../components/three/Workspace';
import { InputPanel, ViewOptionsPanel } from '../components/panels/BuilderPanels';
import { NeuronInspector } from '../components/panels/InspectorPanels';
import { ExplainPanel } from '../components/panels/ExplainPanel';
import { TrainingControls } from '../components/panels/TrainingPanels';
import { Badge, Button, EASE, Panel, Segmented } from '../components/ui/primitives';
import { Icon } from '../components/ui/icons';
import { PALETTE, formatNumber } from '../lib/colors';
import { fmt } from '../engine';

export default function SimulatorPage() {
  const engine = useLab((s) => s.engine);
  const lastForward = useLab((s) => s.lastForward);
  const training = useLab((s) => s.training);
  const inputs = useLab((s) => s.inputs);
  const runForward = useLab((s) => s.runForward);
  const resetCamera = useLab((s) => s.resetCamera);
  const threshold = useLab((s) => s.config.threshold);

  const [tab, setTab] = useState<'signal' | 'neuron' | 'view' | 'train'>('signal');
  const [drawer, setDrawer] = useState(true);

  return (
    <div className="relative h-full w-full">
      <Workspace
        focusInset={drawer ? 0.24 : 0}
        overlay={
          <>
            <div className="pointer-events-auto absolute left-3 top-3 flex flex-wrap items-center gap-2">
              <span className="chip">
                {engine.neuronCount} neurons · {engine.connectionCount} wires
              </span>
              <span className="chip">
                inputs {inputs.map((value) => fmt(value, 2)).join(', ')} →{' '}
                <span className="text-lab-accent">
                  {(lastForward?.outputs ?? []).map((value) => fmt(value, 3)).join(', ') || '—'}
                </span>
              </span>
              <span className={`chip ${training.status === 'running' ? 'text-lab-accent' : ''}`}>
                {training.status === 'idle' ? 'static' : training.status} · epoch {training.epoch} · loss{' '}
                {formatNumber(training.loss, 4)}
              </span>
              <Button size="sm" variant="primary" onClick={() => runForward()} title="Push the current inputs through the network">
                <Icon name="arrowRight" size={12} />
                Forward pass
              </Button>
              <Button size="sm" variant="ghost" onClick={resetCamera}>
                <Icon name="reset" size={12} />
                Reset camera
              </Button>
            </div>

            <div className="pointer-events-none absolute bottom-3 left-3 space-y-1 rounded-card border border-lab-border/50 bg-lab-panel/80 px-2.5 py-2 text-[10.5px] text-lab-muted shadow-panel">
              <div className="flex items-center gap-2">
                <span className="h-1.5 w-6 rounded-full" style={{ background: PALETTE.positive }} /> positive weight
              </div>
              <div className="flex items-center gap-2">
                <span className="h-1.5 w-6 rounded-full" style={{ background: PALETTE.negative }} /> negative weight
              </div>
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: PALETTE.neuronActive }} /> brighter sphere =
                stronger activation
              </div>
              <p className="max-w-[240px] border-t border-lab-border/40 pt-1 leading-relaxed">
                Drag to orbit · scroll to zoom · right-drag to pan · drag a neuron to move it · Esc cancels wiring.
              </p>
            </div>

            <AnimatePresence>
              {!drawer ? (
                <motion.div
                  key="open-drawer"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="pointer-events-auto absolute right-3 top-3"
                >
                  <Button size="sm" variant="outline" onClick={() => setDrawer(true)}>
                    Show panel
                  </Button>
                </motion.div>
              ) : null}
            </AnimatePresence>
          </>
        }
      />

      <AnimatePresence initial={false}>
        {drawer ? (
          <motion.aside
            key="drawer"
            initial={{ x: 360, opacity: 0 }}
            animate={{ x: 0, opacity: 1 }}
            exit={{ x: 360, opacity: 0 }}
            transition={{ duration: 0.24, ease: EASE }}
            className="absolute bottom-3 right-3 top-16 z-20 flex w-[350px] max-w-[calc(100vw-1.5rem)] shrink-0 flex-col gap-2"
          >
            <div className="panel flex shrink-0 items-center gap-1.5 p-1.5">
              <Segmented
                className="flex-1"
                value={tab}
                onChange={setTab}
                options={[
                  { value: 'signal', label: 'Signal', title: 'Inputs and the forward-pass trace' },
                  { value: 'neuron', label: 'Neuron', title: 'Inspect the selected neuron' },
                  { value: 'view', label: 'View', title: 'Scene display options' },
                  { value: 'train', label: 'Train', title: 'Training controls' },
                ]}
              />
              <button
                type="button"
                onClick={() => setDrawer(false)}
                className="grid h-7 w-7 shrink-0 place-items-center rounded-control border border-lab-border/70 text-lab-muted transition hover:border-lab-border-strong hover:text-lab-text"
                aria-label="Hide panel"
              >
                <Icon name="close" size={12} />
              </button>
            </div>

            <div className="min-h-0 flex-1 space-y-3 overflow-y-auto pr-1">
              {tab === 'signal' ? (
                <>
                  <InputPanel />
                  <ExplainPanel />
                </>
              ) : tab === 'neuron' ? (
                <>
                  <NeuronInspector />
                  <ExplainPanel />
                </>
              ) : tab === 'view' ? (
                <ViewOptionsPanel />
              ) : (
                <TrainingControls compact />
              )}
            </div>
          </motion.aside>
        ) : null}
      </AnimatePresence>

      <Panel className="absolute bottom-3 left-1/2 hidden -translate-x-1/2 md:block" title="Live output layer" marker={false}>
        <div className="flex items-center gap-3">
          {engine.outputNeuronIds.map((id, index) => {
            const neuron = engine.getNeuron(id);
            const value = lastForward?.outputs[index] ?? 0;
            return (
              <div key={id} className="flex items-center gap-2 text-[11.5px]">
                <span className="font-mono text-lab-muted">{neuron?.label ?? id}</span>
                <span className="font-mono tabular-nums text-lab-accent">{fmt(value, 4)}</span>
                <Badge tone={value > threshold ? 'sage' : 'danger'}>{value > threshold ? 1 : 0}</Badge>
              </div>
            );
          })}
        </div>
      </Panel>
    </div>
  );
}
