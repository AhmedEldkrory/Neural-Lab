import { useEffect } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { useLab } from '../store/labStore';
import { Workspace } from '../components/three/Workspace';
import {
  BiasTable,
  InputPanel,
  LayerManager,
  QuickBuilder,
  StructurePanel,
  ViewOptionsPanel,
  WeightTable,
} from '../components/panels/BuilderPanels';
import { ConnectionInspector, ConnectionValidator, NeuronInspector } from '../components/panels/InspectorPanels';
import { Button, EASE } from '../components/ui/primitives';
import { Icon } from '../components/ui/icons';

export default function NetworkBuilderPage() {
  const ui = useLab((s) => s.ui);
  const toggleUi = useLab((s) => s.toggleUi);
  const setUi = useLab((s) => s.setUi);
  const connectHint = useLab((s) => s.connectHint);
  const engine = useLab((s) => s.engine);
  const fullyConnect = useLab((s) => s.fullyConnect);
  const randomizeWeights = useLab((s) => s.randomizeWeights);
  const simpleMode = ui.simpleMode;

  // Below their inline breakpoints the two tool columns float over the scene, so
  // never let both drawers cover the network at once — a buried canvas looks broken.
  const openPanel = (key: 'leftPanelOpen' | 'rightPanelOpen'): void => {
    const breakpoint = key === 'leftPanelOpen' ? 1024 : 1280;
    const other = key === 'leftPanelOpen' ? 'rightPanelOpen' : 'leftPanelOpen';
    if (!ui[key] && window.innerWidth < breakpoint && ui[other]) setUi(other, false);
    toggleUi(key);
  };

  useEffect(() => {
    // Run once on mount and on every resize: a window that shrinks below a panel's
    // inline breakpoint must not end up with two drawers stacked over the scene.
    const settle = (): void => {
      const state = useLab.getState();
      if (window.innerWidth < 1280 && state.ui.rightPanelOpen) setUi('rightPanelOpen', false);
      if (window.innerWidth < 1024 && state.ui.leftPanelOpen) setUi('leftPanelOpen', false);
    };
    settle();
    window.addEventListener('resize', settle);
    return () => window.removeEventListener('resize', settle);
  }, [setUi]);

  return (
    // The container is `relative` so the two tool columns can turn into overlay
    // drawers on narrow windows: a panel must never become unreachable, and an
    // unreachable layer manager means the whole editor looks broken.
    <div className="relative flex h-full min-h-0 gap-3 p-3 xl:p-4">
      <AnimatePresence initial={false}>
        {ui.leftPanelOpen ? (
          <motion.aside
            key="left"
            initial={{ width: 0, opacity: 0 }}
            animate={{ width: 320, opacity: 1 }}
            exit={{ width: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: EASE }}
            className="absolute bottom-3 left-0 top-3 z-40 shrink-0 overflow-hidden lg:static lg:z-auto"
          >
            <div className="h-full w-[320px] space-y-3 overflow-y-auto pr-1">
              <StructurePanel />
              <LayerManager />
              {!simpleMode ? <ViewOptionsPanel /> : null}
            </div>
          </motion.aside>
        ) : null}
      </AnimatePresence>

      <section className="flex min-w-0 flex-1 flex-col gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" variant="ghost" onClick={() => openPanel('leftPanelOpen')} title="Show or hide the structure tools">
            <Icon name={ui.leftPanelOpen ? 'chevronLeft' : 'chevronRight'} size={12} />
            {ui.leftPanelOpen ? 'Hide tools' : 'Tools'}
          </Button>
          <span className="chip">
            {engine.neuronCount} neurons · {engine.connectionCount} connections · {engine.layerCount} layers
          </span>
          <span className={`chip ${engine.isFullyConnected() ? 'text-lab-sage' : 'text-lab-gold'}`}>
            {engine.isFullyConnected() ? 'fully connected' : 'manual wiring'}
          </span>
          <Button size="sm" variant="outline" onClick={fullyConnect}>
            Fully connect all layers
          </Button>
          <Button size="sm" variant="ghost" onClick={randomizeWeights}>
            Randomise weights
          </Button>
          <Button size="sm" variant="ghost" onClick={() => toggleUi('simpleMode')} title="Hide or show the extra panels: view options and the connection checker.">
            {simpleMode ? 'Show all controls' : 'Show fewer controls'}
          </Button>
          <Button size="sm" variant="ghost" onClick={() => openPanel('rightPanelOpen')} className="ml-auto">
            <Icon name={ui.rightPanelOpen ? 'chevronRight' : 'chevronLeft'} size={12} />
            {ui.rightPanelOpen ? 'Hide inspector' : 'Inspector'}
          </Button>
        </div>

        {connectHint ? (
          <motion.p
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.16, ease: EASE }}
            className="flex items-center gap-2 rounded-card border border-lab-gold/35 bg-lab-gold/10 px-3 py-2 text-[11.5px] text-lab-text"
          >
            <Icon name="wire" size={13} className="shrink-0 text-lab-gold" />
            {connectHint}
          </motion.p>
        ) : (
          <p className="rounded-card border border-lab-border/60 bg-lab-well px-3 py-2 text-[11.5px] leading-relaxed text-lab-muted">
            <span className="text-lab-text">Three moves are all the builder needs:</span> click a sphere to select it —
            an add / wire / delete strip appears right above it · use the bar under the scene to add a neuron to any
            layer, add a hidden layer or delete one · the − / + steppers in “Layer manager” resize a layer in one click
            and its <span className="text-lab-danger">Delete layer</span> button removes it. Added neurons are wired
            automatically while the network is dense; invalid connections are refused with the exact reason.
          </p>
        )}

        <div className="panel min-h-0 flex-1 overflow-hidden">
          <Workspace overlay={<QuickBuilder />} />
        </div>
      </section>

      <AnimatePresence initial={false}>
        {ui.rightPanelOpen ? (
          <motion.aside
            key="right"
            initial={{ width: 0, opacity: 0 }}
            animate={{ width: 330, opacity: 1 }}
            exit={{ width: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: EASE }}
            className="absolute bottom-3 right-0 top-3 z-40 shrink-0 overflow-hidden xl:static xl:z-auto"
          >
            <div className="h-full w-[330px] space-y-3 overflow-y-auto pr-1">
              <NeuronInspector />
              <ConnectionInspector />
              {!simpleMode ? <ConnectionValidator /> : null}
              <InputPanel />
              <WeightTable />
              <BiasTable />
            </div>
          </motion.aside>
        ) : null}
      </AnimatePresence>
    </div>
  );
}
