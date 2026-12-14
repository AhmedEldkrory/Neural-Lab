import { useEffect } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { useLab, type PageId } from '../../store/labStore';
import { EASE, Button } from '../ui/primitives';
import { Icon, type IconName } from '../ui/icons';

export interface NavItem {
  id: PageId;
  label: string;
  short: string;
  /** Drawn from the single icon set in ../ui/icons, so nav weight never drifts. */
  icon: IconName;
  title: string;
  subtitle: string;
  /** Sidebar group heading this item sits under. */
  group: 'workbench' | 'study';
}

/** Single source of truth for navigation + page headings. */
export const NAV_ITEMS: NavItem[] = [
  {
    id: 'dashboard',
    group: 'workbench',
    label: 'Dashboard',
    short: 'Home',
    icon: 'dashboard',
    title: 'Dashboard',
    subtitle: 'Live overview of the network, the run and the data',
  },
  {
    id: 'builder',
    group: 'workbench',
    label: 'Network Builder',
    short: 'Build',
    icon: 'layers',
    title: 'Network Builder',
    subtitle: 'Add neurons, wire connections, edit weights and biases',
  },
  {
    id: 'simulator',
    group: 'workbench',
    label: '3D Simulator',
    short: '3D',
    icon: 'cube',
    title: '3D Simulator',
    subtitle: 'Watch real forward propagation travel through the workspace',
  },
  {
    id: 'training',
    group: 'workbench',
    label: 'Training Lab',
    short: 'Train',
    icon: 'sparkline',
    title: 'Training Lab',
    subtitle: 'Backpropagation, gradient descent and hyper-parameters',
  },
  {
    id: 'xor',
    group: 'workbench',
    label: 'XOR Challenge',
    short: 'XOR',
    icon: 'target',
    title: 'XOR Challenge',
    subtitle: 'The mandatory task: teach a real network exclusive-or',
  },
  {
    id: 'learning',
    group: 'study',
    label: 'Learning Center',
    short: 'Learn',
    icon: 'book',
    title: 'Learning Center',
    subtitle: 'Beginner-friendly explanations grounded in your live network',
  },
];

const GROUPS: { id: NavItem['group']; label: string }[] = [
  { id: 'workbench', label: 'Workbench' },
  { id: 'study', label: 'Study' },
];

/** Wordmark: three neuron columns wired front-to-back, drawn with the app's own hues. */
function BrandMark() {
  return (
    <span className="grid h-8 w-8 shrink-0 place-items-center rounded-control border border-lab-border bg-lab-well shadow-well">
      <svg viewBox="0 0 24 24" className="h-[18px] w-[18px]" fill="none" strokeWidth={1.5} strokeLinecap="round">
        <path d="M8 7.5 15 12M8 16.5 15 12" stroke="rgb(var(--lab-sage))" opacity={0.85} />
        <path d="M15 12h4" stroke="rgb(var(--lab-accent))" opacity={0.9} />
        <circle cx="7" cy="7.5" r="1.9" fill="rgb(var(--lab-sage))" />
        <circle cx="7" cy="16.5" r="1.9" fill="rgb(var(--lab-sage))" opacity={0.7} />
        <circle cx="15" cy="12" r="1.9" fill="rgb(var(--lab-gold))" />
        <circle cx="20.5" cy="12" r="1.5" fill="rgb(var(--lab-accent))" />
      </svg>
    </span>
  );
}

export function Sidebar() {
  const page = useLab((s) => s.page);
  const setPage = useLab((s) => s.setPage);
  const open = useLab((s) => s.ui.sidebarOpen);
  const toggleUi = useLab((s) => s.toggleUi);
  const neuronCount = useLab((s) => s.engine.neuronCount);
  const connectionCount = useLab((s) => s.engine.connectionCount);
  const layerCount = useLab((s) => s.engine.layerCount);
  const converged = useLab((s) => s.training.converged);

  return (
    <AnimatePresence initial={false}>
      {open ? (
        <motion.aside
          key="sidebar"
          initial={{ width: 0, opacity: 0 }}
          animate={{ width: 228, opacity: 1 }}
          exit={{ width: 0, opacity: 0 }}
          transition={{ duration: 0.22, ease: EASE }}
          className="relative z-20 hidden h-full shrink-0 overflow-hidden border-r border-lab-border/60 bg-lab-surface/80 md:block"
        >
          <div className="flex h-full w-[228px] flex-col">
            <div className="flex items-center gap-2.5 border-b border-lab-border/50 px-3.5 py-3.5">
              <BrandMark />
              <div className="min-w-0">
                <div className="font-display text-[14px] font-semibold tracking-[-0.015em] text-lab-text">
                  Neural<span className="text-lab-accent">Lab</span>
                </div>
                <div className="font-mono text-[9px] uppercase tracking-[0.22em] text-lab-muted">3D simulator</div>
              </div>
            </div>

            <nav className="flex-1 overflow-y-auto px-2 py-3">
              {GROUPS.map((group) => {
                const items = NAV_ITEMS.filter((item) => item.group === group.id);
                if (items.length === 0) return null;
                return (
                  <div key={group.id} className="mb-3">
                    <div className="label-xs px-2 pb-1.5">{group.label}</div>
                    <div className="space-y-0.5">
                      {items.map((item) => {
                        const active = item.id === page;
                        return (
                          <button
                            key={item.id}
                            type="button"
                            onClick={() => setPage(item.id)}
                            aria-current={active ? 'page' : undefined}
                            className={`group relative flex w-full items-center gap-2.5 rounded-control px-2.5 py-2 text-left text-[12.5px] transition-colors duration-[130ms] ${
                              active
                                ? 'bg-lab-raised/80 text-lab-text'
                                : 'text-lab-muted hover:bg-lab-raised/40 hover:text-lab-text'
                            }`}
                          >
                            {active ? (
                              <motion.span
                                layoutId="nav-active"
                                className="absolute left-0 top-1/2 h-[18px] w-[2px] -translate-y-1/2 rounded-full bg-lab-accent"
                                transition={{ duration: 0.2, ease: EASE }}
                              />
                            ) : null}
                            <Icon
                              name={item.icon}
                              size={15}
                              className={`shrink-0 transition-colors ${
                                active ? 'text-lab-accent' : 'text-lab-muted group-hover:text-lab-text'
                              }`}
                            />
                            <span className="truncate font-medium">{item.label}</span>
                            {item.id === 'xor' ? (
                              <span
                                className={`ml-auto rounded-control border px-1 py-[1px] font-mono text-[9px] uppercase tracking-[0.16em] ${
                                  converged
                                    ? 'border-lab-sage/40 bg-lab-sage/12 text-lab-sage'
                                    : 'border-lab-border/70 text-lab-muted'
                                }`}
                              >
                                {converged ? 'solved' : 'task'}
                              </span>
                            ) : null}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </nav>

            <div className="border-t border-lab-border/50 px-3.5 py-3">
              <div className="label-xs mb-1.5">Network in memory</div>
              <dl className="space-y-1 font-mono text-[11px] tabular-nums">
                {[
                  ['layers', layerCount],
                  ['neurons', neuronCount],
                  ['weights', connectionCount],
                ].map(([label, value]) => (
                  <div key={String(label)} className="flex items-baseline justify-between">
                    <dt className="text-lab-muted">{label}</dt>
                    <dd className="text-lab-text">{value}</dd>
                  </div>
                ))}
              </dl>
              <button
                type="button"
                onClick={() => toggleUi('sidebarOpen')}
                className="mt-2.5 flex w-full items-center justify-center gap-1.5 rounded-control border border-lab-border/60 py-1 font-mono text-[10px] uppercase tracking-[0.16em] text-lab-muted transition hover:border-lab-border-strong hover:text-lab-text"
              >
                <Icon name="chevronLeft" size={12} />
                Collapse
              </button>
            </div>
          </div>
        </motion.aside>
      ) : (
        <div key="sidebar-closed" className="hidden w-0 shrink-0 md:block" />
      )}
    </AnimatePresence>
  );
}

const STATUS_TONE: Record<string, { dot: string; text: string; label: string }> = {
  idle: { dot: 'bg-lab-muted', text: 'text-lab-muted', label: 'Idle' },
  running: { dot: 'bg-lab-accent', text: 'text-lab-accent', label: 'Training' },
  paused: { dot: 'bg-lab-gold', text: 'text-lab-gold', label: 'Paused' },
  finished: { dot: 'bg-lab-sage', text: 'text-lab-sage', label: 'Finished' },
  stopped: { dot: 'bg-lab-danger', text: 'text-lab-danger', label: 'Stopped' },
};

export function TopBar() {
  const page = useLab((s) => s.page);
  const ui = useLab((s) => s.ui);
  const toggleUi = useLab((s) => s.toggleUi);
  const training = useLab((s) => s.training);
  const epochs = useLab((s) => s.config.epochs);
  const threshold = useLab((s) => s.config.threshold);
  const startTraining = useLab((s) => s.startTraining);
  const pauseTraining = useLab((s) => s.pauseTraining);
  const resumeTraining = useLab((s) => s.resumeTraining);

  const meta = NAV_ITEMS.find((item) => item.id === page) ?? NAV_ITEMS[0];
  const tone = STATUS_TONE[training.status] ?? STATUS_TONE.idle;
  const progress = epochs > 0 ? Math.min(1, training.epoch / epochs) : 0;

  return (
    <header className="relative z-10 flex shrink-0 flex-wrap items-center gap-3 border-b border-lab-border/60 bg-lab-surface px-3.5 py-2.5">
      {!ui.sidebarOpen ? (
        <Button size="sm" variant="ghost" onClick={() => toggleUi('sidebarOpen')} aria-label="Open navigation">
          <Icon name="menu" size={14} />
        </Button>
      ) : null}

      <div className="min-w-0 flex-1">
        <h1 className="truncate text-page font-display text-lab-text">{meta.title}</h1>
        <p className="truncate text-ui text-lab-muted">{meta.subtitle}</p>
      </div>

      {/* Instrument readout — one bordered well, hairline-separated fields. */}
      <div className="flex items-center gap-0 rounded-control border border-lab-border/70 bg-lab-well shadow-well">
        <div className="flex items-center gap-2 px-2.5 py-1.5">
          <span className="relative grid h-1.5 w-1.5 place-items-center">
            <span className={`h-1.5 w-1.5 rounded-full ${tone.dot}`} />
            {training.status === 'running' ? (
              <span className={`absolute inset-0 animate-ping rounded-full ${tone.dot} opacity-60`} />
            ) : null}
          </span>
          <span className={`text-[11px] font-medium ${tone.text}`}>{tone.label}</span>
        </div>
        <span className="h-6 w-px bg-lab-border/60" />
        <span className="px-2.5 py-1.5 font-mono text-[11px] tabular-nums text-lab-muted">
          epoch <span className="text-lab-text">{training.epoch}</span>
          <span className="text-lab-muted">/{epochs}</span>
        </span>
        <span className="h-6 w-px bg-lab-border/60" />
        <span className="px-2.5 py-1.5 font-mono text-[11px] tabular-nums text-lab-muted">
          loss <span className="text-lab-accent">{training.loss.toFixed(4)}</span>
        </span>
        <span className="hidden h-6 w-px bg-lab-border/60 lg:block" />
        <span className="hidden px-2.5 py-1.5 font-mono text-[11px] tabular-nums text-lab-muted lg:inline">
          acc <span className="text-lab-sage">{(training.accuracy * 100).toFixed(1)}%</span>
          <span className="text-lab-muted"> @ {threshold.toFixed(2)}</span>
        </span>
        {training.converged ? (
          <span className="ml-1.5 rounded-control border border-lab-sage/40 bg-lab-sage/12 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-[0.16em] text-lab-sage">
            solved
          </span>
        ) : null}
      </div>

      {training.status === 'running' ? (
        <Button size="sm" variant="outline" onClick={pauseTraining}>
          <Icon name="pause" size={12} />
          Pause
        </Button>
      ) : training.status === 'paused' ? (
        <Button size="sm" variant="primary" onClick={resumeTraining}>
          <Icon name="play" size={12} />
          Resume
        </Button>
      ) : (
        <Button size="sm" variant="primary" onClick={startTraining}>
          <Icon name="play" size={12} />
          Train
        </Button>
      )}

      {/* Epoch progress rail: the whole window width doubles as a progress bar. */}
      <motion.div
        className="pointer-events-none absolute bottom-0 left-0 h-[2px] bg-lab-accent/80"
        initial={false}
        animate={{ width: `${progress * 100}%`, opacity: training.status === 'running' ? 1 : 0.35 }}
        transition={{ duration: 0.24, ease: EASE }}
      />
    </header>
  );
}

/** Errors and confirmations surface here instead of blocking dialogs. */
export function Toasts() {
  const error = useLab((s) => s.error);
  const notice = useLab((s) => s.notice);
  const clearMessage = useLab((s) => s.clearMessage);
  const clearNotice = useLab((s) => s.clearNotice);

  useEffect(() => {
    if (!error) return;
    const timer = window.setTimeout(clearMessage, 7000);
    return () => window.clearTimeout(timer);
  }, [error, clearMessage]);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(clearNotice, 4200);
    return () => window.clearTimeout(timer);
  }, [notice, clearNotice]);

  return (
    <div className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-[min(92vw,380px)] flex-col gap-2">
      <AnimatePresence>
        {error ? (
          <motion.div
            key={`e-${error}`}
            initial={{ opacity: 0, y: 12, scale: 0.985 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.985 }}
            transition={{ duration: 0.2, ease: EASE }}
            role="status"
            className="panel pointer-events-auto relative overflow-hidden border-lab-danger/45 bg-lab-panel/95 px-3 py-2.5 pl-4 text-[12px] text-lab-text shadow-lift"
          >
            <span className="absolute left-0 top-0 h-full w-[2px] bg-lab-danger" />
            <div className="flex items-start gap-2">
              <Icon name="alert" size={13} className="mt-px shrink-0 text-lab-danger" />
              <span className="leading-snug">{error}</span>
              <button
                type="button"
                onClick={clearMessage}
                aria-label="Dismiss error"
                className="ml-auto shrink-0 rounded-control px-1 text-lab-muted transition hover:text-lab-text"
              >
                <Icon name="close" size={11} />
              </button>
            </div>
          </motion.div>
        ) : null}
        {notice ? (
          <motion.div
            key={`n-${notice}`}
            initial={{ opacity: 0, y: 12, scale: 0.985 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.985 }}
            transition={{ duration: 0.2, ease: EASE }}
            role="status"
            className="panel pointer-events-auto relative overflow-hidden border-lab-accent/35 bg-lab-panel/95 px-3 py-2 pl-4 text-[12px] text-lab-text shadow-lift"
          >
            <span className="absolute left-0 top-0 h-full w-[2px] bg-lab-accent" />
            <div className="flex items-start gap-2">
              <Icon name="info" size={13} className="mt-px shrink-0 text-lab-accent" />
              <span className="leading-snug">{notice}</span>
              <button
                type="button"
                onClick={clearNotice}
                aria-label="Dismiss message"
                className="ml-auto shrink-0 rounded-control px-1 text-lab-muted transition hover:text-lab-text"
              >
                <Icon name="close" size={11} />
              </button>
            </div>
          </motion.div>
        ) : null}
      </AnimatePresence>
    </div>
  );
}

/** Hamburger rail shown when the sidebar is collapsed on small screens. */
export function MobileNav() {
  const page = useLab((s) => s.page);
  const setPage = useLab((s) => s.setPage);
  return (
    <nav className="flex shrink-0 gap-1 overflow-x-auto border-t border-lab-border/60 bg-lab-surface px-2 py-1.5 md:hidden">
      {NAV_ITEMS.map((item) => {
        const active = item.id === page;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => setPage(item.id)}
            aria-current={active ? 'page' : undefined}
            className={`relative shrink-0 rounded-control px-2.5 py-1.5 text-[11.5px] font-medium transition-colors ${
              active ? 'bg-lab-raised text-lab-text' : 'text-lab-muted'
            }`}
          >
            {item.short}
            {active ? (
              <motion.span
                layoutId="mobile-nav-active"
                className="absolute inset-x-2 -bottom-[3px] h-[2px] rounded-full bg-lab-accent"
                transition={{ duration: 0.2, ease: EASE }}
              />
            ) : null}
          </button>
        );
      })}
    </nav>
  );
}
