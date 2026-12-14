import { Suspense, lazy, useEffect, useRef, useState, type ComponentType, type LazyExoticComponent } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { useLab, type PageId } from './store/labStore';
import { MobileNav, NAV_ITEMS, Sidebar, TopBar, Toasts } from './components/layout/Shell';
import { EASE, Skeleton } from './components/ui/primitives';

const Dashboard = lazy(() => import('./pages/Dashboard'));
const NetworkBuilder = lazy(() => import('./pages/NetworkBuilder'));
const Simulator = lazy(() => import('./pages/Simulator'));
const TrainingLab = lazy(() => import('./pages/TrainingLab'));
const XorChallenge = lazy(() => import('./pages/XorChallenge'));
const LearningCenter = lazy(() => import('./pages/LearningCenter'));

/** Suspense fallback that reads as the page it is standing in for: a panel and its rows. */
function PageFallback() {
  return (
    <div className="h-full overflow-hidden p-4 xl:p-5">
      <div className="mx-auto flex max-w-[1500px] flex-col gap-3">
        <div className="panel px-3 py-3">
          <Skeleton rows={2} />
        </div>
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
          {[0, 1, 2, 3].map((index) => (
            <div key={index} className="panel px-3 py-4">
              <Skeleton rows={2} />
            </div>
          ))}
        </div>
        <div className="panel px-3 py-4">
          <Skeleton rows={5} />
        </div>
        <p className="label-xs animate-pulse">Preparing workspace</p>
      </div>
    </div>
  );
}

/**
 * Framer Motion drives its animations from `requestAnimationFrame`, which browsers
 * freeze completely in a hidden tab. `AnimatePresence mode="wait"` then never
 * finishes the exit animation, so the new page would never mount. Mirror the
 * fallback the training loop already uses: animate only while the tab is visible.
 */
function useAnimateRoutes(): boolean {
  const [visible, setVisible] = useState(() => typeof document !== 'undefined' && !document.hidden);

  useEffect(() => {
    const sync = (): void => setVisible(!document.hidden);
    sync();
    document.addEventListener('visibilitychange', sync);
    window.addEventListener('focus', sync);
    return () => {
      document.removeEventListener('visibilitychange', sync);
      window.removeEventListener('focus', sync);
    };
  }, []);

  return visible;
}

const PAGES: Record<PageId, LazyExoticComponent<ComponentType>> = {
  dashboard: Dashboard,
  builder: NetworkBuilder,
  simulator: Simulator,
  training: TrainingLab,
  xor: XorChallenge,
  learning: LearningCenter,
};

export default function App() {
  const page = useLab((s) => s.page);
  const setPage = useLab((s) => s.setPage);
  const animate = useAnimateRoutes();
  const hashReady = useRef(false);

  // Deep links: #/xor, #/builder, … so a view can be shared or reopened.
  useEffect(() => {
    const readHash = (): void => {
      const fromHash = window.location.hash.replace(/^#\/?/, '');
      if (NAV_ITEMS.some((item) => item.id === fromHash)) setPage(fromHash as PageId);
    };
    readHash();
    window.addEventListener('hashchange', readHash);
    return () => window.removeEventListener('hashchange', readHash);
  }, [setPage]);

  useEffect(() => {
    if (!hashReady.current) {
      hashReady.current = true;
      return;
    }
    const desired = `#/${page}`;
    if (window.location.hash !== desired) window.history.replaceState(null, '', desired);
  }, [page]);

  const ActivePage = PAGES[page];

  return (
    <div className="flex h-full w-full overflow-hidden">
      <Sidebar />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar />

        <main className="relative min-h-0 flex-1 overflow-hidden">
          <Suspense fallback={<PageFallback />}>
            {animate ? (
              <AnimatePresence mode="wait">
                <motion.div
                  key={page}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -4 }}
                  transition={{ duration: 0.16, ease: EASE }}
                  className="h-full"
                >
                  <ActivePage />
                </motion.div>
              </AnimatePresence>
            ) : (
              <div key={page} className="h-full">
                <ActivePage />
              </div>
            )}
          </Suspense>
        </main>

        <MobileNav />
      </div>

      <Toasts />
    </div>
  );
}
