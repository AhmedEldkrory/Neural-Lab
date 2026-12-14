import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import { useLab } from './store/labStore';
import './index.css';

const container = document.getElementById('root');
if (!container) throw new Error('Missing #root element in index.html');

/**
 * Development-only helper: `?autotrain=1` starts the training run as soon as the
 * app mounts, optionally with `&speed=N` epochs per frame. Used for scripted demos
 * and headless verification; it calls the very same store actions the buttons do,
 * so nothing about the run is faked.
 */
if (import.meta.env.DEV) {
  const params = new URLSearchParams(window.location.search);
  if (params.get('autotrain') === '1') {
    const speed = Number(params.get('speed'));
    window.setTimeout(() => {
      const store = useLab.getState();
      if (Number.isFinite(speed) && speed > 0) store.patchConfig({ speed: Math.min(200, Math.round(speed)) });
      store.startTraining();
    }, 400);
  }
}

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
