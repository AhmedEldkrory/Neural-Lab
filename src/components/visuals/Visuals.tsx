import { useEffect, useMemo, useRef, useState } from 'react';
import { useLab } from '../../store/labStore';
import { ACTIVATIONS, type ActivationName } from '../../engine';
import { Badge, Button, Panel } from '../ui/primitives';
import { Icon } from '../ui/icons';
import { heatColor, PALETTE } from '../../lib/colors';

const rgb = ([r, g, b]: [number, number, number]): string => `rgb(${r}, ${g}, ${b})`;

/** Small SVG plot of f(z) and f′(z) — real values from the engine, not a picture. */
export function ActivationPlot({ name, width = 132, height = 74 }: { name: ActivationName; width?: number; height?: number }) {
  const fn = ACTIVATIONS[name];
  const { curve, derivative, zeroY } = useMemo(() => {
    const samples = 48;
    const xs: number[] = [];
    const ys: number[] = [];
    const ds: number[] = [];
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (let i = 0; i <= samples; i += 1) {
      const z = -5 + (10 * i) / samples;
      const y = fn.apply(z);
      xs.push(z);
      ys.push(y);
      ds.push(fn.derivative(y));
      min = Math.min(min, y, ds[ds.length - 1]);
      max = Math.max(max, y, ...ds);
    }
    const pad = (max - min) * 0.12 || 1;
    const lo = min - pad;
    const hi = max + pad;
    const toPoint = (values: number[]) =>
      values
        .map((value, index) => {
          const x = ((xs[index] + 5) / 10) * width;
          const y = height - ((value - lo) / (hi - lo)) * height;
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(' ');
    return {
      curve: toPoint(ys),
      derivative: toPoint(ds),
      zeroY: height - ((0 - lo) / (hi - lo)) * height,
    };
  }, [fn, width, height]);

  return (
    <svg width={width} height={height} className="rounded-control border border-lab-border/60 bg-lab-well">
      <line x1={0} y1={zeroY} x2={width} y2={zeroY} stroke={PALETTE.grid} strokeWidth={1} />
      <line x1={width / 2} y1={0} x2={width / 2} y2={height} stroke={PALETTE.grid} strokeWidth={1} />
      <polyline points={derivative} fill="none" stroke={PALETTE.positive} strokeWidth={1.1} strokeDasharray="3 2" opacity={0.85} />
      <polyline points={curve} fill="none" stroke={PALETTE.negative} strokeWidth={1.7} />
    </svg>
  );
}

export function ActivationGallery() {
  const names = Object.keys(ACTIVATIONS) as ActivationName[];
  return (
    <Panel title="Activation functions" subtitle="Ember: f(z) · dashed sage: f′(z) — both plotted from the engine itself">
      <div className="grid gap-2.5 sm:grid-cols-2">
        {names.map((name) => {
          const fn = ACTIVATIONS[name];
          return (
            <div key={name} className="rounded-card border border-lab-border/60 bg-lab-well/40 p-2.5">
              <div className="flex items-center gap-2">
                <span className="text-[12px] font-semibold text-lab-text">{fn.label}</span>
                <Badge tone={name === 'linear' ? 'gold' : 'accent'}>
                  [{fn.range[0]}, {fn.range[1]}]
                </Badge>
              </div>
              <div className="mt-2 flex items-start gap-2">
                <ActivationPlot name={name} />
                <div className="min-w-0 flex-1">
                  <p className="font-mono text-[10.5px] leading-relaxed text-lab-accent">{fn.formula}</p>
                  <p className="mt-1 text-[11px] leading-relaxed text-lab-muted">{fn.description}</p>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </Panel>
  );
}

const RESOLUTION = 28;

/**
 * Heat-map of the trained network over the (A,B) square: every pixel is a real
 * forward pass. Recomputing is on demand so the training loop stays smooth.
 */
export function DecisionSurface({ className = '' }: { className?: string }) {
  const engine = useLab((s) => s.engine);
  const structureVersion = useLab((s) => s.structureVersion);
  const status = useLab((s) => s.training.status);
  const epoch = useLab((s) => s.training.epoch);
  const threshold = useLab((s) => s.config.threshold);
  const datasetId = useLab((s) => s.datasetId);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [stamp, setStamp] = useState<{ epoch: number; neurons: number } | null>(null);
  const [tick, setTick] = useState(0);

  const twoInputs = engine.inputNeuronIds.length === 2;
  const singleOutput = engine.outputNeuronIds.length === 1;

  useEffect(() => {
    if (!twoInputs || !singleOutput) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext('2d');
    if (!context) return;

    const size = RESOLUTION;
    canvas.width = size;
    canvas.height = size;
    const image = context.createImageData(size, size);
    for (let row = 0; row < size; row += 1) {
      for (let col = 0; col < size; col += 1) {
        // x / y are the two input axes of the surface; r / g / b below are colour channels.
        const x = col / (size - 1);
        const y = 1 - row / (size - 1);
        const value = engine.predict([x, y])[0] ?? 0;
        const index = (row * size + col) * 4;
        // Sequential heat scale from the palette: dark graphite ≈ 0, bright ivory ≈ 1.
        // Luminance rises monotonically, so the picture cannot flatter a bad output.
        const [r, g, b] = heatColor(Math.max(0, Math.min(1, value)));
        image.data[index] = r;
        image.data[index + 1] = g;
        image.data[index + 2] = b;
        image.data[index + 3] = 255;
      }
    }
    context.putImageData(image, 0, 0);
    setStamp({ epoch, neurons: engine.neuronCount });
    // Recompute when the topology changes or a run settles down.
  }, [engine, structureVersion, status, twoInputs, singleOutput, threshold, datasetId, tick]);

  if (!twoInputs || !singleOutput) {
    return (
      <div className={`panel grid place-items-center px-3 py-6 text-center text-[11px] text-lab-muted ${className}`}>
        The decision surface needs exactly 2 inputs and 1 output — the XOR-shaped networks.
      </div>
    );
  }

  return (
    <div className={`panel overflow-hidden ${className}`}>
      <div className="flex items-center gap-2 border-b border-lab-border/50 px-3 py-2">
        <h3 className="text-section text-lab-text">Decision surface</h3>
        <span className="font-mono text-[10px] tabular-nums text-lab-muted">
          {stamp ? `captured at epoch ${stamp.epoch}` : 'warming up'} · {datasetId.toUpperCase()}
        </span>
        <Button
          size="sm"
          variant="ghost"
          className="ml-auto"
          onClick={() => setTick((value) => value + 1)}
          title="Recompute the heat-map from the current weights"
        >
          <Icon name="reset" size={11} />
          Refresh
        </Button>
      </div>
      <div className="relative bg-lab-well p-1.5">
        <canvas
          ref={canvasRef}
          className="block h-full w-full rounded-[2px]"
          style={{ imageRendering: 'pixelated' }}
        />
        {/* The four XOR / logic corners, labelled with the expected answers. */}
        {[
          { x: 0, y: 0, label: '00' },
          { x: 1, y: 0, label: '10' },
          { x: 0, y: 1, label: '01' },
          { x: 1, y: 1, label: '11' },
        ].map((point) => (
          <span
            key={point.label}
            className="pointer-events-none absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border border-lab-text/80 bg-lab-well shadow-well"
            style={{ left: `calc(6px + ${point.x * 100}% - ${point.x * 12}px)`, top: `calc(6px + ${(1 - point.y) * 100}% - ${(1 - point.y) * 12}px)` }}
          />
        ))}
        <span className="pointer-events-none absolute bottom-1.5 right-2.5 font-mono text-[9px] uppercase tracking-[0.16em] text-lab-text/80">
          A →
        </span>
        <span className="pointer-events-none absolute left-2.5 top-1.5 font-mono text-[9px] uppercase tracking-[0.16em] text-lab-text/80">
          ↑ B
        </span>
      </div>
      <div className="flex items-center gap-2 px-3 py-1.5 font-mono text-[10px] text-lab-muted">
        <span className="h-2 w-8 rounded-sm" style={{ background: rgb(heatColor(0)) }} />
        output ≈ 0
        <span
          className="ml-auto h-2 w-8 rounded-sm"
          style={{ background: rgb(heatColor(1)) }}
        />
        output ≈ 1
      </div>
    </div>
  );
}
