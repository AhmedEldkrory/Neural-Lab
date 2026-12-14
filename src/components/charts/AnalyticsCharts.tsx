import { useMemo, type ReactNode } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { SessionHistoryPoint } from '../../engine';
import { formatNumber, PALETTE, SERIES } from '../../lib/colors';

/* Chart tokens — the same graphite/hairline/ivory the DOM uses, as concrete strings
   because SVG cannot read Tailwind classes. See src/lib/colors.ts. */
const AXIS_LINE = { stroke: PALETTE.gridSection };
const AXIS_TICK = { fill: PALETTE.muted, fontSize: 10 };
const GRID_LINE = PALETTE.grid;
/** Loss is the headline series, so it owns the interface accent; success stays sage. */
const LOSS = PALETTE.negative;
const ACCURACY = PALETTE.positive;
const DELTA = PALETTE.neuronActive;

interface TooltipEntry {
  name?: string | number;
  value?: string | number;
  color?: string;
  dataKey?: string | number;
}

function LabTooltip({
  active,
  payload,
  label,
  digits = 4,
}: {
  active?: boolean;
  payload?: TooltipEntry[];
  label?: string | number;
  digits?: number;
}) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="rounded-control border border-lab-border bg-lab-panel/95 px-2 py-1.5 shadow-lift">
      <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-lab-muted">epoch {String(label)}</div>
      {payload.map((entry, index) => (
        <div key={index} className="mt-0.5 flex items-center gap-2 text-[11px]">
          <span className="h-1.5 w-1.5 rounded-full" style={{ background: entry.color ?? LOSS }} />
          <span className="text-lab-muted">{entry.name}</span>
          <span className="ml-auto font-mono tabular-nums text-lab-text">
            {typeof entry.value === 'number' ? formatNumber(entry.value, digits) : String(entry.value)}
          </span>
        </div>
      ))}
    </div>
  );
}

function ChartShell({
  title,
  subtitle,
  height = 190,
  empty,
  emptyText = 'Train the network to populate this chart.',
  children,
}: {
  title: string;
  subtitle?: string;
  height?: number;
  empty: boolean;
  emptyText?: string;
  children: ReactNode;
}) {
  return (
    <div className="panel px-3 pb-2 pt-2.5">
      <div className="mb-1 flex items-baseline justify-between gap-2">
        <h3 className="text-section text-lab-text">{title}</h3>
        {subtitle ? <span className="font-mono text-[10px] tabular-nums text-lab-muted">{subtitle}</span> : null}
      </div>
      {empty ? (
        <div
          className="flex items-center justify-center rounded-control border border-dashed border-lab-border/70 bg-lab-well/40 text-[11px] text-lab-muted"
          style={{ height }}
        >
          {emptyText}
        </div>
      ) : (
        <div style={{ height }}>
          <ResponsiveContainer width="100%" height="100%">
            {children as React.ReactElement}
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}

export function LossChart({
  data,
  stopLoss,
  height = 190,
}: {
  data: SessionHistoryPoint[];
  stopLoss?: number;
  height?: number;
}) {
  const sparse = useMemo(() => thin(data), [data]);
  return (
    <ChartShell title="Loss vs Epoch" subtitle={`${data.length} epochs logged`} height={height} empty={data.length === 0}>
      <AreaChart data={sparse} margin={{ top: 6, right: 10, bottom: 0, left: -18 }}>
        <defs>
          <linearGradient id="lossFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={LOSS} stopOpacity={0.34} />
            <stop offset="100%" stopColor={LOSS} stopOpacity={0.02} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="2 4" stroke={GRID_LINE} />
        <XAxis dataKey="epoch" tick={AXIS_TICK} tickLine={false} axisLine={AXIS_LINE} type="number" domain={['dataMin', 'dataMax']} />
        <YAxis tick={AXIS_TICK} tickLine={false} axisLine={AXIS_LINE} width={54} />
        <Tooltip content={<LabTooltip digits={5} />} />
        {stopLoss !== undefined ? (
          <ReferenceLine y={stopLoss} stroke={ACCURACY} strokeDasharray="4 3" label={{ value: 'target', fill: ACCURACY, fontSize: 9, position: 'insideTopRight' }} />
        ) : null}
        <Area type="monotone" dataKey="loss" name="loss" stroke={LOSS} strokeWidth={1.8} fill="url(#lossFill)" isAnimationActive={false} dot={false} />
      </AreaChart>
    </ChartShell>
  );
}

export function AccuracyChart({ data, height = 190 }: { data: SessionHistoryPoint[]; height?: number }) {
  const sparse = useMemo(
    () => thin(data).map((point) => ({ ...point, accuracyPercent: Number((point.accuracy * 100).toFixed(2)) })),
    [data],
  );
  return (
    <ChartShell title="Accuracy vs Epoch" subtitle="samples on the correct side of the threshold" height={height} empty={data.length === 0}>
      <LineChart data={sparse} margin={{ top: 6, right: 10, bottom: 0, left: -18 }}>
        <CartesianGrid strokeDasharray="2 4" stroke={GRID_LINE} />
        <XAxis dataKey="epoch" tick={AXIS_TICK} tickLine={false} axisLine={AXIS_LINE} type="number" domain={['dataMin', 'dataMax']} />
        <YAxis tick={AXIS_TICK} tickLine={false} axisLine={AXIS_LINE} width={54} domain={[0, 100]} unit="%" />
        <Tooltip content={<LabTooltip digits={2} />} />
        <Line type="monotone" dataKey="accuracyPercent" name="accuracy" stroke={ACCURACY} strokeWidth={1.8} dot={false} isAnimationActive={false} />
      </LineChart>
    </ChartShell>
  );
}

/** Sum of squared weight changes per epoch — shows the optimiser slowing near a minimum. */
export function WeightDeltaChart({ data, height = 190 }: { data: SessionHistoryPoint[]; height?: number }) {
  const sparse = useMemo(() => thin(data), [data]);
  return (
    <ChartShell title="Weight change per epoch" subtitle="Σ (Δw)² applied by gradient descent" height={height} empty={data.length === 0}>
      <AreaChart data={sparse} margin={{ top: 6, right: 10, bottom: 0, left: -18 }}>
        <defs>
          <linearGradient id="deltaFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={DELTA} stopOpacity={0.3} />
            <stop offset="100%" stopColor={DELTA} stopOpacity={0.02} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="2 4" stroke={GRID_LINE} />
        <XAxis dataKey="epoch" tick={AXIS_TICK} tickLine={false} axisLine={AXIS_LINE} type="number" domain={['dataMin', 'dataMax']} />
        <YAxis tick={AXIS_TICK} tickLine={false} axisLine={AXIS_LINE} width={54} />
        <Tooltip content={<LabTooltip digits={5} />} />
        <Area type="monotone" dataKey="weightDelta" name="Δw²" stroke={DELTA} strokeWidth={1.8} fill="url(#deltaFill)" isAnimationActive={false} dot={false} />
      </AreaChart>
    </ChartShell>
  );
}

export interface WeightSample {
  epoch: number;
  label: string;
  value: number;
}

/** Individual connection weights drifting during training. */
export function WeightChart({ series, height = 190 }: { series: WeightSample[]; height?: number }) {
  const { rows, keys } = useMemo(() => {
    const byEpoch = new Map<number, Record<string, number | string>>();
    for (const sample of series) {
      const row = byEpoch.get(sample.epoch) ?? { epoch: sample.epoch };
      row[sample.label] = sample.value;
      byEpoch.set(sample.epoch, row);
    }
    const keys = Array.from(new Set(series.map((sample) => sample.label)));
    return { rows: Array.from(byEpoch.values()), keys };
  }, [series]);

  const colors = SERIES;

  return (
    <ChartShell title="Weights during training" subtitle={`${keys.length} tracked connections`} height={height} empty={rows.length === 0} emptyText="Start training to watch individual weights move.">
      <LineChart data={rows} margin={{ top: 6, right: 10, bottom: 0, left: -18 }}>
        <CartesianGrid strokeDasharray="2 4" stroke={GRID_LINE} />
        <XAxis dataKey="epoch" tick={AXIS_TICK} tickLine={false} axisLine={AXIS_LINE} type="number" domain={['dataMin', 'dataMax']} />
        <YAxis tick={AXIS_TICK} tickLine={false} axisLine={AXIS_LINE} width={54} />
        <Tooltip content={<LabTooltip digits={4} />} />
        {keys.map((key, index) => (
          <Line
            key={key}
            type="monotone"
            dataKey={key}
            name={key}
            stroke={colors[index % colors.length]}
            strokeWidth={1.3}
            dot={false}
            isAnimationActive={false}
          />
        ))}
      </LineChart>
    </ChartShell>
  );
}

/** Keep charts cheap: never render more than ~120 points. */
function thin<T>(points: T[], max = 120): T[] {
  if (points.length <= max) return points;
  const stride = Math.ceil(points.length / max);
  const kept = points.filter((_, index) => index % stride === 0);
  const last = points[points.length - 1];
  return kept[kept.length - 1] === last ? kept : [...kept, last];
}
