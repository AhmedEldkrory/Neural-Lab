import { AnimatePresence, motion } from 'framer-motion';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { SERIES } from '../../lib/colors';
import { Icon, type IconName } from './icons';

/* -------------------------------------------------------------------------- */
/* Motion + a11y helpers                                                      */
/* -------------------------------------------------------------------------- */

/** Standard easing for every interface transition in the app (see tailwind.config). */
export const EASE = [0.16, 0.84, 0.28, 1] as const;

/** `prefers-reduced-motion` is honoured by anything that animates a number or a list. */
export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(
    () => typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches,
  );
  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)');
    const sync = (): void => setReduced(query.matches);
    query.addEventListener('change', sync);
    return () => query.removeEventListener('change', sync);
  }, []);
  return reduced;
}

/**
 * Chases a changing value over ~200 ms so live statistics read as a counter instead
 * of a strobe. Purely presentational: the number it displays is always the real one.
 */
export function AnimatedNumber({
  value,
  format,
  className = '',
}: {
  value: number;
  format: (value: number) => string;
  className?: string;
}) {
  const reduced = useReducedMotion();
  const [shown, setShown] = useState(value);
  const from = useRef(value);
  const target = useRef(value);
  const started = useRef(0);
  const frame = useRef<number | null>(null);

  useEffect(() => {
    if (reduced || !Number.isFinite(value)) {
      setShown(value);
      from.current = value;
      target.current = value;
      return;
    }
    from.current = shown;
    target.current = value;
    started.current = performance.now();
    if (frame.current !== null) return; // A tween is already running; it retargets itself.
    const step = (now: number): void => {
      const t = Math.min(1, (now - started.current) / 200);
      const eased = 1 - (1 - t) * (1 - t);
      const next = from.current + (target.current - from.current) * eased;
      if (t >= 1) {
        frame.current = null;
        setShown(target.current);
        return;
      }
      setShown(next);
      frame.current = requestAnimationFrame(step);
    };
    frame.current = requestAnimationFrame(step);
    return () => {
      if (frame.current !== null) {
        cancelAnimationFrame(frame.current);
        frame.current = null;
      }
    };
    // `shown` is read deliberately: a new tween starts from whatever is on screen.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, reduced]);

  return <span className={`tabular-nums ${className}`}>{format(shown)}</span>;
}

/* -------------------------------------------------------------------------- */
/* Buttons                                                                    */
/* -------------------------------------------------------------------------- */

type ButtonVariant = 'primary' | 'outline' | 'ghost' | 'danger' | 'success';

/**
 * Ember is the only filled button in the system: one warm, high-contrast control per
 * view, everything else stays graphite. Brick is reserved for irreversible actions.
 */
const BUTTON_STYLES: Record<ButtonVariant, string> = {
  primary:
    'border-lab-accent bg-lab-accent text-lab-bg font-semibold hover:bg-lab-accent/88 hover:border-lab-accent/80',
  outline: 'border-lab-border bg-lab-well text-lab-text hover:border-lab-border-strong hover:bg-lab-raised',
  ghost: 'border-transparent bg-transparent text-lab-muted hover:bg-lab-raised/70 hover:text-lab-text',
  danger: 'border-lab-danger/45 bg-lab-danger/12 text-lab-danger hover:bg-lab-danger/22 hover:border-lab-danger/70',
  success: 'border-lab-sage/45 bg-lab-sage/12 text-lab-sage hover:bg-lab-sage/22 hover:border-lab-sage/70',
};

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: 'sm' | 'md';
  icon?: ReactNode;
}

export function Button({
  variant = 'outline',
  size = 'md',
  icon,
  className = '',
  children,
  ...rest
}: ButtonProps) {
  return (
    <button
      type="button"
      className={`inline-flex items-center justify-center gap-1.5 rounded-control border font-medium transition-[background-color,border-color,color,transform,box-shadow] duration-[130ms] ease-lab active:translate-y-[0.5px] disabled:pointer-events-none disabled:opacity-40 ${
        size === 'sm' ? 'px-2 py-1 text-[11.5px]' : 'px-3 py-1.5 text-[12.5px]'
      } ${variant === 'primary' ? 'shadow-[0_1px_0_rgb(255_255_255/0.2)_inset,0_6px_14px_-10px_rgb(0_0_0/0.9)]' : 'shadow-[0_1px_0_rgb(255_255_255/0.03)_inset]'} ${BUTTON_STYLES[variant]} ${className}`}
      {...rest}
    >
      {icon}
      {children}
    </button>
  );
}

/* -------------------------------------------------------------------------- */
/* Panels                                                                     */
/* -------------------------------------------------------------------------- */

export function Panel({
  title,
  subtitle,
  actions,
  children,
  collapsible = false,
  defaultOpen = true,
  marker = true,
  className = '',
  bodyClassName = '',
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  collapsible?: boolean;
  defaultOpen?: boolean;
  /** The small ember tick that marks a section heading. */
  marker?: boolean;
  className?: string;
  bodyClassName?: string;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className={`panel ${className}`}>
      <header className="flex items-center justify-between gap-3 border-b border-lab-border/50 px-3 py-2.5">
        <div className="flex min-w-0 items-start gap-2">
          {marker && open ? (
            <motion.span
              initial={{ scaleY: 0.4, opacity: 0 }}
              animate={{ scaleY: 1, opacity: 1 }}
              transition={{ duration: 0.18, ease: EASE }}
              className="mt-[3px] h-3.5 w-[2px] shrink-0 rounded-full bg-lab-accent/80"
            />
          ) : null}
          <div className="min-w-0">
            {title ? <h3 className="truncate text-section text-lab-text">{title}</h3> : null}
            {subtitle ? <p className="mt-0.5 truncate text-ui text-lab-muted">{subtitle}</p> : null}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {actions}
          {collapsible ? (
            <button
              type="button"
              onClick={() => setOpen((value) => !value)}
              className="rounded-control border border-lab-border/70 p-1 text-lab-muted transition hover:border-lab-border-strong hover:text-lab-text"
              aria-label={open ? 'Collapse panel' : 'Expand panel'}
              aria-expanded={open}
            >
              <Icon name={open ? 'chevronUp' : 'chevronDown'} size={12} />
            </button>
          ) : null}
        </div>
      </header>
      <AnimatePresence initial={false}>
        {open ? (
          <motion.div
            key="body"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: EASE }}
          >
            <div className={`px-3 py-3 ${bodyClassName}`}>{children}</div>
          </motion.div>
        ) : null}
      </AnimatePresence>
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* Form controls                                                              */
/* -------------------------------------------------------------------------- */

export function Field({
  label,
  hint,
  children,
  className = '',
}: {
  label: ReactNode;
  hint?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <label className={`block ${className}`}>
      <span className="label-xs">{label}</span>
      <div className="mt-1.5">{children}</div>
      {hint ? <p className="field-help">{hint}</p> : null}
    </label>
  );
}

export function NumberField({
  label,
  value,
  onChange,
  step = 0.1,
  min,
  max,
  hint,
  disabled,
}: {
  label: ReactNode;
  value: number;
  onChange: (value: number) => void;
  step?: number;
  min?: number;
  max?: number;
  hint?: ReactNode;
  disabled?: boolean;
}) {
  return (
    <Field label={label} hint={hint}>
      <input
        type="number"
        className="w-full text-[12.5px] disabled:opacity-50"
        value={Number.isFinite(value) ? Number(value.toFixed(4)) : 0}
        step={step}
        min={min}
        max={max}
        disabled={disabled}
        onChange={(event) => {
          const next = Number(event.target.value);
          if (Number.isFinite(next)) onChange(next);
        }}
      />
    </Field>
  );
}

export function Slider({
  label,
  value,
  onChange,
  min,
  max,
  step = 0.01,
  format,
  hint,
}: {
  label: ReactNode;
  value: number;
  onChange: (value: number) => void;
  min: number;
  max: number;
  step?: number;
  format?: (value: number) => string;
  hint?: ReactNode;
}) {
  return (
    <Field label={label} hint={hint}>
      <div className="flex items-center gap-3">
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(event) => onChange(Number(event.target.value))}
        />
        <span className="w-16 shrink-0 text-right font-mono text-[12px] tabular-nums text-lab-accent">
          {format ? format(value) : value.toFixed(2)}
        </span>
      </div>
    </Field>
  );
}

export interface Option {
  value: string;
  label: string;
}

export function Select({
  label,
  value,
  onChange,
  options,
  hint,
}: {
  label?: ReactNode;
  value: string;
  onChange: (value: string) => void;
  options: Option[];
  hint?: ReactNode;
}) {
  const control = (
    <div className="relative">
      <select
        className="w-full appearance-none pr-7 font-sans text-[12.5px]"
        value={value}
        onChange={(event) => onChange(event.target.value)}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
      <Icon
        name="chevronDown"
        size={13}
        aria-hidden
        className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-lab-muted"
      />
    </div>
  );
  return label ? <Field label={label} hint={hint}>{control}</Field> : <>{control}</>;
}

export function Toggle({
  label,
  checked,
  onChange,
  hint,
}: {
  label: ReactNode;
  checked: boolean;
  onChange: (checked: boolean) => void;
  hint?: ReactNode;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className="flex w-full items-center justify-between gap-3 rounded-control border border-lab-border/60 bg-lab-well px-2.5 py-1.5 text-left transition hover:border-lab-border-strong"
    >
      <span className="min-w-0">
        <span className="block truncate text-[12px] text-lab-text">{label}</span>
        {hint ? <span className="block truncate text-[10.5px] text-lab-muted">{hint}</span> : null}
      </span>
      <span
        className={`relative h-4 w-8 shrink-0 rounded-full border transition-colors duration-[160ms] ease-lab ${
          checked ? 'border-lab-accent/60 bg-lab-accent/30' : 'border-lab-border bg-lab-well'
        }`}
      >
        <motion.span
          className="absolute top-[2px] h-3 w-3 rounded-full bg-lab-text"
          animate={{ left: checked ? 18 : 3 }}
          transition={{ duration: 0.18, ease: EASE }}
          style={{ boxShadow: '0 1px 3px rgb(0 0 0 / 0.6)' }}
        />
      </span>
    </button>
  );
}

/** Segmented control — one row of mutually exclusive views (Simulator tabs, chart picks). */
export function Segmented<T extends string>({
  options,
  value,
  onChange,
  className = '',
}: {
  options: { value: T; label: ReactNode; title?: string }[];
  value: T;
  onChange: (value: T) => void;
  className?: string;
}) {
  return (
    <div className={`flex gap-0.5 rounded-control border border-lab-border/70 bg-lab-well p-0.5 ${className}`} role="tablist">
      {options.map((option) => {
        const active = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            role="tab"
            aria-selected={active}
            title={option.title}
            onClick={() => onChange(option.value)}
            className={`relative flex-1 rounded-control px-2 py-1 text-[11.5px] font-medium capitalize transition-colors duration-[130ms] ${
              active ? 'text-lab-bg' : 'text-lab-muted hover:text-lab-text'
            }`}
          >
            {active ? (
              <motion.span
                layoutId={`segment-${options.map((o) => o.value).join('-')}`}
                className="absolute inset-0 rounded-control bg-lab-accent"
                transition={{ duration: 0.2, ease: EASE }}
              />
            ) : null}
            <span className="relative">{option.label}</span>
          </button>
        );
      })}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Data display                                                               */
/* -------------------------------------------------------------------------- */

export type Tone = 'neutral' | 'accent' | 'sage' | 'gold' | 'danger' | 'ivory';

const BADGE_TONES: Record<Tone, string> = {
  neutral: 'border-lab-border/80 bg-lab-well text-lab-muted',
  accent: 'border-lab-accent/40 bg-lab-accent/12 text-lab-accent',
  sage: 'border-lab-sage/40 bg-lab-sage/12 text-lab-sage',
  gold: 'border-lab-gold/40 bg-lab-gold/12 text-lab-gold',
  danger: 'border-lab-danger/40 bg-lab-danger/12 text-lab-danger',
  ivory: 'border-lab-text/30 bg-lab-text/10 text-lab-text',
};

const TONE_TEXT: Record<Tone, string> = {
  neutral: 'text-lab-muted',
  accent: 'text-lab-accent',
  sage: 'text-lab-sage',
  gold: 'text-lab-gold',
  danger: 'text-lab-danger',
  ivory: 'text-lab-text',
};

const TONE_BAR: Record<Tone, string> = {
  neutral: 'bg-lab-muted/60',
  accent: 'bg-lab-accent',
  sage: 'bg-lab-sage',
  gold: 'bg-lab-gold',
  danger: 'bg-lab-danger',
  ivory: 'bg-lab-text',
};

export function Badge({
  tone = 'neutral',
  children,
  title,
}: {
  tone?: Tone;
  children: ReactNode;
  title?: string;
}) {
  return (
    <span
      title={title}
      className={`inline-flex items-center rounded-control border px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${BADGE_TONES[tone]}`}
    >
      {children}
    </span>
  );
}

export function Stat({
  label,
  value,
  hint,
  tone = 'accent',
}: {
  label: ReactNode;
  value: ReactNode;
  hint?: ReactNode;
  tone?: Tone;
}) {
  return (
    <div className="panel relative overflow-hidden px-3 py-2.5">
      <span className={`absolute left-0 top-0 h-full w-[2px] ${TONE_BAR[tone]} opacity-70`} />
      <div className="label-xs">{label}</div>
      <div className={`mt-1 font-mono text-[19px] font-semibold leading-tight tabular-nums ${TONE_TEXT[tone]}`}>
        {value}
      </div>
      {hint ? <div className="mt-0.5 text-[11px] leading-snug text-lab-muted">{hint}</div> : null}
    </div>
  );
}

export function ProgressBar({
  value,
  tone = 'accent',
  busy = false,
}: {
  value: number;
  tone?: Tone;
  /** Adds a slow sheen while a run is live, so a frozen bar reads as finished. */
  busy?: boolean;
}) {
  const percent = Math.max(0, Math.min(1, value)) * 100;
  return (
    <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-lab-well shadow-well">
      <motion.div
        className={`h-full ${TONE_BAR[tone]}`}
        initial={false}
        animate={{ width: `${percent}%` }}
        transition={{ duration: 0.28, ease: EASE }}
      />
      {busy ? (
        <motion.div
          className="pointer-events-none absolute inset-y-0 left-0 w-1/3 bg-gradient-to-r from-transparent via-white/25 to-transparent"
          animate={{ x: ['-100%', '320%'] }}
          transition={{ duration: 1.4, ease: 'linear', repeat: Infinity }}
        />
      ) : null}
    </div>
  );
}

export function EmptyState({
  title,
  children,
  icon = 'info',
}: {
  title: ReactNode;
  children?: ReactNode;
  icon?: IconName;
}) {
  return (
    <div className="rounded-card border border-dashed border-lab-border/70 bg-lab-well/40 px-3 py-6 text-center">
      <span className="mx-auto grid h-7 w-7 place-items-center rounded-full border border-lab-border/70 bg-lab-panel text-lab-muted">
        <Icon name={icon} size={14} />
      </span>
      <p className="mt-2 text-[12.5px] font-medium text-lab-text/90">{title}</p>
      {children ? <p className="mx-auto mt-1 max-w-sm text-[11px] leading-relaxed text-lab-muted">{children}</p> : null}
    </div>
  );
}

/** A quiet skeleton row for panels whose data has not arrived yet. */
export function Skeleton({ rows = 3 }: { rows?: number }) {
  return (
    <div className="space-y-1.5">
      {Array.from({ length: rows }, (_, index) => (
        <div
          key={index}
          className="h-3 overflow-hidden rounded-control bg-lab-well"
          style={{ width: `${92 - index * (12 / rows)}%` }}
        >
          <div className="h-full w-1/3 animate-sheen bg-lab-raised/70" />
        </div>
      ))}
    </div>
  );
}

export function KeyValue({ items }: { items: { key: ReactNode; value: ReactNode }[] }) {
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-3 text-[12px]">
      {items.map((item, index) => (
        <div key={index} className="contents">
          <dt className="border-t border-lab-border/30 py-1 text-lab-muted">{item.key}</dt>
          <dd className="truncate border-t border-lab-border/30 py-1 text-right font-mono tabular-nums text-lab-text">
            {item.value}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** Chart series colours, so every plot in the app pulls from one palette. */
export const seriesColor = (index: number): string => SERIES[index % SERIES.length];
