import type { SVGProps } from 'react';

/**
 * The single icon set for the whole app.
 *
 * Every glyph is a stroked path on a 16×16 grid at 1.6px, so a 12px button icon and a
 * 24px nav icon keep the same optical weight. This replaces the mixed full-width Unicode
 * characters (＋ ✕ → ▶) the interface used to lean on: those rendered differently per
 * platform and could not be sized or coloured with the rest of the design system.
 */
const PATHS = {
  plus: 'M8 3.2v9.6M3.2 8h9.6',
  minus: 'M3.2 8h9.6',
  close: 'M4 4l8 8M12 4l-8 8',
  check: 'M3.5 8.5l3 3 6-7',
  play: 'M5.5 3.6v8.8L12.6 8Z',
  pause: 'M5.6 3.8v8.4M10.4 3.8v8.4',
  stop: 'M4.6 4.6h6.8v6.8H4.6z',
  reset: 'M3.4 8a4.6 4.6 0 1 1 1.5 3.4M3.2 5.6V8.2h2.6',
  trash: 'M3.6 5.2h8.8M6.4 5.2V3.6h3.2v1.6M4.8 5.2l.5 7.2h5.4l.5-7.2',
  wire: 'M3.2 12.8 12.8 3.2M5.6 3.2h7.2v7.2',
  arrowRight: 'M3.4 8h9.2M9 4.4 12.6 8 9 11.6',
  arrowDown: 'M8 3.4v9.2M4.4 9 8 12.6 11.6 9',
  chevronUp: 'M4 10l4-4 4 4',
  chevronDown: 'M4 6l4 4 4-4',
  chevronLeft: 'M10 4l-4 4 4 4',
  chevronRight: 'M6 4l4 4-4 4',
  info: 'M8 7.2v4.2M8 4.6h.01',
  alert: 'M8 2.4 14.4 13.6H1.6ZM8 6.8v3.4M8 11.6h.01',
  bolt: 'M9.2 2 4.4 9h3l-.8 5 4.8-7h-3Z',
  eye: 'M1.8 8S4.2 4 8 4s6.2 4 6.2 4-2.4 4-6.2 4S1.8 8 1.8 8Z',
  layers: 'M8 2.4 2 5.4l6 3 6-3-6-3ZM2 10.6l6 3 6-3',
  /** Navigation glyphs — same 16 grid and 1.6 stroke as every other icon. */
  dashboard: 'M2.4 2.4h4.8v4.8H2.4zM8.4 2.4h5.2v2.6H8.4zM8.4 6.2h5.2v7.4H8.4zM2.4 8.4h4.8v5.2H2.4z',
  cube: 'M8 2.2 13.4 5v6L8 13.8 2.6 11V5L8 2.2ZM8 8l5.4-3M8 8 2.6 5M8 8v5.8',
  menu: 'M3 4.6h10M3 8h10M3 11.4h6.4',
  sliders: 'M3 5h6M11 5h2M3 11h2M9 11h4M9 3.4v3.2M5 9.4v3.2',
  target: 'M8 2.6v2M8 11.4v2M2.6 8h2M11.4 8h2M8 8m-2.6 0a2.6 2.6 0 1 0 5.2 0a2.6 2.6 0 1 0-5.2 0',
  book: 'M3 3.4h4.2A1.8 1.8 0 0 1 8 5.2v7.4a1.6 1.6 0 0 0-1.6-1.4H3ZM13 3.4H8.8A1.8 1.8 0 0 0 8 5.2v7.4a1.6 1.6 0 0 1 1.4-1.4H13Z',
  save: 'M4 3.4h6.6L13 5.8V12H4ZM6 3.4V7h4V3.4',
  sparkline: 'M2.6 11.4 6 7l2.4 2.2 4-5.4',
} as const;

export type IconName = keyof typeof PATHS;

export interface IconProps extends SVGProps<SVGSVGElement> {
  name: IconName;
  size?: number;
}

export function Icon({ name, size = 14, className = '', ...rest }: IconProps) {
  const filled = name === 'play' || name === 'stop';
  return (
    <svg
      viewBox="0 0 16 16"
      width={size}
      height={size}
      aria-hidden
      focusable="false"
      className={`shrink-0 ${className}`}
      fill={filled ? 'currentColor' : 'none'}
      stroke={filled ? 'none' : 'currentColor'}
      strokeWidth={1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      {...rest}
    >
      <path d={PATHS[name]} />
    </svg>
  );
}
