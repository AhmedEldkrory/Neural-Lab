/**
 * Tailwind theme — the DOM half of the Neural Lab design system.
 *
 * Every colour is a CSS variable defined in src/index.css; the 3D scene uses the
 * same hues as hex through src/lib/colors.ts, and tests/theme.test.ts asserts the
 * two never drift apart. Opacity modifiers (`lab-accent/40`) keep working because
 * the variables hold "R G B" triplets.
 *
 * Identity: Warm Graphite × Burnt Orange × Muted Gold × Sage Green × Warm Ivory.
 */
/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        lab: {
          bg: 'rgb(var(--lab-bg) / <alpha-value>)',
          surface: 'rgb(var(--lab-surface) / <alpha-value>)',
          panel: 'rgb(var(--lab-panel) / <alpha-value>)',
          raised: 'rgb(var(--lab-raised) / <alpha-value>)',
          well: 'rgb(var(--lab-well) / <alpha-value>)',
          border: 'rgb(var(--lab-border) / <alpha-value>)',
          /** Hairlines that carry attention: focus, hover, active outlines. */
          'border-strong': 'rgb(var(--lab-border-strong) / <alpha-value>)',
          text: 'rgb(var(--lab-text) / <alpha-value>)',
          dim: 'rgb(var(--lab-dim) / <alpha-value>)',
          muted: 'rgb(var(--lab-muted) / <alpha-value>)',
          /** Burnt orange — primary actions, focus, live values. */
          accent: 'rgb(var(--lab-accent) / <alpha-value>)',
          /** Muted gold — highlights, pending states, warnings. */
          gold: 'rgb(var(--lab-gold) / <alpha-value>)',
          /** Sage green — success, positive weights, "converged". */
          sage: 'rgb(var(--lab-sage) / <alpha-value>)',
          /** Warm brick — errors and destructive actions only. */
          danger: 'rgb(var(--lab-danger) / <alpha-value>)',
          /** Deep variants: pressed tracks, sunken tints, 3D "well" fills. */
          'accent-deep': 'rgb(var(--lab-accent-deep) / <alpha-value>)',
          'gold-deep': 'rgb(var(--lab-gold-deep) / <alpha-value>)',
          'sage-deep': 'rgb(var(--lab-sage-deep) / <alpha-value>)',
          'danger-deep': 'rgb(var(--lab-danger-deep) / <alpha-value>)',
        },
      },
      fontFamily: {
        // The stacks live in src/index.css so CSS and Tailwind can never disagree.
        sans: ['var(--font-sans)'],
        display: ['var(--font-display)'],
        mono: ['var(--font-mono)'],
      },
      fontSize: {
        /** Page title. */
        'page': ['1.05rem', { lineHeight: '1.25rem', letterSpacing: '-0.015em', fontWeight: '600' }],
        /** Panel / card title. */
        'section': ['0.8125rem', { lineHeight: '1.1rem', letterSpacing: '-0.008em', fontWeight: '600' }],
        /** Body copy in dense panels. */
        'ui': ['0.75rem', { lineHeight: '1.15rem' }],
      },
      borderRadius: {
        control: '6px',
        card: '8px',
        plate: '10px',
      },
      boxShadow: {
        panel: 'var(--shadow-panel)',
        lift: 'var(--shadow-lift)',
        well: 'var(--shadow-well)',
      },
      transitionTimingFunction: {
        lab: 'cubic-bezier(0.16, 0.84, 0.28, 1)',
      },
      keyframes: {
        /** Loading / warm-up shimmer for progress bars and skeleton rows. */
        sheen: {
          '0%': { transform: 'translateX(-100%)' },
          '100%': { transform: 'translateX(320%)' },
        },
      },
      animation: {
        sheen: 'sheen 1.4s cubic-bezier(0.4, 0, 0.2, 1) infinite',
      },
    },
  },
  plugins: [],
};
