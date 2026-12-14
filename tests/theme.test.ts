import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { PALETTE, SERIES } from '../src/lib/colors';

/**
 * The visual identity is a contract, and a contract nobody checks drifts.
 *
 * Three things can silently disagree in this app: the CSS variables in
 * src/index.css, the hex palette the 3D scene reads from src/lib/colors.ts, and the
 * Tailwind class names the components use. All three are asserted here, plus a ban
 * list for the generic-AI-dashboard looks this design deliberately replaced
 * (glass blur, neon glow, blue/violet hues, ad-hoc Unicode icons, off-scale radii).
 */
const ROOT = new URL('..', import.meta.url).pathname;
const SRC = join(ROOT, 'src');

const CSS_TOKENS: Record<string, string> = (() => {
  const css = readFileSync(join(SRC, 'index.css'), 'utf8');
  const found: Record<string, string> = {};
  for (const match of css.matchAll(/--lab-([a-z-]+):\s*(\d+)\s+(\d+)\s+(\d+)/g)) {
    found[match[1]] = `#${[match[2], match[3], match[4]]
      .map((channel) => Number(channel).toString(16).padStart(2, '0'))
      .join('')}`;
  }
  return found;
})();

/**
 * Hues that exist on both sides. `PALETTE` cannot be consumed by Tailwind (it reads
 * the variables above), so these pairs are the two ways of spelling one decision.
 */
const MIRRORS: { palette: keyof typeof PALETTE; token: string; role: string }[] = [
  { palette: 'text', token: 'text', role: 'warm ivory body copy' },
  { palette: 'dim', token: 'dim', role: 'secondary copy' },
  { palette: 'muted', token: 'muted', role: 'labels, chart axes' },
  { palette: 'positive', token: 'sage', role: 'positive weight / success' },
  { palette: 'positiveDeep', token: 'sage-deep', role: 'faint positive wire' },
  { palette: 'input', token: 'sage', role: 'input neuron' },
  { palette: 'negative', token: 'accent', role: 'negative weight / interface accent' },
  { palette: 'negativeDeep', token: 'accent-deep', role: 'faint negative wire' },
  { palette: 'output', token: 'accent', role: 'output neuron' },
  { palette: 'neuronActive', token: 'gold', role: 'hidden-layer activity, warnings' },
  { palette: 'connectSource', token: 'gold', role: 'neuron awaiting the far end of a wire' },
  { palette: 'gridSection', token: 'border', role: 'hairlines and section rules' },
];

const sourceFiles = (dir = SRC): string[] =>
  readdirSync(dir).flatMap((entry) => {
    const path = join(dir, entry);
    if (statSync(path).isDirectory()) return sourceFiles(path);
    return /\.(tsx?|css)$/.test(entry) ? [path] : [];
  });

const components = sourceFiles().filter((path) => path.endsWith('.tsx'));
const read = (path: string) => readFileSync(path, 'utf8');
const tagged = (pattern: RegExp, files: string[]) =>
  files.flatMap((path) => [...read(path).matchAll(pattern)].map((match) => `${path.slice(ROOT.length)}: ${match[0]}`));

describe('design tokens stay in sync', () => {
  it('defines every colour the palette mirrors', () => {
    for (const mirror of MIRRORS) {
      expect(CSS_TOKENS[mirror.token], `--lab-${mirror.token} (${mirror.role})`).toBeTruthy();
    }
  });

  it('keeps 3D hexes identical to the CSS variables', () => {
    for (const { palette, token, role } of MIRRORS) {
      expect(PALETTE[palette].toLowerCase(), `${String(palette)} vs --lab-${token} · ${role}`).toBe(
        CSS_TOKENS[token],
      );
    }
  });

  it('builds chart series only from palette hues', () => {
    const hues = new Set(Object.values(CSS_TOKENS));
    [...Object.values(PALETTE), ...SERIES].forEach((value) => {
      if (/^#[0-9a-f]{6}$/i.test(value)) hues.add(value.toLowerCase());
    });
    for (const colour of SERIES) {
      expect(hues.has(colour.toLowerCase()), `series colour ${colour} is not in the identity`).toBe(true);
    }
    // Loss, accuracy, weights and activations need four distinct lines at minimum.
    expect(SERIES.length).toBeGreaterThanOrEqual(4);
  });

  it('exposes every lab-* class the components actually use in Tailwind', () => {
    const config = readFileSync(join(ROOT, 'tailwind.config.js'), 'utf8');
    const block = config.slice(config.indexOf('lab: {'), config.indexOf('fontFamily'));
    const defined = new Set([...block.matchAll(/^\s+'?([a-z-]+)'?:/gm)].map((match) => match[1]));

    const used = new Set<string>();
    for (const path of components) {
      for (const match of read(path).matchAll(/lab-([a-z-]+?)(?:\/\d+)?(?=["'\s])/g)) used.add(match[1]);
    }
    const missing = [...used].filter((token) => !defined.has(token) && !CSS_TOKENS[token]);
    expect(missing, `these Tailwind classes silently resolve to nothing: ${missing.join(', ')}`).toEqual([]);
  });

  it('reads its font stacks from CSS so Tailwind can never disagree', () => {
    const css = read(join(SRC, 'index.css'));
    const config = readFileSync(join(ROOT, 'tailwind.config.js'), 'utf8');
    for (const stack of ['--font-sans', '--font-display', '--font-mono']) {
      expect(css).toContain(stack);
      expect(config).toContain(`var(${stack})`);
    }
    // A display face for headings, a UI face for text, a mono face for every numeral.
    expect(css).toContain('space-grotesk');
    expect(css).toContain('inter');
    expect(css).toContain('jetbrains-mono');
  });
});

describe('the rejected dashboard look stays rejected', () => {
  it('has no glassmorphism, glow, or off-scale radii', () => {
    expect(tagged(/backdrop-blur|shadow-glow|rounded-lg/g, [...components, join(SRC, 'index.css')])).toEqual([]);
  });

  it('has no navy / cyan / violet identity hues left', () => {
    expect(tagged(/\b(?:text|bg|border|from|to|via)-(?:blue|sky|indigo|violet|purple|fuchsia|cyan)-\d/g, components)).toEqual(
      [],
    );
    expect(tagged(/text-white/g, components)).toEqual([]);
  });

  it('draws icons from one set instead of Unicode glyphs', () => {
    // icons.tsx is excluded because its doc comment names the glyphs it replaced.
    const glyphFiles = components.filter((path) => !path.endsWith('ui/icons.tsx'));
    expect(tagged(/[＋✕✓◀▶▾▴↺⏸⏭⏹❯❮]/g, glyphFiles)).toEqual([]);
    // The icon set is the only place that hand-writes a stroked 16×16 path.
    const stray = components
      .filter((path) => !path.endsWith('ui/icons.tsx'))
      .flatMap((path) => [...read(path).matchAll(/viewBox="0 0 16 16"/g)].map(() => path.slice(ROOT.length)));
    expect([...new Set(stray)], 'hand-rolled icons').toEqual([]);
  });

  it('animates with the shared easing curve', () => {
    expect(tagged(/ease:\s*'ease(?:Out|In)'/g, components)).toEqual([]);
    expect(read(join(SRC, 'components/ui/primitives.tsx'))).toContain('export const EASE');
  });

  it('sets numerals in mono with tabular figures', () => {
    // Weights, biases and activations must not shuffle width as they train.
    const mono = tagged(/font-mono/g, components).length;
    expect(mono).toBeGreaterThan(40);
    expect(read(join(SRC, 'index.css'))).toContain('tabular-nums');
  });
});
