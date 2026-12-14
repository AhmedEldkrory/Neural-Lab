/**
 * Headless end-to-end verification of the mandatory XOR requirement.
 *
 *   npm run verify:xor
 *
 * It trains a real 2-2-1 sigmoid network with the shipped configuration and only
 * prints PASS when the trained model itself answers all four combinations
 * correctly. Exits with code 1 otherwise, so CI can gate on it.
 */
import { NeuralNetwork, TrainingSession, XOR_CONFIG, builder, getDataset } from '../src/engine';

/** Minimal declaration so the browser-oriented tsconfig stays happy. */
declare const process: { exit: (code: number) => never };

const dataset = getDataset(XOR_CONFIG.datasetId);
const samples = dataset.samples.map((sample) => ({ ...sample, inputs: [...sample.inputs], target: [...sample.target] }));

const runOnce = (seed: number) => {
  const network = new NeuralNetwork(builder.buildLayeredSpec('XOR', XOR_CONFIG.layerSizes, XOR_CONFIG.activation));
  network.initializeWeights({
    seed,
    strategy: XOR_CONFIG.initStrategy,
    scale: XOR_CONFIG.initScale,
    zeroBiases: XOR_CONFIG.session.zeroBiases,
  });

  const session = new TrainingSession(network, samples, {
    ...XOR_CONFIG.training,
    initScale: XOR_CONFIG.initScale,
    strategy: XOR_CONFIG.initStrategy,
    seed,
    ...XOR_CONFIG.session,
  });

  let last = session.step();
  while (!session.isFinished) {
    last = session.step();
    if (last.epoch % 25 === 0) {
      console.log(
        `  epoch ${String(last.epoch).padStart(4)}  loss ${last.loss.toFixed(6)}  accuracy ${(last.accuracy * 100).toFixed(0)}%  attempt ${last.attempt}`,
      );
    }
  }
  return { last, rows: session.scoreboard(), session };
};

console.log('Neural Lab — XOR verification');
console.log(`architecture ${XOR_CONFIG.layerSizes.join('-')} · ${XOR_CONFIG.activation} · ${XOR_CONFIG.training.loss}`);
console.log(`lr ${XOR_CONFIG.training.learningRate} · momentum ${XOR_CONFIG.training.momentum} · seed ${XOR_CONFIG.seed} · threshold ${XOR_CONFIG.training.threshold}\n`);

const primary = runOnce(XOR_CONFIG.seed);

console.log('\nFinal scoreboard (computed from the trained weights):');
for (const row of primary.rows) {
  console.log(
    `  A=${row.inputs[0]} B=${row.inputs[1]}  expected ${row.expected[0]}  predicted ${row.outputs[0].toFixed(4)}  → ${row.predicted}  ${row.correct ? 'ok' : 'WRONG'}`,
  );
}

const passed = primary.rows.length === 4 && primary.rows.every((row) => row.correct);
console.log(
  `\nRESULT: ${passed ? 'PASS' : 'FAIL'} — epochs ${primary.last.epoch}, attempts ${primary.last.attempt}, loss ${primary.last.loss.toFixed(6)}, converged ${primary.session.isConverged}`,
);

// A second, independent seed proves the recipe is not a one-in-a-million lottery.
console.log('\nReproducibility check with three other seeds:');
const extras = [1, 424242, 987654321].map((seed) => {
  const result = runOnce(seed);
  const ok = result.rows.every((row) => row.correct);
  console.log(`  seed ${seed}: ${ok ? 'PASS' : 'FAIL'} in ${result.last.epoch} epochs (${result.last.attempt} attempt(s), loss ${result.last.loss.toFixed(5)})`);
  return ok;
});

const allGreen = passed && extras.every(Boolean);
console.log(`\n${allGreen ? '✅ XOR requirement satisfied' : '❌ XOR requirement NOT satisfied'}`);
process.exit(allGreen ? 0 : 1);
