import { NeuralNetwork } from './NeuralNetwork';
import type { InitStrategy, NetworkSpec, TrainingConfig, TrainingSample } from './types';

export interface TrainingSessionOptions extends TrainingConfig {
  /** Weight initialisation scale (σ for gaussian, bound for uniform). */
  initScale: number;
  strategy: InitStrategy;
  /** Seed of the first attempt; each restart advances the seed by one. */
  seed: number;
  zeroBiases: boolean;
  /** 1 disables restarts. */
  maxAttempts: number;
  /** Epochs without enough progress before the session re-initialises. */
  stagnationPatience: number;
  /** Relative loss improvement that counts as progress. */
  minImprovement: number;
  /** Consecutive correct epochs required before declaring success. */
  stablePassesRequired: number;
  /** Do not accept a "pass" before this epoch (avoids counting lucky inits). */
  minEpochsBeforePass: number;
  /**
   * Keep training after the first stable pass until the loss is this low, so the
   * demo finishes with decisive outputs (0.9x / 0.0x) instead of borderline ones.
   */
  stopLoss: number;
}

export interface SessionHistoryPoint {
  epoch: number;
  attempt: number;
  loss: number;
  accuracy: number;
  mae: number;
  weightDelta: number;
  /** Magnitude summary so charts can show weight growth. */
  meanWeight: number;
}

export interface StepOutcome {
  /** Network spec after this epoch (weights/biases changed). */
  spec: NetworkSpec;
  /** Real forward pass of the demo sample, used to animate signals. */
  demo: { inputs: number[]; target: number[]; outputs: number[] };
  loss: number;
  accuracy: number;
  epoch: number;
  attempt: number;
  /** True when this epoch triggered a re-initialisation after stagnation. */
  restarted: boolean;
  converged: boolean;
  finished: boolean;
  /** Last measured per-output error, handy for the XOR scoreboard. */
  maxError: number;
}

const DEFAULTS: Omit<TrainingSessionOptions, 'learningRate' | 'epochs' | 'loss' | 'updateMode' | 'weightDecay' | 'threshold'> = {
  initScale: 1.2,
  strategy: 'gaussian',
  seed: 1,
  zeroBiases: true,
  maxAttempts: 6,
  stagnationPatience: 120,
  minImprovement: 0.01,
  stablePassesRequired: 5,
  minEpochsBeforePass: 25,
  stopLoss: 0.01,
};

/**
 * Drives one optimisation run epoch by epoch and exposes `step()` so the UI can
 * pace the animation. Restarts are honest: the network is re-initialised and
 * retrained from scratch, and success is only reported by inspecting the real
 * outputs of the trained model.
 */
export class TrainingSession {
  private readonly net: NeuralNetwork;

  private readonly samples: TrainingSample[];

  private options: TrainingSessionOptions;

  private epoch = 0;

  private attempt = 1;

  private bestLoss = Number.POSITIVE_INFINITY;

  private epochsSinceProgress = 0;

  private passStreak = 0;

  private converged = false;

  private finished = false;

  readonly history: SessionHistoryPoint[] = [];

  /** Rows of the last evaluation (outputs vs expectations) for scoreboards. */
  rows: ReturnType<NeuralNetwork['test']> = [];

  constructor(net: NeuralNetwork, samples: TrainingSample[], options: TrainingSessionOptions) {
    this.net = net;
    this.samples = samples;
    this.options = { ...DEFAULTS, ...options };
    this.reinitialise();
  }

  get currentEpoch(): number {
    return this.epoch;
  }

  get currentAttempt(): number {
    return this.attempt;
  }

  get isConverged(): boolean {
    return this.converged;
  }

  get isFinished(): boolean {
    return this.finished;
  }

  get targetEpochs(): number {
    return this.options.epochs;
  }

  get network(): NeuralNetwork {
    return this.net;
  }

  /** Live-tune hyper-parameters while a run is in flight (sliders in the UI). */
  configure(patch: Partial<TrainingSessionOptions>): void {
    this.options = { ...this.options, ...patch };
  }

  /** Re-initialise the weights for the current attempt (deterministic per seed). */
  private reinitialise(): void {
    this.net.initializeWeights({
      seed: this.options.seed + this.attempt - 1,
      strategy: this.options.strategy,
      scale: this.options.initScale,
      zeroBiases: this.options.zeroBiases,
    });
    this.bestLoss = Number.POSITIVE_INFINITY;
    this.epochsSinceProgress = 0;
    this.passStreak = 0;
  }

  /** Train exactly one epoch. Returns everything the visualiser needs. */
  step(): StepOutcome {
    if (this.finished) {
      return this.snapshot(false);
    }

    const stats = this.net.trainEpoch(this.samples, this.options);
    this.epoch += 1;
    this.history.push({
      epoch: this.epoch,
      attempt: this.attempt,
      loss: stats.loss,
      accuracy: stats.accuracy,
      mae: stats.mae,
      weightDelta: stats.weightDelta,
      meanWeight: this.net.weightMagnitude().mean,
    });

    const evaluated = this.net.test(this.samples, this.options.threshold);
    this.rows = evaluated;
    const allCorrect = evaluated.length > 0 && evaluated.every((row) => row.correct);

    // Progress detection for the stagnation guard.
    if (stats.loss < this.bestLoss * (1 - this.options.minImprovement)) {
      this.bestLoss = stats.loss;
      this.epochsSinceProgress = 0;
    } else {
      this.epochsSinceProgress += 1;
    }

    let restarted = false;
    if (allCorrect && this.epoch > this.options.minEpochsBeforePass) {
      this.passStreak += 1;
    } else {
      this.passStreak = 0;
    }

    if (this.passStreak >= this.options.stablePassesRequired) {
      this.converged = true;
      // Once solved, keep sharpening until the loss is decisive (or the budget ends).
      if (stats.loss <= this.options.stopLoss) this.finished = true;
      else if (this.epoch >= this.options.epochs) this.finished = true;
    } else if (this.epochsSinceProgress >= this.options.stagnationPatience) {
      if (this.attempt < this.options.maxAttempts) {
        this.attempt += 1;
        this.reinitialise();
        restarted = true;
      } else {
        this.finished = true; // given up: the scoreboard will show FAIL honestly
      }
    } else if (this.epoch >= this.options.epochs) {
      this.finished = true;
    }

    return this.snapshot(restarted);
  }

  /** Train until the run finishes, bounded by `maxSteps` epochs. */
  run(maxSteps = Number.POSITIVE_INFINITY): StepOutcome {
    let outcome = this.snapshot(false);
    let count = 0;
    while (!this.finished && count < maxSteps) {
      outcome = this.step();
      count += 1;
    }
    return outcome;
  }

  /** Rows of the current evaluation, recomputed from the live weights. */
  scoreboard(): ReturnType<NeuralNetwork['test']> {
    return this.net.test(this.samples, this.options.threshold);
  }

  /** Throw away progress and start again from attempt 1. */
  reset(): void {
    this.attempt = 1;
    this.epoch = 0;
    this.converged = false;
    this.finished = false;
    this.history.length = 0;
    this.rows = [];
    this.reinitialise();
  }

  private snapshot(restarted: boolean): StepOutcome {
    const demoSample = this.samples[0] ?? { inputs: [], target: [] };
    const outputs = this.net.predict(demoSample.inputs);
    const metrics = this.samples.length ? this.net.evaluate(this.samples, this.options.loss, this.options.threshold) : { loss: 0, accuracy: 0, mae: 0 };
    return {
      spec: this.net.toSpec(),
      demo: { inputs: [...demoSample.inputs], target: [...demoSample.target], outputs },
      loss: metrics.loss,
      accuracy: metrics.accuracy,
      epoch: this.epoch,
      attempt: this.attempt,
      restarted,
      converged: this.converged,
      finished: this.finished,
      maxError: this.rows.reduce((acc, row) => Math.max(acc, row.error), 0),
    };
  }
}

/** Convenience factory so pages never have to repeat the option plumbing. */
export const createSession = (
  net: NeuralNetwork,
  samples: TrainingSample[],
  options: Partial<TrainingSessionOptions> & Pick<TrainingSessionOptions, 'learningRate' | 'epochs' | 'loss' | 'updateMode' | 'threshold' | 'weightDecay'>,
): TrainingSession => new TrainingSession(net, samples, { ...DEFAULTS, ...options } as TrainingSessionOptions);
