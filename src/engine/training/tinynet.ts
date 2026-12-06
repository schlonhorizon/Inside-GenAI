import { mulberry32 } from '../sampling';

export const HIDDEN_UNITS = 4;
export const OUTPUT_OFFSET = HIDDEN_UNITS * 3;
export const PARAMETER_COUNT = OUTPUT_OFFSET + HIDDEN_UNITS + 1;

export interface TinyNetPoint {
  x1: number;
  x2: number;
  label: 0 | 1;
}

export function makeTinyNetData(seed = 2026) {
  const random = mulberry32(seed);

  function makeClouds(pointsPerClass: number): TinyNetPoint[] {
    const points: TinyNetPoint[] = [];
    for (const label of [0, 1] as const) {
      const direction = 2 * label - 1;
      for (let i = 0; i < pointsPerClass; i++) {
        const angle = random() * 2 * Math.PI;
        const radius = Math.sqrt(random());
        const along = radius * Math.cos(angle) * 0.53;
        const across = radius * Math.sin(angle) * 0.23;
        points.push({
          x1: direction * 0.43 + 0.8 * along + 0.6 * across,
          x2: direction * 0.33 - 0.6 * along + 0.8 * across,
          label,
        });
      }
    }
    return points;
  }

  return { train: makeClouds(24), test: makeClouds(16) };
}

export function makeTinyNetParameters(seed = 42): number[] {
  const random = mulberry32(seed);
  return Array.from({ length: PARAMETER_COUNT }, () => (random() - 0.5) * 0.8);
}

// Je verborgenem Neuron liegen zwei Gewichte und ein Bias beisammen.
// Darauf folgen die vier Ausgangsgewichte und der Ausgangsbias.
function forward(params: readonly number[], x1: number, x2: number, hidden?: number[]): number {
  let logit = params[PARAMETER_COUNT - 1];
  for (let unit = 0; unit < HIDDEN_UNITS; unit++) {
    const i = unit * 3;
    const activation = Math.tanh(params[i] * x1 + params[i + 1] * x2 + params[i + 2]);
    if (hidden) hidden[unit] = activation;
    logit += params[OUTPUT_OFFSET + unit] * activation;
  }
  return logit;
}

function sigmoid(logit: number): number {
  return 1 / (1 + Math.exp(-logit));
}

export function tinyNetProbability(params: readonly number[], x1: number, x2: number): number {
  return sigmoid(forward(params, x1, x2));
}

export function tinyNetLoss(params: readonly number[], data: readonly TinyNetPoint[]): number {
  let loss = 0;
  for (const { x1, x2, label } of data) {
    const logit = forward(params, x1, x2);
    // Binäre Kreuzentropie direkt aus dem Logit, auch bei p nahe 0 oder 1 stabil.
    loss += Math.max(logit, 0) - label * logit + Math.log1p(Math.exp(-Math.abs(logit)));
  }
  return loss / data.length;
}

export function tinyNetGradient(params: readonly number[], data: readonly TinyNetPoint[]): number[] {
  const gradient = Array<number>(PARAMETER_COUNT).fill(0);
  const hidden = Array<number>(HIDDEN_UNITS);

  for (const { x1, x2, label } of data) {
    // Die Ableitung von Sigmoid und Kreuzentropie ergibt zusammen p − y.
    const error = sigmoid(forward(params, x1, x2, hidden)) - label;
    gradient[PARAMETER_COUNT - 1] += error;

    for (let unit = 0; unit < HIDDEN_UNITS; unit++) {
      const outputWeight = OUTPUT_OFFSET + unit;
      const activation = hidden[unit];
      gradient[outputWeight] += error * activation;

      const delta = error * params[outputWeight] * (1 - activation * activation);
      const i = unit * 3;
      gradient[i] += delta * x1;
      gradient[i + 1] += delta * x2;
      gradient[i + 2] += delta;
    }
  }

  return gradient.map((value) => value / data.length);
}

export function tinyNetStep(params: readonly number[], train: readonly TinyNetPoint[], rate = 0.3): number[] {
  const gradient = tinyNetGradient(params, train);
  return params.map((value, i) => value - rate * gradient[i]);
}
