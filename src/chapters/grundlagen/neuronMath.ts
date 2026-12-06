export type Activation = 'relu' | 'gelu' | 'sigmoid';

export function weightedSum(inputs: readonly { input: number; weight: number }[], bias: number): number {
  return inputs.reduce((sum, { input, weight }) => sum + weight * input, 0) + bias;
}

function erf(x: number): number {
  const squared = x * x;
  let term = x;
  let sum = term;
  // Konvergente Reihe für exp(x²) · ∫₀ˣ exp(−t²) dt.
  for (let n = 1; Math.abs(term) > Number.EPSILON * Math.abs(sum); n++) {
    term *= (2 * squared) / (2 * n + 1);
    sum += term;
  }
  return (2 / Math.sqrt(Math.PI)) * Math.exp(-squared) * sum;
}

export function activate(kind: Activation, x: number): number {
  switch (kind) {
    case 'relu':
      return Math.max(0, x);
    case 'gelu':
      // Ab |x| = 8 trägt der abgeschnittene Rand weniger als 5e-15 bei.
      if (x <= -8) return 0;
      if (x >= 8) return x;
      return x * (1 + erf(x / Math.SQRT2)) / 2;
    case 'sigmoid':
      return 1 / (1 + Math.exp(-x));
  }
}

export type Vector = { x: number; y: number };

export function polarVector(angle: number, length: number): Vector {
  const radians = (angle * Math.PI) / 180;
  return { x: length * Math.cos(radians), y: length * Math.sin(radians) };
}

export function dotProduct(a: Vector, b: Vector): number {
  return a.x * b.x + a.y * b.y;
}

export function magnitude(vector: Vector): number {
  return Math.hypot(vector.x, vector.y);
}

export function cosineSimilarity(a: Vector, b: Vector): number | null {
  const lengths = magnitude(a) * magnitude(b);
  return lengths === 0 ? null : Math.max(-1, Math.min(1, dotProduct(a, b) / lengths));
}
