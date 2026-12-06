import { describe, expect, it } from 'vitest';
import { activate, cosineSimilarity, dotProduct, magnitude, polarVector, weightedSum } from '../src/chapters/grundlagen/neuronMath';

function expectWithinTolerance(actual: number, expected: number) {
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(1e-9);
}

describe('Neuron', () => {
  it('addiert gewichtete Eingänge und den Bias', () => {
    const inputs = [
      { input: 1.25, weight: -2 },
      { input: -0.5, weight: -0.4 },
      { input: 2, weight: 1.5 },
    ];
    expectWithinTolerance(weightedSum(inputs, -0.6), 0.1);
    expectWithinTolerance(weightedSum(inputs.map((entry) => ({ ...entry, weight: 0 })), -0.6), -0.6);
  });

  it.each([
    [-3, 0],
    [0, 0],
    [2.4, 2.4],
  ])('berechnet ReLU(%s)', (x, expected) => {
    expectWithinTolerance(activate('relu', x), expected);
  });

  // Referenzen aus x · erfc(−x/√2) / 2.
  it.each([
    [-8, -4.9767684594174555e-15],
    [-5, -0.0000014332578593959731],
    [-3, -0.004049694094890287],
    [-1, -0.15865525393145707],
    [0, 0],
    [1, 0.8413447460685429],
    [3, 2.99595030590511],
    [5, 4.99999856674214],
    [8, 7.999999999999995],
  ])('berechnet GELU(%s)', (x, expected) => {
    expectWithinTolerance(activate('gelu', x), expected);
  });

  it.each([
    [-3, 0.04742587317756678],
    [0, 0.5],
    [3, 0.9525741268224334],
  ])('berechnet Sigmoid(%s)', (x, expected) => {
    expectWithinTolerance(activate('sigmoid', x), expected);
  });
});

describe('Skalarprodukt und Winkelkosinus', () => {
  it('wandelt Winkel in Grad und Länge in kartesische Koordinaten um', () => {
    const vector = polarVector(240, 2);
    expectWithinTolerance(vector.x, -1);
    expectWithinTolerance(vector.y, -1.7320508075688772);
    expectWithinTolerance(magnitude(vector), 2);
  });

  it.each([
    [0, 6, 1],
    [60, 3, 0.5],
    [90, 0, 0],
    [120, -3, -0.5],
    [180, -6, -1],
  ])('berechnet Skalarprodukt und Kosinus bei %s Grad', (angle, product, cosine) => {
    const a = polarVector(15, 2);
    const b = polarVector(15 + angle, 3);
    expectWithinTolerance(dotProduct(a, b), product);
    expectWithinTolerance(cosineSimilarity(a, b)!, cosine);
  });

  it('liefert für einen Nullvektor Skalarprodukt null und keinen Winkelkosinus', () => {
    const a = { x: 0, y: 0 };
    const b = { x: 3, y: 4 };
    expectWithinTolerance(dotProduct(a, b), 0);
    expect(cosineSimilarity(a, b)).toBeNull();
    expect(cosineSimilarity(b, a)).toBeNull();
  });
});
