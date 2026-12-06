import { describe, expect, it } from 'vitest';
import {
  makeTinyNetData,
  makeTinyNetParameters,
  PARAMETER_COUNT,
  tinyNetGradient,
  tinyNetLoss,
  tinyNetStep,
} from '../src/engine/training/tinynet';

describe('TinyNet', () => {
  it('initialisiert alle Gewichte und Biases des Netzes 2 → 4 → 1', () => {
    expect(PARAMETER_COUNT).toBe(17);
    expect(makeTinyNetParameters()).toHaveLength(PARAMETER_COUNT);
  });

  it('berechnet für jeden Parameter den Gradienten der binären Kreuzentropie', () => {
    const { train } = makeTinyNetData();
    const params = makeTinyNetParameters();
    const analytical = tinyNetGradient(params, train);
    const epsilon = 1e-5;

    for (let i = 0; i < params.length; i++) {
      const plus = [...params];
      const minus = [...params];
      plus[i] += epsilon;
      minus[i] -= epsilon;
      const numeric = (tinyNetLoss(plus, train) - tinyNetLoss(minus, train)) / (2 * epsilon);
      const relativeError = Math.abs(analytical[i] - numeric) / Math.max(Math.abs(analytical[i]), Math.abs(numeric), 1e-8);
      expect(relativeError, `Parameter ${i + 1}`).toBeLessThanOrEqual(1e-4);
    }
  });

  it('senkt den Fehler auf separaten Testpunkten in höchstens 2000 Schritten', () => {
    const { train, test } = makeTinyNetData();
    let params = makeTinyNetParameters();
    let loss = tinyNetLoss(params, test);
    expect(loss).toBeGreaterThan(0.6);

    for (let i = 0; i < 2000 && loss >= 0.2; i++) {
      params = tinyNetStep(params, train);
      loss = tinyNetLoss(params, test);
    }

    expect(loss).toBeLessThan(0.2);
  });
});
