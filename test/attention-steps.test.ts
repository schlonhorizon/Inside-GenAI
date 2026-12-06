import { readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import { ATTENTION_PROMPT, attentionCalculation, formatAttentionNumber } from '../src/chapters/attention/AttentionSteps';
import { getFact } from '../src/content/facts';
import { softmaxInPlace } from '../src/engine/core/ops';
import { ToyLanguageModel } from '../src/engine/lm';

// Vitest lädt hier keine YAML-Dateien. Die Prompt-Presets werden bei diesem festen Prompt nicht verwendet.
vi.mock('../content/examples.yaml', () => ({ default: {} }));

const toyDir = new URL('../public/data/toy/', import.meta.url);
const config = JSON.parse(readFileSync(new URL('config.json', toyDir), 'utf8'));
const vocab: string[] = JSON.parse(readFileSync(new URL('vocab.json', toyDir), 'utf8'));
const weights = Uint8Array.from(readFileSync(new URL('model.safetensors', toyDir))).buffer;
const toy = new ToyLanguageModel('toy', 'Spielzeugmodell', config, vocab, weights);

describe('Attention-Rechenweg', () => {
  it('zeigt die unveränderten Trace-Gewichte für alle Layer, Heads und Query-Positionen', async () => {
    const ids = toy.promptIds(ATTENTION_PROMPT);
    const trace = await toy.traceFor(ids, { attn: true, qkv: true });

    expect(trace.tokens).toEqual(ids);
    expect(trace.start).toBe(0);
    expect(trace.layers).toHaveLength(Number(getFact('toy', 'layers')));
    for (const layer of trace.layers) {
      expect(layer?.attn).toHaveLength(Number(getFact('toy', 'heads')));
      for (const [head, rows] of layer!.attn!.entries()) {
        expect(rows).toHaveLength(ids.length);
        for (const [query, weights] of rows.entries()) {
          const calculation = attentionCalculation(layer, head, query)!;
          expect(calculation.weights).toBe(weights);
          expect(calculation.masked.slice(query + 1)).toEqual(ids.slice(query + 1).map(() => -Infinity));
          expect(Array.from(weights.slice(query + 1))).toEqual(ids.slice(query + 1).map(() => 0));
          expect(calculation.masked.slice(0, query + 1)).toEqual(calculation.scaled.slice(0, query + 1));

          const normalized = Float32Array.from(calculation.masked);
          softmaxInPlace(normalized);
          expect(normalized).toEqual(weights);
        }
      }
    }
  });

  it('addiert die Values komponentenweise mit den aufgezeichneten Gewichten', async () => {
    const ids = toy.promptIds(ATTENTION_PROMPT);
    const { layers: [layer] } = await toy.traceFor(ids, { layers: [0], attn: true, qkv: true });
    const first = attentionCalculation(layer, 0, 0)!;
    expect(first.output).toEqual(layer!.v![0][0]);

    const second = attentionCalculation(layer, 0, 1)!;
    const [firstValue, secondValue] = layer!.v![0];
    const [firstWeight, secondWeight] = layer!.attn![0][1];
    expect(second.output).toEqual(firstValue.map((value, i) =>
      Math.fround(firstWeight * value) + secondWeight * secondValue[i],
    ));
  });

  it('formatiert Zahlen mit drei Nachkommastellen und die Maske mit Minus-Unendlich', () => {
    expect(formatAttentionNumber(1)).toBe('1,000');
    expect(formatAttentionNumber(-0.1255)).toBe('−0,126');
    expect(formatAttentionNumber(-0.0001)).toBe('0,000');
    expect(formatAttentionNumber(-Infinity)).toBe('−∞');
  });
});
