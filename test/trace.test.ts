import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { configFromHf, LlamaModel, loadLlamaWeights } from '../src/engine/model/llama';
import { parseSafeTensors } from '../src/engine/model/safetensors';
import { rankOrder, softmax } from '../src/engine/sampling';
import { WordTokenizer } from '../src/engine/tokenizer/word';
import type { TraceOptions } from '../src/engine/trace';

const fixtures = new URL('./fixtures/', import.meta.url);
const toyDir = new URL('../public/data/toy/', import.meta.url);
const readJson = (file: string, dir: URL) => JSON.parse(readFileSync(new URL(file, dir), 'utf8'));

function fixture(dir: URL, config: string, weights: string, precision = 'f32') {
  const cfg = configFromHf(readJson(config, dir));
  const buf = readFileSync(new URL(weights, dir));
  const st = parseSafeTensors(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  const w = loadLlamaWeights(st, cfg, precision);
  return (maxSeq = cfg.maxPos) => new LlamaModel(cfg, w, maxSeq);
}

const mini = fixture(fixtures, 'tiny-llama.config.json', 'tiny-llama.safetensors');
const miniInt8 = fixture(fixtures, 'tiny-llama.config.json', 'tiny-llama.safetensors', 'q8g16+s16');
const toy = fixture(toyDir, 'config.json', 'model.safetensors');
const miniIds: number[] = readJson('tiny-llama.reference.json', fixtures).tokens;
const words = new WordTokenizer(readJson('vocab.json', toyDir));
const toyIds = [words.bosId, ...words.encode('die hauptstadt von frankreich ist').map(({ id }) => id)];
const all: TraceOptions = {
  attn: true,
  qkv: true,
  residNorm: true,
  attnOutNorm: true,
  mlpOutNorm: true,
  logitLens: true,
  logits: true,
};

const bytes = (logits: Float32Array) => Buffer.from(logits.buffer, logits.byteOffset, logits.byteLength);
const digest = (logits: Float32Array) => createHash('sha256').update(bytes(logits)).digest('hex');

describe('Trace-API', () => {
  // SHA-256 der Float32-Bytes aus main (221b904): alle Einzelschritte und letzte Position.
  it.each([
    ['Mini fp32', mini, miniIds, 'ce8ad4d7b3b8724f3da0f76f78138b69004ed0b439397185ac0b33ea32203a94', 'a64d5edfe768984f53dee504182d71411fef5029d5d6ea261e31d7662a030285'],
    ['Mini int8', miniInt8, miniIds, '53666291fe33792c4361d55f36b6a1a135809cd86281ec683ec1623722c6d561', '1fcf0ef00286d70619a3de25ce649b4ddf7500834fd1e7f393ff2bffac19f42b'],
    ['Spielzeugmodell', toy, toyIds, 'a9b8a310066e3857a5c8eec9f350451bb100a6ff55df57acc3a572d0f4ea48e6', '2d8a61dc0fdd78dddbc717654c5b304732781fc6f201919f8db6a51348b72d99'],
  ] as const)('%s ohne Optionen bleibt bitgleich zu main', (_name, model, ids, steps, last) => {
    const m = model();
    const hash = createHash('sha256');
    for (const id of ids) hash.update(bytes(m.step(id)!));
    expect(hash.digest('hex')).toBe(steps);
    m.reset();
    expect(digest(m.prefill(ids))).toBe(last);
    m.reset();
    expect(digest(m.prefillBatch(ids))).toBe(last);
    expect(m.trace).toBeUndefined();
  });

  it.each([
    ['Mini fp32', mini, miniIds],
    ['Mini int8', miniInt8, miniIds],
    ['Spielzeugmodell', toy, toyIds],
  ] as const)('%s liefert identische Traces und kausale Attention', (_name, model, ids) => {
    const steps = model();
    const batch = model();
    const clean = model().prefill(ids);
    expect(steps.prefill(ids, all)).toEqual(clean);
    expect(batch.prefillBatch(ids, all)).toEqual(clean);
    expect(batch.trace).toEqual(steps.trace);
    for (const layer of batch.trace!.layers) {
      expect(layer!.q).toHaveLength(batch.cfg.heads);
      expect(layer!.k).toHaveLength(batch.cfg.kvHeads);
      expect(layer!.v).toHaveLength(batch.cfg.kvHeads);
      for (const [head, queries] of layer!.attn!.entries()) {
        expect(queries).toHaveLength(ids.length);
        const kvHead = Math.floor(head / (batch.cfg.heads / batch.cfg.kvHeads));
        for (const [pos, row] of queries.entries()) {
          expect(row).toHaveLength(ids.length);
          expect(Math.abs(row.reduce((total, weight) => total + weight, 0) - 1)).toBeLessThanOrEqual(1e-6);
          expect(row.slice(pos + 1).every((weight) => weight === 0)).toBe(true);

          // Q und K allein genügen, um die weichen Gewichte des GQA-Heads nachzurechnen.
          const q = layer!.q![head][pos];
          const scores = layer!.k![kvHead].slice(0, pos + 1).map((k) =>
            dot(q, k) / Math.sqrt(batch.cfg.headDim),
          );
          const expected = softmax(scores);
          expect(expected.every((weight, i) => Math.abs(row[i] - weight) <= 1e-6)).toBe(true);
        }
      }
    }
  });

  it('zeichnet gezielt einen Layer und einzelne Werte auf', () => {
    const m = toy();
    const layer = m.cfg.layers - 1;
    m.prefillBatch(toyIds, { source: 'toy', layers: [layer, layer], residNorm: true });
    const trace = m.trace!;
    expect(trace.source).toBe('toy');
    expect(trace.tokens).toEqual(toyIds);
    expect(trace.tokens).not.toBe(toyIds);
    expect(trace.layers.filter(Boolean)).toHaveLength(1);
    expect(Object.keys(trace.layers[layer]!)).toEqual(['residNorm']);
    expect(trace.layers[layer]!.residNorm).toHaveLength(toyIds.length);
    expect(trace.logits).toBeUndefined();
    expect(structuredClone(trace)).toEqual(trace);
    expect(() => m.logitLens(layer, 5)).toThrow(/kein residual stream/i);
    m.step(toyIds[0]);
    expect(m.trace).toBeUndefined();
  });

  it('verfolgt einen Batch über mehrere Blöcke und mit KV-Präfix', () => {
    const ids = Array.from({ length: 68 }, (_, i) => miniIds[i % miniIds.length]);
    const prefix = miniIds.slice(0, 3);
    const steps = mini(ids.length + prefix.length);
    const batch = mini(ids.length + prefix.length);
    steps.prefill(prefix);
    batch.prefillBatch(prefix);
    steps.prefill(ids, all);
    batch.prefillBatch(ids, all);
    expect(batch.trace).toEqual(steps.trace);
    const trace = batch.trace!;
    expect(trace.start).toBe(prefix.length);
    expect(trace.tokens).toEqual(ids);
    expect(trace.layers[0]!.k![0]).toHaveLength(prefix.length + ids.length);
    expect(trace.layers[0]!.attn![0][0].slice(prefix.length + 1).every((weight) => weight === 0)).toBe(true);
    expect(trace.layers[0]!.attn![0][0][prefix.length - 1]).toBeGreaterThan(0);
    expect(batch.logitLens(batch.cfg.layers - 1, 5).map(({ id }) => id)).toEqual(rankOrder(batch.logits).slice(0, 5));
  });

  it('zeichnet beim Einzelschritt auch ohne Logits auf', () => {
    const m = mini();
    m.prefill(miniIds.slice(0, -1));
    expect(m.step(miniIds.at(-1)!, false, all)).toBeNull();
    const trace = m.trace!;
    expect(trace.tokens).toEqual(miniIds.slice(-1));
    expect(trace.start).toBe(miniIds.length - 1);
    expect(trace.logits).toBeUndefined();
    expect(trace.layers[0]!.attn![0]).toHaveLength(1);
    const final = mini().prefillBatch(miniIds);
    expect(m.logitLens(m.cfg.layers - 1, 5).map(({ id }) => id)).toEqual(rankOrder(final).slice(0, 5));
  });

  it('projiziert den letzten Layer auf dieselben Logits und Top-5 wie der LM-Head', () => {
    const m = toy();
    const logits = m.prefillBatch(toyIds, all).slice();
    const trace = m.trace!;
    const layer = m.cfg.layers - 1;
    const probs = softmax(logits);
    const top = rankOrder(logits).slice(0, 5).map((id) => ({ id, logit: logits[id], probability: probs[id] }));
    expect(m.logitLens(layer, 5)).toEqual(top);
    expect(m.logits).toEqual(logits);
    const residual = trace.layers[layer]!.residual!;
    expect(trace.layers[layer]!.residNorm!.at(-1)).toBe(Math.fround(Math.sqrt(dot(residual, residual))));
    m.reset();
    m.prefillBatch(toyIds.slice(0, 1));
    expect(trace.logits).toEqual(logits);
    expect(m.logitLens(layer, 5, trace)).toEqual(top);
  });

  it.each(['prefill', 'prefillBatch'] as const)('%s setzt Head-Ausgänge vor der Projektion auf null', (method) => {
    const m = mini();
    const normal = m[method](miniIds, all).slice();
    const before = m.trace!;
    m.reset();
    expect(m[method](miniIds, undefined, [])).toEqual(normal);

    m.reset();
    const patch = [{ layer: 0, head: 0 }];
    const ablated = m[method](miniIds, all, patch).slice();
    const steps = mini();
    for (const id of miniIds) steps.step(id, true, undefined, patch);
    expect(ablated).toEqual(steps.logits);
    expect(ablated).not.toEqual(normal);
    expect(m.trace!.layers[0]!.attn).toEqual(before.layers[0]!.attn);

    m.reset();
    const allHeads = Array.from({ length: m.cfg.heads }, (_, head) => ({ layer: 0, head }));
    m[method](miniIds, all, allHeads);
    expect(m.trace!.layers[0]!.attnOutNorm!.every((norm) => norm === 0)).toBe(true);
    expect(m.trace!.layers[0]!.mlpOutNorm!.every((norm) => norm > 0)).toBe(true);
  });

  it('weist ungültige Layer und Heads vor einem KV-Cache-Schreibzugriff zurück', () => {
    const m = mini();
    expect(() => m.prefillBatch(miniIds, { layers: [m.cfg.layers], attn: true })).toThrow(RangeError);
    expect(() => m.prefill(miniIds, undefined, [{ layer: 0, head: m.cfg.heads }])).toThrow(RangeError);
    expect(m.position).toBe(0);
    expect(m.trace).toBeUndefined();
  });
});

function dot(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}
