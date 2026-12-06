import { execFile } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';
import * as Comlink from 'comlink';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import { type LanguageModel, StaleRequest, ToyLanguageModel } from '../src/engine/lm.ts';
import { LlamaModel, configFromHf, loadLlamaWeights } from '../src/engine/model/llama.ts';
import type { ModelManifest } from '../src/engine/model/pack.ts';
import { parseSafeTensors } from '../src/engine/model/safetensors.ts';
import { rankOrder } from '../src/engine/sampling.ts';
import { BpeTokenizer } from '../src/engine/tokenizer/bpe.ts';
import type { Trace } from '../src/engine/trace.ts';

const toyDir = new URL('../public/data/toy/', import.meta.url);
const config = JSON.parse(readFileSync(new URL('config.json', toyDir), 'utf8'));
const vocab: string[] = JSON.parse(readFileSync(new URL('vocab.json', toyDir), 'utf8'));
const weights = Uint8Array.from(readFileSync(new URL('model.safetensors', toyDir))).buffer;
const cfg = configFromHf(config);
const newToy = () => new ToyLanguageModel('toy', 'Spielzeugmodell', config, vocab, weights);

describe('Trace im Spielzeugmodell', () => {
  it('liefert auch nach einem Logits-Aufruf denselben vollständigen Trace wie T1', async () => {
    const toy: LanguageModel = newToy();
    const ids = toy.promptIds('die hauptstadt von frankreich ist');
    const model = new LlamaModel(cfg, loadLlamaWeights(parseSafeTensors(weights), cfg, 'f32'), cfg.maxPos);
    const layer = cfg.layers - 1;
    const options = { layers: [layer], attn: true, qkv: true, residNorm: true, attnOutNorm: true, mlpOutNorm: true, logits: true, logitLens: true };
    model.prefillBatch(ids, { ...options, source: 'toy' });

    await toy.logitsFor(ids);
    const trace = await toy.traceFor(ids, options);
    expect(trace).toEqual(model.trace);
    expect(await toy.logitLens(layer, 5, trace)).toEqual(model.logitLens(layer, 5));
  });

  it('verwendet KV-Präfixe sitzungsweise und zeichnet bei gleicher Eingabe das letzte Token erneut auf', async () => {
    const toy = newToy();
    const ids = toy.promptIds('die hauptstadt von frankreich ist');
    const options = { session: 'attention', layers: [0], attn: true, logits: true, reusePrefix: true };
    await toy.logitsFor(ids.slice(0, -1), options);
    const full = await toy.traceFor(ids, { ...options, session: 'andere Sitzung' });
    const suffix = await toy.traceFor(ids, options);

    expect(full.start).toBe(0);
    expect(suffix.start).toBe(ids.length - 1);
    expect(suffix.tokens).toEqual(ids.slice(-1));
    expect(suffix.layers[0]!.attn![0][0]).toEqual(full.layers[0]!.attn![0].at(-1));
    expect(suffix.logits).toEqual(full.logits);
    expect(await toy.traceFor(ids, options)).toEqual(suffix);
  });

  it('hält die KV-Sitzung frei von Head-Patches und projiziert ältere Traces', async () => {
    const toy = newToy();
    const ids = toy.promptIds('die hauptstadt von frankreich ist');
    const options = { layers: [0], logitLens: true, logits: true };
    const original = await toy.traceFor(ids, options);
    const top = await toy.logitLens(0, 5, original);
    const patched = await toy.traceFor(ids, { ...options, patches: [{ layer: 0, head: 0 }] });

    expect(patched.logits).not.toEqual(original.logits);
    expect(await toy.logitsFor(ids)).toEqual(original.logits);
    expect(await toy.logitLens(0, 5, original)).toEqual(top);
  });
});

describe('Trace über den Modell-Worker', () => {
  const key = 'smollm2-135m/int8';
  const origin = 'https://trace.test';
  let fakeDir: string;
  let channel: MessageChannel;
  let model: LanguageModel;
  let manifest: ModelManifest;
  let traceTransfers: Transferable[] = [];

  beforeAll(async () => {
    mkdirSync('.cache', { recursive: true });
    fakeDir = mkdtempSync(join('.cache', 'trace-test-'));
    // Dieselbe Fake-Erzeugung wie `npm run prepare-models:fake`, isoliert von den Golden-Shards.
    await promisify(execFile)(process.execPath, ['--experimental-strip-types', 'scripts/prepare-models.ts', '--fake', '--out', fakeDir]);
    manifest = JSON.parse(readFileSync(join(fakeDir, key, 'manifest.json'), 'utf8'));

    // Die Browser-Worker-Endpunkte durch MessagePorts ersetzen, Comlink und Structured Clone bleiben aktiv.
    channel = new MessageChannel();
    vi.stubGlobal('Worker', function () { return channel.port1; });
    vi.stubGlobal('addEventListener', channel.port2.addEventListener.bind(channel.port2));
    vi.stubGlobal('postMessage', (message: { value?: { trace?: Trace } }, transfers: Transferable[]) => {
      if (message.value?.trace) traceTransfers = transfers;
      channel.port2.postMessage(message, transfers);
    });
    vi.stubGlobal('location', { href: `${origin}/` });
    vi.stubGlobal('fetch', async (url: string) => {
      const path = new URL(url).pathname.replace(/^\/models\//, '');
      return new Response(await readFile(join(fakeDir, path)));
    });
    await import('../src/engine/worker/model.worker.ts');

    const { RealLanguageModel, workerClient, manifestUrl } = await import('../src/engine/real.ts');
    const tokenizer = new BpeTokenizer(JSON.parse(readFileSync(new URL('../public/tokenizers/smollm2.json', import.meta.url), 'utf8')));
    const { layers, kvHeads, headDim } = configFromHf(manifest.config);
    model = new RealLanguageModel({
      model: manifest.model, edition: 'int8', repo: manifest.repo, revision: manifest.revision, version: manifest.version,
      spec: manifest.spec, downloadBytes: manifest.totalBytes, weightBytes: manifest.weightBytes,
      layers, kvDim: kvHeads * headDim, eos: null, fake: true,
    }, tokenizer);

    const info = await workerClient().load(key, manifestUrl(key), Comlink.proxy(() => {}));
    expect(info.fake).toBe(true);
  }, 30_000);

  afterAll(() => {
    channel?.port1.close();
    channel?.port2.close();
    vi.unstubAllGlobals();
    if (fakeDir) rmSync(fakeDir, { recursive: true, force: true });
  });

  it('liefert nur angeforderte Layer und Felder und behält die Logits- und Logit-Lens-Werte', async () => {
    const ids = model.promptIds('The capital of France is');
    const { layers, heads, kvHeads } = configFromHf(manifest.config);
    const layer = layers - 1;
    const session = 'fake-trace';
    const trace = await model.traceFor(ids, { session, layers: [layer], attn: true, qkv: true, logits: true, logitLens: true });

    expect(trace.source).toBe('real-q8');
    expect(trace.tokens).toEqual(ids);
    expect(trace.layers.filter(Boolean)).toHaveLength(1);
    expect(Object.keys(trace.layers[layer]!)).toEqual(['attn', 'q', 'k', 'v', 'residual']);
    const rows = trace.layers[layer]!.attn![0];
    expect(rows).toHaveLength(ids.length);
    expect(rows[0].buffer).toBe(rows[1].buffer);
    expect(rows[0][0]).toBe(1);
    expect(traceTransfers).toHaveLength(2 * heads + 2 * kvHeads + 2);
    expect(traceTransfers.every((buffer) => buffer instanceof ArrayBuffer && buffer.byteLength === 0)).toBe(true);

    const logits = await model.logitsFor(ids, { session });
    expect(trace.logits).toEqual(logits);
    expect((await model.logitLens(layer, 5, trace)).map(({ id }) => id)).toEqual(rankOrder(logits).slice(0, 5));
  });

  it('verwirft eine ältere Trace-Anfrage derselben Sitzung', async () => {
    const a = model.promptIds('The capital of France is');
    const b = model.promptIds('The weather today is');
    const opts = { session: 'schnelle-Eingabe', layers: [0], residNorm: true };
    const [older, newer, other] = await Promise.allSettled([
      model.traceFor(a, opts),
      model.traceFor(b, opts),
      model.traceFor(a, { ...opts, session: 'anderes Widget' }),
    ]);
    expect(older).toMatchObject({ status: 'rejected', reason: expect.any(StaleRequest) });
    expect(newer).toMatchObject({ status: 'fulfilled', value: { start: 0, tokens: b } });
    expect(other).toMatchObject({ status: 'fulfilled', value: { start: 0, tokens: a } });
  });
});
