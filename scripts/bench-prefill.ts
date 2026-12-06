/**
 * Benchmark Batch-Prefill vs. Token für Token am echten Modell.
 *
 *   node --experimental-strip-types scripts/bench-prefill.ts [tokens=64] [--baseline main.log]
 *
 * Optional eine frühere Benchmark-Ausgabe als Vorher-Wert einlesen. Für vergleichbare
 * Laufzeiten beide Messungen auf demselben Rechner mit derselben Node-Version durchführen.
 * Im CI steht die Ausgabe zusätzlich in der Job-Zusammenfassung.
 */
import { appendFileSync, readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { hasLocalModel, loadLocalModel } from './local-model.ts';

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: { baseline: { type: 'string' } },
});
const n = Number(positionals[0] ?? 64);
const MAX_SEQ = 256;
if (positionals.length > 1 || !Number.isInteger(n) || n < 1 || n > MAX_SEQ) {
  throw new Error(`Tokenzahl muss eine ganze Zahl zwischen 1 und ${MAX_SEQ} sein`);
}
const MODEL = 'smollm2-135m';
const EDITION = 'int8';
if (!hasLocalModel(MODEL, EDITION)) {
  console.log('[bench] keine echten Shards in .cache/models – übersprungen');
  process.exit(0);
}
const label = `Prefill ${n} Tokens (SmolLM2-135M, int8): `;
const baseline = values.baseline === undefined ? undefined : readFileSync(values.baseline, 'utf8')
  .split(/\r?\n/)
  .map((line) => line.replace(/^\[bench\] (?:Nachher · )?/, ''))
  .find((line) => line.startsWith(label));
if (values.baseline !== undefined && baseline === undefined) {
  throw new Error(`Keine Referenzmessung für ${n} Tokens in ${values.baseline}`);
}
const { model } = loadLocalModel(MODEL, EDITION, MAX_SEQ);
const ids = Array.from({ length: n }, (_, i) => 1000 + ((i * 37) % 3000));
const time = (f: () => void) => {
  const t = performance.now();
  f();
  return performance.now() - t;
};
// Aufwärmen (JIT), dann je zweimal messen und den besseren Wert nehmen
model.prefillBatch(ids.slice(0, 16));
model.reset();
let perToken = Infinity;
let batch = Infinity;
for (let r = 0; r < 2; r++) {
  model.reset();
  perToken = Math.min(perToken, time(() => model.prefill(ids)));
  model.reset();
  batch = Math.min(batch, time(() => model.prefillBatch(ids)));
}
const factor = perToken / batch;
const line = `${label}Token für Token ${(perToken / 1000).toFixed(2)} s · Batch ${(batch / 1000).toFixed(2)} s · Faktor ${factor.toFixed(2)}×`;
const comparison = baseline === undefined ? [line] : [`Vorher · ${baseline}`, `Nachher · ${line}`];
for (const entry of comparison) console.log(`[bench] ${entry}`);
if (process.env.GITHUB_STEP_SUMMARY) {
  appendFileSync(process.env.GITHUB_STEP_SUMMARY, `### Batch-Prefill\n\n${comparison.join('\n\n')}\n`);
}
const target = n === 64 ? 2.5 : 2;
if (factor < target) console.log(`::warning::Batch-Prefill nur ${factor.toFixed(2)}× schneller (Ziel ≥ ${target}×)`);
