import { applyRope, linear, linearBatch, linearRow, rmsNorm, ropeTables, silu, softmaxInPlace } from '../core/ops.ts';
import { rankOrder, softmax } from '../sampling.ts';
import { copyHeadVectors, createTrace, recordNorms, type HeadPatch, type LayerTrace, type LogitLensToken, type Trace, type TraceOptions } from '../trace.ts';
import type { LlamaConfig, LlamaWeights } from './weights.ts';

export {
  configFromHf,
  downloadBytes,
  loadLlamaWeights,
  parseFormat,
  weightBytes,
  type Fmt,
  type LlamaConfig,
  type LlamaWeights,
  type Precision,
  type WeightFormat,
} from './weights.ts';

/**
 * Decoder-Transformer im Llama-Stil (SmolLM2, Llama, Mistral …):
 * RMSNorm · RoPE · Grouped-Query-Attention · SwiGLU-MLP · optional gebundene Embeddings.
 *
 * Der KV-Cache ist ein eigenes Objekt (`KvCache`). Ein Modell kann mehrere davon haben
 * (eine Sitzung pro Widget) und wechselt mit `useCache` zwischen ihnen, ohne Gewichte zu kopieren.
 */

/** Keys und Values aller Layer für eine Tokenfolge; `length` = Anzahl gespeicherter Positionen. */
export class KvCache {
  readonly k: Float32Array[];
  readonly v: Float32Array[];
  readonly maxSeq: number;
  length = 0;
  constructor(cfg: LlamaConfig, maxSeq: number) {
    const kvDim = cfg.kvHeads * cfg.headDim;
    this.maxSeq = maxSeq;
    this.k = Array.from({ length: cfg.layers }, () => new Float32Array(maxSeq * kvDim));
    this.v = Array.from({ length: cfg.layers }, () => new Float32Array(maxSeq * kvDim));
  }
  get bytes() {
    return this.k.reduce((s, a) => s + a.byteLength, 0) * 2;
  }
}

/** Batches beim Prefill höchstens so groß (begrenzt den Arbeitsspeicher pro Aufruf). */
const PREFILL_CHUNK = 64;
const ATTENTION_BLOCK = 4;

/** RMSNorm mit derselben Rechenreihenfolge wie rmsNorm, direkt auf zusammenhängenden Zeilen. */
function rmsNormRows(
  x: Float32Array, weight: Float32Array, eps: number, out: Float32Array,
  width: number, rows: number, inputOffset = 0,
): void {
  for (let row = 0; row < rows; row++) {
    const src = inputOffset + row * width;
    const dst = row * width;
    let ss = 0;
    for (let i = 0; i < width; i++) {
      const v = x[src + i];
      ss += v * v;
    }
    const inv = 1 / Math.sqrt(ss / width + eps);
    for (let i = 0; i < width; i++) out[dst + i] = x[src + i] * inv * weight[i];
  }
}

function ablateHeads(output: Float32Array, heads: readonly number[], { headDim, heads: nHeads }: LlamaConfig) {
  const stride = nHeads * headDim;
  for (let row = 0; row < output.length; row += stride) {
    for (const head of heads) {
      const start = row + head * headDim;
      output.fill(0, start, start + headDim);
    }
  }
}

export class LlamaModel {
  readonly cfg: LlamaConfig;
  readonly w: LlamaWeights;
  readonly maxSeq: number;
  private kv: KvCache;
  private rope: ReturnType<typeof ropeTables>;
  // Arbeitsspeicher für Einzelschritte, einmal angelegt
  private x: Float32Array;
  private xn: Float32Array;
  private q: Float32Array;
  private k: Float32Array;
  private v: Float32Array;
  private att: Float32Array;
  private batchScores?: Float32Array[];
  private attOut: Float32Array;
  private tmp: Float32Array;
  private g: Float32Array;
  private u: Float32Array;
  readonly logits: Float32Array;
  private lastTrace?: Trace;

  constructor(cfg: LlamaConfig, w: LlamaWeights, maxSeq = 512) {
    this.cfg = cfg;
    this.w = w;
    this.maxSeq = maxSeq;
    const kvDim = cfg.kvHeads * cfg.headDim;
    this.kv = new KvCache(cfg, maxSeq);
    this.rope = ropeTables(cfg.headDim, maxSeq, cfg.ropeTheta);
    this.x = new Float32Array(cfg.dModel);
    this.xn = new Float32Array(cfg.dModel);
    this.q = new Float32Array(cfg.heads * cfg.headDim);
    this.k = new Float32Array(kvDim);
    this.v = new Float32Array(kvDim);
    this.att = new Float32Array(maxSeq);
    this.attOut = new Float32Array(cfg.heads * cfg.headDim);
    this.tmp = new Float32Array(cfg.dModel);
    this.g = new Float32Array(cfg.dFF);
    this.u = new Float32Array(cfg.dFF);
    this.logits = new Float32Array(cfg.vocab);
  }

  get position() {
    return this.kv.length;
  }

  /** Neuer, leerer KV-Cache passend zu diesem Modell. */
  newCache(maxSeq = this.maxSeq): KvCache {
    return new KvCache(this.cfg, Math.min(maxSeq, this.maxSeq));
  }

  /** Arbeitet ab jetzt mit diesem KV-Cache (z. B. einer anderen Sitzung). */
  useCache(c: KvCache) {
    this.kv = c;
    this.lastTrace = undefined;
  }

  get cache(): KvCache {
    return this.kv;
  }

  reset() {
    this.kv.length = 0;
    this.lastTrace = undefined;
  }

  /** Verwirft alle Positionen ab n; die ersten n bleiben gültig (gemeinsamer Anfang). */
  truncate(n: number) {
    this.kv.length = Math.max(0, Math.min(this.kv.length, n));
    this.lastTrace = undefined;
  }

  /** Aufzeichnung des letzten Forward-Aufrufs; kann unabhängig vom KV-Cache behalten werden. */
  get trace(): Trace | undefined {
    return this.lastTrace;
  }

  /** Projiziert nur den angefragten Layer an der letzten aufgezeichneten Position. */
  logitLens(layer: number, topK: number, trace = this.lastTrace): LogitLensToken[] {
    const residual = trace?.layers[layer]?.residual;
    if (!residual) throw new Error(`Kein Residual Stream für die Logit Lens in Layer ${layer} aufgezeichnet`);
    if (!Number.isInteger(topK) || topK < 0) throw new RangeError(`Ungültiges topK: ${topK}`);
    if (topK === 0) return [];
    const normalized = new Float32Array(this.cfg.dModel);
    const logits = new Float32Array(this.cfg.vocab);
    rmsNorm(residual, this.w.finalNorm, this.cfg.eps, normalized);
    linear(this.w.lmHead, normalized, logits);
    const probabilities = softmax(logits);
    return rankOrder(logits).slice(0, topK).map((id) => ({ id, logit: logits[id], probability: probabilities[id] }));
  }

  private startTrace(record: TraceOptions, tokens: readonly number[]): Trace {
    if (!tokens.length) throw new Error('Trace: keine Tokens');
    if (this.position + tokens.length > this.kv.maxSeq) throw new Error(`Kontext voll (${this.kv.maxSeq} Tokens)`);
    return createTrace(this.cfg, record, tokens, this.position);
  }

  private finishTrace(trace: Trace, logits?: Float32Array | null) {
    const { headDim, kvHeads } = this.cfg;
    const end = trace.start + trace.tokens.length;
    for (let layer = 0; layer < trace.layers.length; layer++) {
      const entry = trace.layers[layer];
      if (!entry?.k || !entry.v) continue;
      for (let pos = 0; pos < end; pos++) {
        const offset = pos * kvHeads * headDim;
        copyHeadVectors(entry.k, pos, this.kv.k[layer], offset, headDim);
        copyHeadVectors(entry.v, pos, this.kv.v[layer], offset, headDim);
      }
    }
    if (logits) trace.logits = logits.slice();
    this.lastTrace = trace;
  }

  private patchHeads(patches: readonly HeadPatch[]): Map<number, number[]> {
    const layers = new Map<number, number[]>();
    for (const { layer, head } of patches) {
      if (!Number.isInteger(layer) || layer < 0 || layer >= this.cfg.layers ||
          !Number.isInteger(head) || head < 0 || head >= this.cfg.heads) {
        throw new RangeError(`Ungültiger Head-Patch: Layer ${layer}, Head ${head}`);
      }
      const heads = layers.get(layer);
      if (heads) heads.push(head);
      else layers.set(layer, [head]);
    }
    return layers;
  }

  /** Verarbeitet ein Token. Patches gelten für neu berechnete Positionen; der Cache-Präfix bleibt gültig. */
  step(token: number, computeLogits = true, record?: TraceOptions, patches?: readonly HeadPatch[]): Float32Array | null {
    const heads = patches?.length ? this.patchHeads(patches) : undefined;
    const trace = record ? this.startTrace(record, [token]) : undefined;
    this.lastTrace = undefined;
    const out = this.stepToken(token, computeLogits, trace, 0, heads);
    if (trace) this.finishTrace(trace, record?.logits ? out : undefined);
    return out;
  }

  private stepToken(token: number, computeLogits: boolean, trace?: Trace, tracePos = 0, patches?: Map<number, number[]>): Float32Array | null {
    const { cfg, w } = this;
    const { heads, kvHeads, headDim, eps } = cfg;
    const pos = this.kv.length;
    if (pos >= this.kv.maxSeq) throw new Error(`Kontext voll (${this.kv.maxSeq} Tokens)`);
    const kvDim = kvHeads * headDim;
    const group = heads / kvHeads;
    const scale = 1 / Math.sqrt(headDim);
    const x = this.x;
    const lastQuery = trace ? tracePos === trace.tokens.length - 1 : false;

    linearRow(w.embed, token, x);

    for (let li = 0; li < w.layers.length; li++) {
      const L = w.layers[li];
      const layerTrace = trace?.layers[li];
      const attn = layerTrace?.attn;
      // ── Attention ──
      rmsNorm(x, L.inNorm, eps, this.xn);
      linear(L.q, this.xn, this.q);
      linear(L.k, this.xn, this.k);
      linear(L.v, this.xn, this.v);
      if (cfg.rope) {
        for (let h = 0; h < heads; h++) applyRope(this.q, h * headDim, pos, this.rope);
        for (let h = 0; h < kvHeads; h++) applyRope(this.k, h * headDim, pos, this.rope);
      }
      if (layerTrace?.q) copyHeadVectors(layerTrace.q, tracePos, this.q, 0, headDim);
      const kc = this.kv.k[li];
      const vc = this.kv.v[li];
      kc.set(this.k, pos * kvDim);
      vc.set(this.v, pos * kvDim);

      for (let h = 0; h < heads; h++) {
        const kvh = Math.floor(h / group);
        const qo = h * headDim;
        for (let t = 0; t <= pos; t++) {
          const ko = t * kvDim + kvh * headDim;
          let dot = 0;
          for (let i = 0; i < headDim; i++) dot += this.q[qo + i] * kc[ko + i];
          this.att[t] = dot * scale;
        }
        softmaxInPlace(this.att, pos + 1);
        if (attn) attn[h][tracePos].set(this.att.subarray(0, pos + 1));
        for (let i = 0; i < headDim; i++) this.attOut[qo + i] = 0;
        for (let t = 0; t <= pos; t++) {
          const a = this.att[t];
          const vo = t * kvDim + kvh * headDim;
          for (let i = 0; i < headDim; i++) this.attOut[qo + i] += a * vc[vo + i];
        }
      }
      const mutedHeads = patches?.get(li);
      if (mutedHeads) ablateHeads(this.attOut, mutedHeads, cfg);
      linear(L.o, this.attOut, this.tmp);
      if (layerTrace?.attnOutNorm) recordNorms(layerTrace.attnOutNorm, tracePos, this.tmp, cfg.dModel);
      for (let i = 0; i < x.length; i++) x[i] += this.tmp[i];

      // ── MLP (SwiGLU) ──
      rmsNorm(x, L.postNorm, eps, this.xn);
      linear(L.gate, this.xn, this.g);
      linear(L.up, this.xn, this.u);
      for (let i = 0; i < this.g.length; i++) this.g[i] = silu(this.g[i]) * this.u[i];
      linear(L.down, this.g, this.tmp);
      if (layerTrace?.mlpOutNorm) recordNorms(layerTrace.mlpOutNorm, tracePos, this.tmp, cfg.dModel);
      for (let i = 0; i < x.length; i++) x[i] += this.tmp[i];
      if (layerTrace?.residNorm) recordNorms(layerTrace.residNorm, tracePos, x, cfg.dModel);
      if (lastQuery) layerTrace?.residual?.set(x);
    }

    this.kv.length = pos + 1;
    if (!computeLogits) return null;
    rmsNorm(x, w.finalNorm, eps, this.xn);
    linear(w.lmHead, this.xn, this.logits);
    return this.logits;
  }

  /** Prompt Token für Token einlesen (Referenzweg); liefert die Logits nach dem letzten Token. */
  prefill(tokens: number[], record?: TraceOptions, patches?: readonly HeadPatch[]): Float32Array {
    const heads = patches?.length ? this.patchHeads(patches) : undefined;
    const trace = record ? this.startTrace(record, tokens) : undefined;
    this.lastTrace = undefined;
    let out: Float32Array | null = null;
    for (let i = 0; i < tokens.length; i++) out = this.stepToken(tokens[i], i === tokens.length - 1, trace, i, heads);
    if (trace) this.finishTrace(trace, record?.logits ? out : undefined);
    return out!;
  }

  /**
   * Batch-Prefill: alle Tokens einer Folge gemeinsam durch jede Schicht (Matrix × Matrix).
   * Jede Gewichtszeile wird pro Schicht nur einmal gelesen statt einmal pro Token.
   * Setzt am aktuellen Ende des KV-Caches an (Verlängerung nach `truncate`).
   * Ergebnis ist bitgleich mit `prefill`.
   */
  prefillBatch(tokens: number[], record?: TraceOptions, patches?: readonly HeadPatch[]): Float32Array {
    if (!tokens.length) throw new Error('prefillBatch: keine Tokens');
    const heads = patches?.length ? this.patchHeads(patches) : undefined;
    const trace = record ? this.startTrace(record, tokens) : undefined;
    this.lastTrace = undefined;
    for (let s = 0; s < tokens.length; s += PREFILL_CHUNK) this.batchChunk(tokens.slice(s, s + PREFILL_CHUNK), trace, s, heads);
    if (trace) this.finishTrace(trace, record?.logits ? this.logits : undefined);
    return this.logits;
  }

  private batchAttention(
    Q: Float32Array, kc: Float32Array, vc: Float32Array, A: Float32Array, start: number, n: number,
    attn: LayerTrace['attn'], tracePos: number,
  ) {
    const { heads, kvHeads, headDim } = this.cfg;
    const qDim = heads * headDim;
    const kvDim = kvHeads * headDim;
    const group = heads / kvHeads;
    const scale = 1 / Math.sqrt(headDim);
    const scores = this.batchScores ??= Array.from({ length: ATTENTION_BLOCK }, () => new Float32Array(this.maxSeq));

    for (let h = 0; h < heads; h++) {
      const hq = h * headDim;
      const hk = Math.floor(h / group) * headDim;
      for (let block = 0; block < n; block += ATTENTION_BLOCK) {
        const count = Math.min(ATTENTION_BLOCK, n - block);
        const prefix = start + block + 1;
        // Vier Queries lesen den gemeinsamen Key-Präfix in einem Durchgang.
        // Die Summationsreihenfolge pro Skalarprodukt bleibt erhalten.
        if (count === ATTENTION_BLOCK) {
          const q0 = block * qDim + hq;
          const q1 = q0 + qDim;
          const q2 = q1 + qDim;
          const q3 = q2 + qDim;
          for (let s = 0; s < prefix; s++) {
            const ko = s * kvDim + hk;
            let d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            for (let i = 0; i < headDim; i++) {
              const k = kc[ko + i];
              d0 += Q[q0 + i] * k;
              d1 += Q[q1 + i] * k;
              d2 += Q[q2 + i] * k;
              d3 += Q[q3 + i] * k;
            }
            scores[0][s] = d0 * scale;
            scores[1][s] = d1 * scale;
            scores[2][s] = d2 * scale;
            scores[3][s] = d3 * scale;
          }
        }
        for (let j = 0; j < count; j++) {
          const t = block + j;
          const end = start + t + 1;
          const qo = t * qDim + hq;
          const att = scores[j];
          // Kausaler Rest des Blocks und unvollständige Query-Blöcke.
          for (let s = count === ATTENTION_BLOCK ? prefix : 0; s < end; s++) {
            const ko = s * kvDim + hk;
            let dot = 0;
            for (let i = 0; i < headDim; i++) dot += Q[qo + i] * kc[ko + i];
            att[s] = dot * scale;
          }
          softmaxInPlace(att, end);
          if (attn) {
            const row = attn[h][tracePos + t];
            for (let s = 0; s < end; s++) row[s] = att[s];
          }
          A.fill(0, qo, qo + headDim);
          for (let s = 0; s < end; s++) {
            const a = att[s];
            const vo = s * kvDim + hk;
            for (let i = 0; i < headDim; i++) A[qo + i] += a * vc[vo + i];
          }
        }
      }
    }
  }

  private batchChunk(tokens: number[], trace: Trace | undefined, tracePos: number, patches: Map<number, number[]> | undefined) {
    const { cfg, w } = this;
    const { heads, kvHeads, headDim, eps, dModel: d, dFF } = cfg;
    const n = tokens.length;
    const start = this.kv.length;
    if (start + n > this.kv.maxSeq) throw new Error(`Kontext voll (${this.kv.maxSeq} Tokens)`);
    const kvDim = kvHeads * headDim;
    const qDim = heads * headDim;
    const lastChunk = trace ? tracePos + n === trace.tokens.length : false;

    const X = new Float32Array(n * d);
    const XN = new Float32Array(n * d);
    const Q = new Float32Array(n * qDim);
    const K = new Float32Array(n * kvDim);
    const V = new Float32Array(n * kvDim);
    const A = new Float32Array(n * qDim);
    const T = new Float32Array(n * d);
    const G = new Float32Array(n * dFF);
    const U = new Float32Array(n * dFF);
    const row = (buf: Float32Array, t: number, len: number) => buf.subarray(t * len, (t + 1) * len);

    for (let t = 0; t < n; t++) linearRow(w.embed, tokens[t], row(X, t, d));

    for (let li = 0; li < w.layers.length; li++) {
      const L = w.layers[li];
      const layerTrace = trace?.layers[li];
      rmsNormRows(X, L.inNorm, eps, XN, d, n);
      linearBatch(L.q, XN, n, Q);
      linearBatch(L.k, XN, n, K);
      linearBatch(L.v, XN, n, V);
      const kc = this.kv.k[li];
      const vc = this.kv.v[li];
      for (let t = 0; t < n; t++) {
        const pos = start + t;
        if (cfg.rope) {
          for (let h = 0; h < heads; h++) applyRope(Q, t * qDim + h * headDim, pos, this.rope);
          for (let h = 0; h < kvHeads; h++) applyRope(K, t * kvDim + h * headDim, pos, this.rope);
        }
        if (layerTrace?.q) copyHeadVectors(layerTrace.q, tracePos + t, Q, t * qDim, headDim);
      }
      kc.set(K, start * kvDim);
      vc.set(V, start * kvDim);
      this.batchAttention(Q, kc, vc, A, start, n, layerTrace?.attn, tracePos);
      const mutedHeads = patches?.get(li);
      if (mutedHeads) ablateHeads(A, mutedHeads, cfg);
      linearBatch(L.o, A, n, T);
      if (layerTrace?.attnOutNorm) recordNorms(layerTrace.attnOutNorm, tracePos, T, d);
      for (let i = 0; i < X.length; i++) X[i] += T[i];

      rmsNormRows(X, L.postNorm, eps, XN, d, n);
      linearBatch(L.gate, XN, n, G);
      linearBatch(L.up, XN, n, U);
      for (let i = 0; i < G.length; i++) G[i] = silu(G[i]) * U[i];
      linearBatch(L.down, G, n, T);
      if (layerTrace?.mlpOutNorm) recordNorms(layerTrace.mlpOutNorm, tracePos, T, d);
      for (let i = 0; i < X.length; i++) X[i] += T[i];
      if (layerTrace?.residNorm) recordNorms(layerTrace.residNorm, tracePos, X, d);
      if (lastChunk) layerTrace?.residual?.set(row(X, n - 1, d));
    }

    this.kv.length = start + n;
    // Logits nur für das letzte Token
    rmsNormRows(X, w.finalNorm, eps, this.xn, d, 1, (n - 1) * d);
    linear(w.lmHead, this.xn, this.logits);
  }
}

export function argmax(x: Float32Array): number {
  let best = 0;
  for (let i = 1; i < x.length; i++) if (x[i] > x[best]) best = i;
  return best;
}
