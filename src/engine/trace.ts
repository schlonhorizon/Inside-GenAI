import type { LlamaConfig } from './model/weights.ts';

export type TraceSource = 'llama' | 'toy' | 'real' | 'real-q8';

export interface TraceOptions {
  /** Herkunft für die Anzeige. Direkte Engine-Aufrufe verwenden standardmäßig `llama`. */
  source?: TraceSource;
  /** Nullbasierte Layer-Indizes. Ohne Auswahl werden alle Layer aufgezeichnet. */
  layers?: readonly number[];
  attn?: boolean;
  /** Queries und Keys nach RoPE, Values unverändert; mit nativen KV-Heads bei GQA. */
  qkv?: boolean;
  residNorm?: boolean;
  attnOutNorm?: boolean;
  mlpOutNorm?: boolean;
  /** Speichert den Residual Stream der letzten Position für eine spätere Projektion. */
  logitLens?: boolean;
  /** Kopiert die finalen Logits, wenn der Aufruf sie berechnet. */
  logits?: boolean;
}

export interface HeadPatch {
  readonly layer: number;
  readonly head: number;
}

export interface LogitLensToken {
  id: number;
  logit: number;
  probability: number;
}

export interface LayerTrace {
  /** [Query-Head][neue Query-Position][absolute Key-Position]. */
  attn?: Float32Array[][];
  /** [Query-Head][neue Position][Kanal]. */
  q?: Float32Array[][];
  /** [KV-Head][absolute Position][Kanal], inklusive gecachter Positionen. */
  k?: Float32Array[][];
  v?: Float32Array[][];
  /** L2-Normen je neuer Position, nach beiden Residual-Additionen. */
  residNorm?: Float32Array;
  /** L2-Normen der projizierten Zweigausgänge, jeweils vor der Residual-Addition. */
  attnOutNorm?: Float32Array;
  mlpOutNorm?: Float32Array;
  /** Layer-Ausgang der letzten neuen Position, vor der finalen RMSNorm. */
  residual?: Float32Array;
}

/** Eigenständiger, per Structured Clone übertragbarer Datenstand einer Rechnung. */
export interface Trace {
  readonly source: TraceSource;
  readonly tokens: readonly number[];
  /** Cache-Länge vor dem Aufruf; Query-Index 0 steht für diese absolute Position. */
  readonly start: number;
  readonly layers: readonly (LayerTrace | undefined)[];
  logits?: Float32Array;
}

function headRows(heads: number, rows: number, cols: number): Float32Array[][] {
  return Array.from({ length: heads }, () => {
    const data = new Float32Array(rows * cols);
    return Array.from({ length: rows }, (_, row) => data.subarray(row * cols, (row + 1) * cols));
  });
}

export function createTrace(cfg: LlamaConfig, options: TraceOptions, tokens: readonly number[], start: number): Trace {
  const n = tokens.length;
  const end = start + n;
  const layers: (LayerTrace | undefined)[] = new Array(cfg.layers).fill(undefined);
  const selected = new Set(options.layers ?? layers.keys());
  for (const index of selected) {
    if (!Number.isInteger(index) || index < 0 || index >= cfg.layers) {
      throw new RangeError(`Ungültiger Trace-Layer: ${index}`);
    }
    const layer: LayerTrace = {};
    if (options.attn) layer.attn = headRows(cfg.heads, n, end);
    if (options.qkv) {
      layer.q = headRows(cfg.heads, n, cfg.headDim);
      layer.k = headRows(cfg.kvHeads, end, cfg.headDim);
      layer.v = headRows(cfg.kvHeads, end, cfg.headDim);
    }
    if (options.residNorm) layer.residNorm = new Float32Array(n);
    if (options.attnOutNorm) layer.attnOutNorm = new Float32Array(n);
    if (options.mlpOutNorm) layer.mlpOutNorm = new Float32Array(n);
    if (options.logitLens) layer.residual = new Float32Array(cfg.dModel);
    layers[index] = layer;
  }
  return { source: options.source ?? 'llama', tokens: [...tokens], start, layers };
}

/** Überträgt je Position einen zusammenhängenden Ausschnitt pro Head. */
export function copyHeadVectors(rows: Float32Array[][], pos: number, values: Float32Array, offset: number, width: number) {
  for (let h = 0; h < rows.length; h++) {
    const start = offset + h * width;
    rows[h][pos].set(values.subarray(start, start + width));
  }
}

/** Schreibt L2-Normen aus einer Matrix mit aufeinanderfolgenden Zeilen. */
export function recordNorms(norms: Float32Array, offset: number, values: Float32Array, width: number) {
  for (let start = 0; start < values.length; start += width) {
    let squares = 0;
    for (let i = start; i < start + width; i++) squares += values[i] * values[i];
    norms[offset++] = Math.sqrt(squares);
  }
}
