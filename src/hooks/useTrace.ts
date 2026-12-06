import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { promptIdsOrNull, REAL_DEBOUNCE_MS, useDebounced } from '../chapters/shared/model.tsx';
import { StaleRequest, type LanguageModel, type TraceRequestOptions } from '../engine/lm.ts';
import type { Trace } from '../engine/trace.ts';
import type { AsyncState } from './useAsync.ts';

export type TraceState = AsyncState<Trace> | { status: 'idle' };

/** Pro Widget eine Sitzung. Nur Texteingaben am echten Modell werden verzögert. */
export function useTrace(
  model: LanguageModel | null,
  prompt: string | number[] | null,
  opts: TraceRequestOptions = {},
): TraceState {
  const session = useId();
  const latest = useRef(0);
  const text = typeof prompt === 'string' ? prompt : null;
  const settled = useDebounced(text, model?.kind === 'real' ? REAL_DEBOUNCE_MS : 0);
  const waiting = !!model && text !== null && text !== settled;
  const ids = typeof prompt !== 'string' ? prompt : model && !waiting ? promptIdsOrNull(model, prompt) : null;

  // Gleiche Token-IDs und Optionen lösen auch bei neuen Array-/Objekt-Instanzen keinen Forward aus.
  const key = model && ids?.length ? JSON.stringify({ ids, opts }) : null;
  const request = useMemo(() => {
    if (!model || !key) return null;
    const data = JSON.parse(key) as { ids: number[]; opts: TraceRequestOptions };
    return { model, ...data };
  }, [model, key]);
  const [result, setResult] = useState<{ request: typeof request; state: AsyncState<Trace> } | null>(null);

  useEffect(() => {
    if (!request) return;
    const id = ++latest.current;
    async function run({ model, ids, opts }: NonNullable<typeof request>) {
      try {
        const data = await model.traceFor(ids, { ...opts, session: opts.session ?? session });
        if (id === latest.current) setResult({ request, state: { status: 'ready', data } });
      } catch (error) {
        if (id !== latest.current || error instanceof StaleRequest) return;
        const failure = error instanceof Error ? error : new Error(String(error));
        setResult({ request, state: { status: 'error', error: failure } });
      }
    }
    void run(request);
    return () => {
      latest.current++;
    };
  }, [request, session]);

  if (!request) return { status: waiting ? 'loading' : 'idle' };
  return result?.request === request ? result.state : { status: 'loading' };
}
