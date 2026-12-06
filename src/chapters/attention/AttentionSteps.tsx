import { useId, useRef, useState, type KeyboardEvent } from 'react';
import { Figure } from '../../components/primitives';
import { getFact } from '../../content/facts';
import type { ToyLanguageModel } from '../../engine/lm';
import type { LayerTrace } from '../../engine/trace';
import { useTrace } from '../../hooks/useTrace';
import { WithToyModel } from '../shared/Shared';
import './AttentionSteps.css';

export const ATTENTION_PROMPT = 'die hauptstadt von frankreich ist';

const STEPS = [
  { label: 'Skalarprodukt', title: 'q · kᵀ', explanation: 'Multipliziere für jeden Key die passenden Komponenten von Query und Key und addiere die Produkte.' },
  { label: 'Skalierung', title: 'Durch √d teilen', explanation: 'Teile jedes Skalarprodukt durch die Wurzel der Head-Dimension d.' },
  { label: 'Kausale Maske', title: 'Zukünftige Tokens sperren', explanation: 'Setze die Werte rechts vom Query-Token auf −∞. Das Query-Token selbst bleibt sichtbar.' },
  { label: 'Softmax', title: 'Attention-Gewichte', explanation: 'Softmax normiert die erlaubten Werte zu Gewichten mit Summe 1. Für gesperrte Positionen gilt exp(−∞) = 0.' },
  { label: 'Gewichtete Summe', title: 'Values gewichtet addieren', explanation: 'Multipliziere jeden Value-Vektor mit seinem Attention-Gewicht und addiere die Produkte komponentenweise.' },
] as const;

const SCORE_COLUMNS = [
  { key: 'scores', label: 'q · kᵀ' },
  { key: 'scaled', label: 'Skaliert' },
  { key: 'masked', label: 'Maskiert' },
  { key: 'weights', label: 'Gewicht' },
] as const;

const numberFormat = new Intl.NumberFormat('de-DE', { minimumFractionDigits: 3, maximumFractionDigits: 3 });

export function formatAttentionNumber(value: number) {
  return numberFormat.format(Math.abs(value) < 0.0005 ? 0 : value).replace('-', '−');
}

export function attentionCalculation(layer: LayerTrace | undefined, head: number, queryIndex: number) {
  const query = layer?.q?.[head]?.[queryIndex];
  const weights = layer?.attn?.[head]?.[queryIndex];
  if (!query || !weights || !layer?.q || !layer.k || !layer.v) return null;

  const kvHead = Math.floor(head / (layer.q.length / layer.k.length));
  const keys = layer.k[kvHead];
  const values = layer.v[kvHead];
  const divisor = Math.sqrt(query.length);
  const scores = keys.map((key) => query.reduce((sum, component, i) => sum + component * key[i], 0));
  const scaled = scores.map((score) => Math.fround(score * (1 / divisor)));
  const masked = scaled.map((score, i) => i <= queryIndex ? score : -Infinity);

  // Wie im Forward-Pass wird der Akkumulator nach jeder Addition in Float32 gespeichert.
  const output = new Float32Array(query.length);
  for (let token = 0; token <= queryIndex; token++) {
    for (let i = 0; i < output.length; i++) output[i] += weights[token] * values[token][i];
  }
  return { query, keys, values, divisor, scores, scaled, masked, weights, output };
}

type Calculation = NonNullable<ReturnType<typeof attentionCalculation>>;

function NumberCell({ value, blocked }: { value: number; blocked?: boolean }) {
  return <td data-blocked={blocked || undefined} title={String(value)}>{formatAttentionNumber(value)}</td>;
}

function ScoresTable({ calculation, tokens, query, step }: {
  calculation: Calculation;
  tokens: string[];
  query: number;
  step: number;
}) {
  const columns = SCORE_COLUMNS.slice(Math.max(0, step - 1), step + 1);
  return (
    <table className="attention-steps__table attention-steps__scores" aria-label="Werte pro Token-Position">
      <thead>
        <tr>
          <th scope="col">Token</th>
          {columns.map(({ key, label }) => <th scope="col" key={key}>{label}</th>)}
        </tr>
      </thead>
      <tbody>
        {tokens.map((token, i) => {
          const blocked = step >= 2 && i > query;
          return (
            <tr key={i} data-blocked={blocked || undefined}>
              <th scope="row">
                <span className="attention-steps__token">{token}</span>
                {blocked && <span className="attention-steps__blocked">gesperrt</span>}
              </th>
              {columns.map(({ key }) => <NumberCell key={key} value={calculation[key][i]} />)}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

type VectorColumn = { label: string; vector: Float32Array; blocked?: boolean };

function VectorsTable({ caption, columns, weights }: {
  caption: string;
  columns: VectorColumn[];
  weights?: Float32Array;
}) {
  return (
    <div className="attention-steps__scroll" role="region" aria-label={caption} tabIndex={0}>
      <table className="attention-steps__table attention-steps__vectors">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Komponente</th>
            {columns.map(({ label, blocked }, i) => (
              <th scope="col" key={i} data-blocked={blocked || undefined}>
                {label}
                {blocked && <small className="attention-steps__blocked">gesperrt</small>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {weights && (
            <tr className="attention-steps__vector-weights">
              <th scope="row">Gewicht</th>
              {Array.from(weights, (value, i) => <NumberCell key={i} value={value} blocked={columns[i].blocked} />)}
              <td>–</td>
            </tr>
          )}
          {Array.from(columns[0].vector, (_, channel) => (
            <tr key={channel}>
              <th scope="row">{channel + 1}</th>
              {columns.map(({ vector, blocked }, i) => <NumberCell key={i} value={vector[channel]} blocked={blocked} />)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function AttentionCalculation({ model }: { model: ToyLanguageModel }) {
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [query, setQuery] = useState(() => model.promptIds(ATTENTION_PROMPT).length - 2);
  const [step, setStep] = useState(0);
  const stepButtons = useRef<(HTMLButtonElement | null)[]>([]);
  const panelId = useId();
  const layerCount = getFact('toy', 'layers');
  const headCount = getFact('toy', 'heads');
  const trace = useTrace(model, ATTENTION_PROMPT, { attn: true, qkv: true });

  function moveStep(next: number) {
    setStep(Math.max(0, Math.min(STEPS.length - 1, next)));
  }

  function navigateSteps(event: KeyboardEvent<HTMLDivElement>) {
    let target: number;
    switch (event.key) {
      case 'ArrowLeft': target = step - 1; break;
      case 'ArrowRight': target = step + 1; break;
      case 'Home': target = 0; break;
      case 'End': target = STEPS.length - 1; break;
      default: return;
    }
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    const next = Math.max(0, Math.min(STEPS.length - 1, target));
    setStep(next);
    stepButtons.current[next]?.focus();
  }

  if (trace.status === 'error') {
    return <p className="widget-error" role="alert">Attention-Trace konnte nicht geladen werden: {trace.error.message}</p>;
  }
  if (trace.status !== 'ready') return <p className="meta loading" role="status">Attention-Trace wird berechnet …</p>;

  const calculation = attentionCalculation(trace.data.layers[layer], head, query);
  if (!calculation || typeof layerCount !== 'number' || typeof headCount !== 'number') {
    return <p className="widget-error" role="alert">Die Attention-Daten sind unvollständig.</p>;
  }

  const tokens = trace.data.tokens.map((id) => model.token(id));
  const labels = tokens.map(({ text }) => text);
  const lastStep = STEPS.length - 1;
  const currentStep = STEPS[step];

  return (
    <div className="attention-steps">
      <div className="attention-steps__setup">
        <div className="attention-steps__selects">
          <label>
            Layer
            <select value={layer} onChange={(event) => setLayer(Number(event.target.value))}>
              {Array.from({ length: layerCount }, (_, i) => <option key={i} value={i}>{i + 1}</option>)}
            </select>
          </label>
          <label>
            Head
            <select value={head} onChange={(event) => setHead(Number(event.target.value))}>
              {Array.from({ length: headCount }, (_, i) => <option key={i} value={i}>{i + 1}</option>)}
            </select>
          </label>
        </div>
        <fieldset>
          <legend>Query-Token wählen</legend>
          <div className="attention-steps__tokens">
            {tokens.map(({ text, special }, i) => (
              <button
                type="button"
                key={i}
                className="attention-steps__token"
                data-special={special || undefined}
                aria-label={`Position ${i + 1}: ${text}`}
                aria-pressed={i === query}
                onClick={() => setQuery(i)}
              >
                {text}
              </button>
            ))}
          </div>
        </fieldset>
      </div>

      <div className="attention-steps__navigation" role="group" aria-label="Rechenschritte" onKeyDown={navigateSteps}>
        <ol className="attention-steps__sequence">
          {STEPS.map(({ label }, i) => (
            <li key={label}>
              <button
                type="button"
                ref={(element) => { stepButtons.current[i] = element; }}
                aria-controls={panelId}
                aria-current={step === i ? 'step' : undefined}
                onClick={() => moveStep(i)}
              >
                <span className="attention-steps__number">{i + 1}</span> {label}
              </button>
            </li>
          ))}
        </ol>
        <div className="attention-steps__paging">
          <button type="button" className="attention-steps__direction" aria-disabled={step === 0} onClick={() => moveStep(step - 1)}>
            <span aria-hidden="true">←</span> Zurück
          </button>
          <span className="attention-steps__position">Schritt {step + 1} von {STEPS.length}</span>
          <button type="button" className="attention-steps__direction" aria-disabled={step === lastStep} onClick={() => moveStep(step + 1)}>
            Weiter <span aria-hidden="true">→</span>
          </button>
        </div>
      </div>

      <div id={panelId} className="attention-steps__panel">
        <div className="attention-steps__explanation" aria-live="polite" aria-atomic="true">
          <h3>{currentStep.title}</h3>
          <p>
            {currentStep.explanation}
            {step === 1 && <> <span className="mono">d = {calculation.query.length}, √d = {formatAttentionNumber(calculation.divisor)}</span>.</>}
          </p>
        </div>
        {step < lastStep && <ScoresTable calculation={calculation} tokens={labels} query={query} step={step} />}
        {step === 0 && (
          <VectorsTable caption="Query q und Keys K" columns={[
            { label: `q · ${labels[query]}`, vector: calculation.query },
            ...calculation.keys.map((vector, i) => ({ label: labels[i], vector })),
          ]} />
        )}
        {step === lastStep && (
          <VectorsTable caption="Values V und gewichtete Summe" weights={calculation.weights} columns={[
            ...calculation.values.map((vector, i) => ({ label: labels[i], vector, blocked: i > query })),
            { label: 'Summe', vector: calculation.output },
          ]} />
        )}
        <p className="attention-steps__precision">
          Anzeige auf drei Nachkommastellen gerundet. Der Originalwert steht im Tooltip jeder Zahl.
        </p>
      </div>
    </div>
  );
}

export function AttentionSteps() {
  return (
    <Figure num="5.1" caption="Attention Schritt für Schritt am Spielzeugmodell" stamp="toy">
      <WithToyModel>{(model) => <AttentionCalculation model={model} />}</WithToyModel>
    </Figure>
  );
}
