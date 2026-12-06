import { useMemo, useRef, useState, type CSSProperties } from 'react';
import { Segmented, Toggle } from '../../components/primitives';
import { EXAMPLES } from '../../content/examples';
import { getFact } from '../../content/facts';
import { loadToyModel, type LanguageModel, type TokenView, type ToyLanguageModel } from '../../engine/lm';
import { INSTRUCT_MODEL } from '../../engine/real';
import { rankOrder, softmax } from '../../engine/sampling';
import { useAsync } from '../../hooks/useAsync';
import { useTrace } from '../../hooks/useTrace';
import { ModelBar, ModelFigure, ModelPromptInput, promptIdsOrNull, usePromptPerKind, useWidgetModel } from '../shared/model';
import { AttentionHeatmap, HeadGalleryGrid, HeadGalleryPortal } from './HeadGallery';
import './AttentionViewer.css';

const VIEW_OPTIONS = [
  { value: 'lines', label: 'Linien' },
  { value: 'heatmap', label: 'Heatmap' },
] as const;
type View = (typeof VIEW_OPTIONS)[number]['value'];

const percent = new Intl.NumberFormat('de-DE', { style: 'percent', maximumFractionDigits: 2 });
const pointChange = new Intl.NumberFormat('de-DE', { maximumFractionDigits: 3, signDisplay: 'exceptZero' });
const weightNumber = new Intl.NumberFormat('de-DE', { minimumFractionDigits: 4, maximumFractionDigits: 4 });

function showToken({ text }: TokenView) {
  return text.replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '⇥') || '∅';
}

function TokenLabel({ token, position }: { token: TokenView; position: number }) {
  return <><span className="attention-position">{position + 1}</span> <span>{showToken(token)}</span></>;
}

function AttentionPattern({ rows, tokens, view }: { rows: Float32Array[]; tokens: TokenView[]; view: View }) {
  const [selected, setSelected] = useState(tokens.length - 1);
  const row = rows[selected];
  const queryButtons = tokens.map((token, i) => (
    <button
      key={i}
      type="button"
      className="attention-token mono"
      title={showToken(token)}
      aria-label={`Attention-Zeile ${i + 1}: ${showToken(token)}`}
      aria-pressed={i === selected}
      onClick={() => setSelected(i)}
    >
      <TokenLabel token={token} position={i} />
    </button>
  ));

  return (
    <div className="attention-pattern">
      <div className="attention-scroll" role="region" aria-label="Attention-Diagramm" tabIndex={0}>
        {view === 'lines' ? (
          <div className="attention-lines" style={{ '--token-count': tokens.length } as CSSProperties}>
            <span className="meta">Von (Query)</span>
            <span className="meta attention-lines__label">Gewicht →</span>
            <span className="meta">Auf (Key)</span>
            <div className="attention-token-list">{queryButtons}</div>
            <svg className="attention-lines__plot" viewBox={`0 0 100 ${tokens.length}`} preserveAspectRatio="none" aria-hidden="true">
              {rows.map((weights, query) => (
                <g key={query} data-active={query === selected}>
                  {Array.from(weights.subarray(0, query + 1), (weight, key) =>
                    weight > 0 ? (
                      <line key={key} x1="0" x2="100" y1={query + 0.5} y2={key + 0.5} strokeWidth={weight * 6} />
                    ) : null,
                  )}
                </g>
              ))}
            </svg>
            <div className="attention-token-list" aria-hidden="true">
              {tokens.map((token, i) => (
                <span key={i} className="attention-token mono" title={showToken(token)}><TokenLabel token={token} position={i} /></span>
              ))}
            </div>
          </div>
        ) : (
          <div className="attention-matrix" style={{ '--token-count': tokens.length } as CSSProperties}>
            <span className="meta">Query ↓</span>
            <span className="meta">Key →</span>
            <div className="attention-matrix__indices mono" aria-hidden="true">
              {tokens.map((token, i) => <span key={i} title={showToken(token)}>{i + 1}</span>)}
            </div>
            <div className="attention-token-list">{queryButtons}</div>
            <AttentionHeatmap rows={rows} selectedRow={selected} />
          </div>
        )}
      </div>
      {view === 'heatmap' && (
        <div className="attention-scale small muted">
          Gewicht <span className="mono">0</span>
          <svg className="attention-heatmap" viewBox="0 0 5 1" aria-hidden="true">
            {Array.from({ length: 5 }, (_, i) => <path key={i} data-level={i} d={`M${i} 0h.92v1h-.92Z`} />)}
          </svg>
          <span className="mono">1</span> · leere Felder sind kausal maskiert
        </div>
      )}
      <div className="attention-row">
        <p className="small">Attention-Zeile für <strong className="mono">{selected + 1} {showToken(tokens[selected])}</strong></p>
        <ul className="attention-row__values mono" aria-label="Gewichte der gewählten Attention-Zeile">
          {tokens.map((token, i) => (
            <li key={i} data-masked={i > selected}>
              <span><TokenLabel token={token} position={i} /></span>
              <span title={i > selected ? 'Kausal maskiert' : undefined}>{i > selected ? 'maskiert' : weightNumber.format(row[i])}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function DistributionComparison({ model, original, changed }: {
  model: LanguageModel;
  original: Float32Array;
  changed: Float32Array | undefined;
}) {
  const before = useMemo(() => softmax(original), [original]);
  const after = useMemo(() => changed === original ? before : changed && softmax(changed), [before, original, changed]);
  const topBefore = useMemo(() => rankOrder(before).slice(0, 10), [before]);
  const topAfter = useMemo(() => after === before ? topBefore : after && rankOrder(after).slice(0, 10), [after, before, topBefore]);
  const ids = [...new Set([...topBefore, ...(topAfter ?? [])])];
  const maxChange = after ? Math.max(...ids.map((id) => Math.abs(after[id] - before[id]))) : 0;

  return (
    <div className="attention-scroll" role="region" aria-label="Vergleich der Next-Token-Verteilungen" tabIndex={0}>
      <table className="attention-distribution">
        <caption className="small muted">Top 10 beider Verteilungen · Änderung in Prozentpunkten</caption>
        <thead>
          <tr><th scope="col">Token</th><th scope="col">Vorher</th><th scope="col">Nachher</th><th scope="col">Änderung</th></tr>
        </thead>
        <tbody className="mono">
          {ids.map((id) => {
            const delta = after ? after[id] - before[id] : 0;
            const direction = Math.sign(delta);
            return (
              <tr key={id}>
                <th scope="row">{showToken(model.token(id))}</th>
                <td>{percent.format(before[id])}</td>
                <td>{after ? percent.format(after[id]) : '–'}</td>
                <td>
                  <div className="attention-change" data-direction={direction}>
                    <span className="attention-change__scale" aria-hidden="true">
                      <span style={{ width: `${maxChange ? (Math.abs(delta) / maxChange) * 50 : 0}%` }} />
                    </span>
                    <span>{after ? formatChange(delta) : '–'}</span>
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function formatChange(delta: number) {
  if (delta === 0) return '0';
  const points = delta * 100;
  const arrow = delta > 0 ? '▲' : '▼';
  return `${arrow} ${Math.abs(points) < 0.0005 ? '<0,001' : pointChange.format(points)}`;
}

function AttentionLab({ model, prompt, settled, setPrompt }: {
  model: LanguageModel;
  prompt: string;
  settled: string;
  setPrompt: (value: string) => void;
}) {
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [view, setView] = useState<View>('lines');
  const [ablated, setAblated] = useState(false);
  const headSelect = useRef<HTMLSelectElement>(null);
  const factModel = model.kind === 'toy' ? 'toy' : model.id.startsWith(`${INSTRUCT_MODEL}/`) ? 'smollm2-instruct' : 'smollm2';
  const layerCount = getFact(factModel, 'layers');
  const headCount = getFact(factModel, 'heads');
  const hasDimensions = typeof layerCount === 'number' && typeof headCount === 'number';
  const waitingForInput = prompt.trim() !== '' && prompt !== settled;
  const ids = useMemo(() => hasDimensions && settled.trim() ? promptIdsOrNull(model, settled) : null, [hasDimensions, model, settled]);
  const state = useTrace(model, waitingForInput || !prompt.trim() ? null : ids, { attn: true, layers: [layer], logits: true });
  const trace = state.status === 'ready' ? state.data : null;
  const heads = trace?.layers[layer]?.attn;
  const tokens = useMemo(() => trace?.tokens.map((id) => model.token(id)) ?? [], [model, trace]);
  const patch = useTrace(model, ablated && trace && ids ? ids : null, { layers: [], logits: true, patches: [{ layer, head }] });

  const status = waitingForInput || state.status === 'loading' ? 'Attention wird berechnet …'
    : !prompt.trim() ? 'Gib einen Prompt ein, um die Attention zu berechnen.'
    : !ids ? `Der Prompt darf höchstens ${model.promptLimit} Tokens enthalten.`
    : null;

  function selectHead(nextHead: number) {
    if (nextHead !== head) setAblated(false);
    setHead(nextHead);
  }

  if (!hasDimensions) {
    return <p className="small" role="alert">Für {model.label} fehlen die Modellangaben zu Layern und Heads.</p>;
  }

  return (
    <>
      <ModelPromptInput model={model} value={prompt} onChange={(value) => { setPrompt(value); setAblated(false); }} showVocab={false} />
      <div className="attention-controls">
        <label className="field">
          <span className="meta">Layer</span>
          <select className="select mono" aria-label="Layer" value={layer} onChange={(event) => { setLayer(Number(event.target.value)); setAblated(false); }}>
            {Array.from({ length: layerCount }, (_, i) => <option key={i} value={i}>{i + 1}</option>)}
          </select>
        </label>
        <label className="field">
          <span className="meta">Head</span>
          <select className="select mono" aria-label="Head" ref={headSelect} value={head} onChange={(event) => selectHead(Number(event.target.value))}>
            {Array.from({ length: headCount }, (_, i) => <option key={i} value={i}>{i + 1}</option>)}
          </select>
        </label>
        <Segmented label="Ansicht" value={view} options={[...VIEW_OPTIONS]} onChange={setView} />
      </div>

      {status && <p className="small muted" role="status">{status}</p>}
      {state.status === 'error' && <p className="small" role="alert">Die Attention-Berechnung ist fehlgeschlagen: {state.error.message}</p>}
      {heads && trace && <AttentionPattern key={trace.tokens.join(',')} view={view} rows={heads[head]} tokens={tokens} />}

      <section className="attention-ablation" aria-label="Head-Ablation">
        <h3>Head-Ablation</h3>
        <p className="small muted">Schalte den Beitrag von Head {head + 1} in Layer {layer + 1} aus. Wie ändern sich die Chancen für das nächste Token?</p>
        <div className="attention-controls">
          <Toggle label="Head aktiv" checked={!ablated} onChange={(active) => setAblated(!active)} />
          <button type="button" className="btn btn--small" onClick={() => setAblated(false)}>Zurücksetzen</button>
        </div>
        {ablated && patch.status === 'loading' && <p className="small muted" role="status">Verteilung ohne Head wird berechnet …</p>}
        {ablated && patch.status === 'error' && <p className="small" role="alert">Die Ablation ist fehlgeschlagen: {patch.error.message}</p>}
        {trace?.logits && (
          <DistributionComparison
            model={model}
            original={trace.logits}
            changed={!ablated ? trace.logits : patch.status === 'ready' ? patch.data.logits : undefined}
          />
        )}
      </section>

      <HeadGalleryPortal>
        {heads ? (
          <HeadGalleryGrid layer={layer} selectedHead={head} heads={heads} onSelect={(nextHead) => {
            selectHead(nextHead);
            headSelect.current?.focus();
          }} />
        ) : <p className="small muted">{status ?? 'Keine Attention-Muster verfügbar.'}</p>}
      </HeadGalleryPortal>
    </>
  );
}

function AttentionWithModel({ toy }: { toy: ToyLanguageModel }) {
  const model = useWidgetModel(toy);
  const prompt = usePromptPerKind(model, EXAMPLES.toyPrompts[0], EXAMPLES.realPrompts[0]);
  return <AttentionLab key={model.id} model={model} {...prompt} />;
}

export function AttentionViewer() {
  const toy = useAsync(loadToyModel);
  return (
    <ModelFigure num="5.2" caption={({ label }) => `Attention-Gewichte und Wirkung eines Heads · ${label}`}>
      <div className="attention-viewer">
        <h3>Attention-Viewer</h3>
        <ModelBar />
        {toy.status === 'ready' ? <AttentionWithModel toy={toy.data} /> : (
          <p className="small" role={toy.status === 'error' ? 'alert' : 'status'}>
            {toy.status === 'error' ? `Das Spielzeugmodell konnte nicht geladen werden: ${toy.error.message}` : 'Spielzeugmodell wird geladen …'}
          </p>
        )}
      </div>
    </ModelFigure>
  );
}
