import { useEffect, useId, useRef, useState } from 'react';
import { Figure } from '../../components/primitives';
import { EXAMPLES } from '../../content/examples';
import type { LanguageModel, TokenView, ToyLanguageModel } from '../../engine/lm';
import { ModelBar, promptIdsOrNull, useWidgetModel } from '../shared/model';
import { pct, showWhitespace, WithToyModel } from '../shared/Shared';
import './LogitLens.css';

const TOP_K = 5;
const normFormat = new Intl.NumberFormat('de-DE', { maximumFractionDigits: 2 });
const timeFormat = new Intl.NumberFormat('de-DE', { maximumFractionDigits: 0 });

type LensToken = TokenView & { probability: number };
type LensLayer = {
  tokens: LensToken[];
  residual: number;
  attention: number;
  mlp: number;
};
type Calculation =
  | { status: 'idle' }
  | { status: 'running'; started: number }
  | { status: 'ready'; layers: LensLayer[]; ms: number }
  | { status: 'error'; message: string };

function ElapsedTime({ started }: { started: number }) {
  const [ms, setMs] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => setMs(performance.now() - started), 125);
    return () => window.clearInterval(timer);
  }, [started]);
  return <span className="mono" aria-hidden="true">{timeFormat.format(ms)} ms</span>;
}

function Norms({ layers }: { layers: LensLayer[] }) {
  const maxResidual = Math.max(...layers.map((layer) => layer.residual)) || 1;
  const maxContribution = Math.max(...layers.flatMap((layer) => [layer.attention, layer.mlp])) || 1;
  const points = layers.map(({ residual }, index) => ({
    x: 5 + 410 * (layers.length === 1 ? 0.5 : index / (layers.length - 1)),
    y: 49 - 42 * residual / maxResidual,
  }));
  return (
    <div className="logit-lens__norms">
      <div>
        <h3>Norm des Residual Streams</h3>
        <p className="small muted">L2-Norm nach beiden Additionen, jeweils an der letzten Promptposition.</p>
        <svg
          className="logit-lens__sparkline"
          viewBox="0 0 420 55"
          role="img"
          aria-label={`Residual-Norm von ${normFormat.format(layers[0].residual)} in Layer 1 bis ${normFormat.format(layers[layers.length - 1].residual)} in Layer ${layers.length}. Skala ab 0. Einzelwerte stehen in der folgenden Tabelle.`}
        >
          <path className="logit-lens__axis" d="M5 49 H415" />
          <polyline points={points.map(({ x, y }) => `${x},${y}`).join(' ')} />
          {points.map(({ x, y }, index) => <circle key={index} cx={x} cy={y} r="2.5" />)}
        </svg>
        <div className="logit-lens__axis-labels mono small" aria-hidden="true">
          <span>Layer 1</span><span>Layer {layers.length}</span>
        </div>
      </div>
      <div>
        <h3>Beiträge von Attention und MLP</h3>
        <p className="small muted">Die Balken zeigen die L2-Normen der Zweigausgaben vor der Addition auf einer gemeinsamen Skala.</p>
        <table className="logit-lens__contributions mono" aria-label="Residual-Norm und Zweignormen pro Layer">
          <thead>
            <tr>
              <th scope="col">Layer</th>
              <th scope="col">Residual</th>
              <th scope="col">Attention</th>
              <th scope="col">MLP</th>
            </tr>
          </thead>
          <tbody>
            {layers.map(({ residual, attention, mlp }, index) => (
              <tr key={index}>
                <th scope="row">{index + 1}</th>
                <td>{normFormat.format(residual)}</td>
                {[attention, mlp].map((value, branch) => (
                  <td key={branch}>
                    {normFormat.format(value)}
                    <svg className="logit-lens__track" viewBox="0 0 100 4" preserveAspectRatio="none" aria-hidden="true">
                      <rect width="100" height="4" rx="2" />
                      <rect width={100 * value / maxContribution} height="4" rx="2" />
                    </svg>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function LensResults({ layers, target }: { layers: LensLayer[]; target: string }) {
  const first = layers.findIndex((layer) => layer.tokens.some((token) => token.text === target));
  const targetLabel = showWhitespace(target);
  return (
    <div className="logit-lens__results">
      <div>
        <h3>Top-{TOP_K} pro Layer</h3>
        <p className="small">
          <code>{targetLabel}</code>{' '}
          {first < 0 ? 'erscheint in keinem Layer in den Top-5.' : <>erscheint erstmals in Layer <strong className="mono">{first + 1}</strong> in den Top-5.</>}
          {target.startsWith(' ') && <span className="muted"> · am Tokenanfang steht für ein Leerzeichen.</span>}
        </p>
        <div className="logit-lens__strips" role="region" aria-label="Top-5-Tokenstreifen pro Layer" tabIndex={0}>
          <table className="logit-lens__tokens mono" aria-label="Top-5-Tokens nach Rang und Layer">
            <thead>
              <tr>
                <th scope="col">Layer</th>
                {Array.from({ length: TOP_K }, (_, index) => <th key={index} scope="col">Rang {index + 1}</th>)}
              </tr>
            </thead>
            <tbody>
              {layers.map(({ tokens }, index) => (
                <tr key={index} data-first={index === first}>
                  <th scope="row">
                    {index + 1}
                    {index === first && <span className="logit-lens__first">Erstmals</span>}
                  </th>
                  {tokens.map(({ id, text, special, probability }) => (
                    <td key={id} data-token-id={id}>
                      <span className="logit-lens__token" data-target={text === target} data-special={special}>
                        <span className="logit-lens__token-text">{showWhitespace(text)}</span>
                        <span className="logit-lens__probability">{pct(probability)}</span>
                      </span>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <Norms layers={layers} />
    </div>
  );
}

function LensCalculation({ model }: { model: LanguageModel }) {
  const isToy = model.kind === 'toy';
  const prompt = isToy ? EXAMPLES.toyPrompts[0] : EXAMPLES.leitbeispiel.prompt;
  const target = isToy ? 'paris' : ' Paris';
  const session = useId();
  const active = useRef<AbortController | null>(null);
  const [result, setResult] = useState<Calculation>({ status: 'idle' });

  useEffect(() => () => active.current?.abort(), []);

  async function calculate() {
    if (active.current) return;
    const request = new AbortController();
    active.current = request;
    const started = performance.now();
    setResult({ status: 'running', started });

    try {
      // Vor der synchronen Spielzeugrechnung dem Browser einen Frame zum Rendern geben.
      await new Promise<void>((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
      if (request.signal.aborted) return;
      const calculationStart = performance.now();
      const ids = promptIdsOrNull(model, prompt);
      if (!ids) throw new Error('Das Leitbeispiel passt nicht in den Modellkontext.');
      const trace = await model.traceFor(ids, {
        session, logitLens: true, residNorm: true, attnOutNorm: true, mlpOutNorm: true,
      });
      const layers: LensLayer[] = [];
      for (const [index, layer] of trace.layers.entries()) {
        if (request.signal.aborted) return;
        const residual = layer?.residNorm?.at(-1);
        const attention = layer?.attnOutNorm?.at(-1);
        const mlp = layer?.mlpOutNorm?.at(-1);
        if (residual === undefined || attention === undefined || mlp === undefined) {
          throw new Error(`Normen für Layer ${index + 1} fehlen im Modell-Trace.`);
        }
        const top = await model.logitLens(index, TOP_K, trace);
        const tokens = top.map(({ id, probability }) => ({ ...model.token(id), probability }));
        layers.push({ tokens, residual, attention, mlp });
      }
      if (!request.signal.aborted) setResult({ status: 'ready', layers, ms: performance.now() - calculationStart });
    } catch (error) {
      if (!request.signal.aborted) {
        setResult({ status: 'error', message: error instanceof Error ? error.message : String(error) });
      }
    } finally {
      active.current = null;
    }
  }

  const busy = result.status === 'running';
  return (
    <div className="logit-lens">
      <p className="logit-lens__prompt mono" lang={isToy ? 'de' : 'en'}>{prompt}</p>
      {isToy && <p className="small muted">Das Spielzeugmodell rechnet mit dem deutschen Leitbeispiel.</p>}
      <p className="small muted">Die Ausgabe jedes Layers wird an der letzten Promptposition auf das Vokabular projiziert.</p>
      <div className="logit-lens__controls">
        <button type="button" className="btn btn--primary" aria-disabled={busy} onClick={calculate}>
          Logit Lens berechnen
        </button>
        <div className="logit-lens__timing small">
          <span role="status">
            {busy && 'Berechnung läuft …'}
            {result.status === 'ready' && <>Berechnet in <span className="mono">{timeFormat.format(result.ms)} ms</span></>}
          </span>
          {busy && <ElapsedTime started={result.started} />}
        </div>
      </div>
      {result.status === 'error' && <p className="widget-error small" role="alert">Die Berechnung ist fehlgeschlagen. {result.message}</p>}
      {result.status === 'ready' && <LensResults layers={result.layers} target={target} />}
    </div>
  );
}

function LoadedLogitLens({ toy }: { toy: ToyLanguageModel }) {
  const model = useWidgetModel(toy);
  return (
    <Figure num="6.2" caption={<>Logit Lens und Normen · {model.label}</>} stamp={model.stamp}>
      <ModelBar />
      <LensCalculation key={model.id} model={model} />
    </Figure>
  );
}

export function LogitLens() {
  return <WithToyModel>{(toy) => <LoadedLogitLens toy={toy} />}</WithToyModel>;
}
