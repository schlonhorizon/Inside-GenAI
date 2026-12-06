import { useEffect, useMemo, useRef, useState } from 'react';
import { Figure, Slider } from '../../components/primitives';
import { formatFact, getFact } from '../../content/facts';
import {
  HIDDEN_UNITS,
  OUTPUT_OFFSET,
  PARAMETER_COUNT,
  makeTinyNetData,
  makeTinyNetParameters,
  tinyNetLoss,
  tinyNetProbability,
  tinyNetStep,
} from '../../engine/training/tinynet';
import './TinyNet.css';

const DATA = makeTinyNetData();
const TRAINING_STEPS = 160;
const STEPS_PER_FRAME = 2;
const TRAINING_BUDGET_MS = 4;
const PLOT_SIZE = 160;
const GRID_SIZE = 32;
const CELL_SIZE = PLOT_SIZE / GRID_SIZE;
const LOSS_FORMAT = new Intl.NumberFormat('de-DE', { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const WEIGHT_FORMAT = new Intl.NumberFormat('de-DE', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const SUBSCRIPTS = ['₁', '₂', '₃', '₄'];

const PARAMETER_GROUPS = [
  ...Array.from({ length: HIDDEN_UNITS }, (_, unit) => ({
    title: `Verborgenes Neuron ${unit + 1}`,
    offset: unit * 3,
    labels: ['Gewicht für x₁', 'Gewicht für x₂', 'Bias'],
  })),
  { title: 'Ausgabeneuron', offset: OUTPUT_OFFSET, labels: [...SUBSCRIPTS.map((i) => `Gewicht für h${i}`), 'Bias'] },
];

type Snapshot = { params: number[]; history: number[] };

function fromParameters(params: number[]): Snapshot {
  return { params, history: [tinyNetLoss(params, DATA.test)] };
}

function decisionField(params: readonly number[]) {
  const bands = ['', '', '', '', ''];
  const previousRow = new Float64Array(GRID_SIZE);
  let boundary = '';

  for (let row = 0; row < GRID_SIZE; row++) {
    const y = row * CELL_SIZE;
    const x2 = 1 - (row + 0.5) * 2 / GRID_SIZE;
    let band = 0;
    let runStart = 0;
    let previous = 0;

    for (let col = 0; col < GRID_SIZE; col++) {
      const x = col * CELL_SIZE;
      const x1 = -1 + (col + 0.5) * 2 / GRID_SIZE;
      const probability = tinyNetProbability(params, x1, x2);
      const nextBand = Math.min(4, Math.floor(probability * 5));

      // Nachbarzellen desselben Farbtons als einen Pfadabschnitt zeichnen.
      if (nextBand !== band) {
        if (x > runStart) bands[band] += `M${runStart} ${y}H${x}v${CELL_SIZE}H${runStart}Z`;
        band = nextBand;
        runStart = x;
      }

      // Die Grenze liegt dort, wo die Vorhersage über oder unter 50 % wechselt.
      const predictsSquare = probability >= 0.5;
      if (col > 0 && predictsSquare !== (previous >= 0.5)) boundary += `M${x} ${y}v${CELL_SIZE}`;
      if (row > 0 && predictsSquare !== (previousRow[col] >= 0.5)) boundary += `M${x} ${y}h${CELL_SIZE}`;
      previous = probability;
      previousRow[col] = probability;
    }
    bands[band] += `M${runStart} ${y}H${PLOT_SIZE}v${CELL_SIZE}H${runStart}Z`;
  }

  return { bands, boundary };
}

const TRAINING_POINTS = DATA.train.map(({ x1, x2, label }, i) => {
  const x = (1 + x1) * PLOT_SIZE / 2;
  const y = (1 - x2) * PLOT_SIZE / 2;
  return label === 0
    ? <circle className="tiny-net__circle" key={i} cx={x} cy={y} r={2.25} />
    : <rect className="tiny-net__square" key={i} x={x - 2} y={y - 2} width="4" height="4" />;
});

function DecisionPlot({ params }: { params: number[] }) {
  const { bands, boundary } = useMemo(() => decisionField(params), [params]);

  return (
    <div className="tiny-net__panel">
      <div className="tiny-net__panel-head"><strong>Entscheidungsfläche</strong></div>
      <svg className="tiny-net__plot mono" viewBox="0 0 202 195" role="img" aria-label="Zwei Wolken aus Trainingspunkten. Die Sepiafläche zeigt die vorhergesagte Wahrscheinlichkeit für Quadrate. Die Linie markiert 50 Prozent.">
        <g transform="translate(30 8)">
          <g className="tiny-net__bands">
            {bands.map((d, i) => <path key={i} className={`tiny-net__seq-${i + 1}`} d={d} />)}
          </g>
          <path className="tiny-net__boundary-bg" d={boundary} />
          <path className="tiny-net__boundary" d={boundary} />
          {TRAINING_POINTS}
          <rect className="tiny-net__frame" width={PLOT_SIZE} height={PLOT_SIZE} />
          <text x="-5" y="7" textAnchor="end">1</text>
          <text x="-5" y="83" textAnchor="end">0</text>
          <text x="-5" y="160" textAnchor="end">−1</text>
          <text x="-23" y="65">x₂</text>
          <text x="0" y="173">−1</text>
          <text x="80" y="173" textAnchor="middle">0</text>
          <text x="160" y="173" textAnchor="end">1</text>
          <text x="80" y="186" textAnchor="middle">x₁</text>
        </g>
      </svg>
      <div className="tiny-net__legend">
        <span>○ Kreis</span><span>■ Quadrat</span><span>┄ Grenze bei 50 %</span>
      </div>
      <div className="tiny-net__scale">
        <span>Wahrscheinlichkeit für Quadrat</span>
        <div className="tiny-net__swatches" aria-hidden="true">
          {bands.map((_, i) => <span className={`tiny-net__seq-${i + 1}`} key={i} />)}
        </div>
        <div className="tiny-net__scale-labels mono"><span>0 %</span><span>100 %</span></div>
      </div>
    </div>
  );
}

function LossPlot({ history, training }: { history: number[]; training: boolean }) {
  const latest = history[history.length - 1];
  const maxLoss = Math.max(1, Math.ceil(Math.max(...history)));
  const y = (loss: number) => PLOT_SIZE * (1 - loss / maxLoss);
  const x = (step: number) => PLOT_SIZE * step / TRAINING_STEPS;
  const points = history.map((loss, step) => `${x(step)},${y(loss)}`).join(' ');

  return (
    <div className="tiny-net__panel">
      <div className="tiny-net__panel-head">
        <strong>Test-Loss</strong><span className="mono">{LOSS_FORMAT.format(latest)}</span>
      </div>
      <svg className="tiny-net__plot mono" viewBox="0 0 202 195" role="img" aria-label={`Loss auf den Testpunkten nach ${history.length - 1} Schritten: ${LOSS_FORMAT.format(latest)}.`}>
        <g transform="translate(30 8)">
          <rect className="tiny-net__frame" width={PLOT_SIZE} height={PLOT_SIZE} />
          <path className="tiny-net__guide" d={`M0 ${y(maxLoss / 2)}H${PLOT_SIZE}`} />
          <path className="tiny-net__target" d={`M0 ${y(0.2)}H${PLOT_SIZE}`} />
          <polyline className="tiny-net__trace" points={points} />
          <circle className="tiny-net__loss-dot" data-training={training} cx={x(history.length - 1)} cy={y(latest)} r="2.5" />
          <text x="-5" y="7" textAnchor="end">{formatFact(maxLoss)}</text>
          <text x="-5" y="83" textAnchor="end">{formatFact(maxLoss / 2)}</text>
          <text x="-5" y="160" textAnchor="end">0</text>
          <text x="0" y="173">0</text>
          <text x="80" y="173" textAnchor="middle">{TRAINING_STEPS / 2}</text>
          <text x="160" y="173" textAnchor="end">{TRAINING_STEPS}</text>
          <text x="80" y="186" textAnchor="middle">Schritt</text>
        </g>
      </svg>
      <p className="tiny-net__note">Fehler auf separaten Testpunkten. Die gestrichelte Linie markiert <span className="mono">0,2</span>.</p>
    </div>
  );
}

export function TinyNet() {
  const [snapshot, setSnapshot] = useState(() => fromParameters(makeTinyNetParameters()));
  const [training, setTraining] = useState(false);
  const [announcement, setAnnouncement] = useState('');
  const latest = useRef(snapshot);
  const pendingFrame = useRef<number | null>(null);
  const steps = snapshot.history.length - 1;
  const modelParameters = getFact('smollm2', 'params');

  useEffect(() => () => {
    if (pendingFrame.current !== null) cancelAnimationFrame(pendingFrame.current);
  }, []);

  function show(next: Snapshot) {
    latest.current = next;
    setSnapshot(next);
  }

  function stop(message: string) {
    if (pendingFrame.current !== null) cancelAnimationFrame(pendingFrame.current);
    pendingFrame.current = null;
    setTraining(false);
    setAnnouncement(message);
  }

  function trainFrame() {
    pendingFrame.current = null;
    const deadline = performance.now() + TRAINING_BUDGET_MS;
    let { params } = latest.current;
    const history = [...latest.current.history];

    // Pro Frame höchstens zwei vollständige Updates mit Luft für Layout und Paint.
    for (let step = 0; step < STEPS_PER_FRAME && history.length <= TRAINING_STEPS; step++) {
      params = tinyNetStep(params, DATA.train);
      history.push(tinyNetLoss(params, DATA.test));
      if (performance.now() >= deadline) break;
    }

    show({ params, history });
    if (history.length <= TRAINING_STEPS) {
      pendingFrame.current = requestAnimationFrame(trainFrame);
    } else {
      stop(`Training abgeschlossen. Test-Loss ${LOSS_FORMAT.format(history[history.length - 1])}.`);
    }
  }

  function toggleTraining() {
    if (pendingFrame.current !== null) {
      stop('Training pausiert.');
      return;
    }
    if (latest.current.history.length > TRAINING_STEPS) show(fromParameters(latest.current.params));
    setTraining(true);
    setAnnouncement('Training läuft.');
    pendingFrame.current = requestAnimationFrame(trainFrame);
  }

  function changeParameter(index: number, value: number) {
    if (pendingFrame.current !== null) stop('Training für die manuelle Anpassung beendet.');
    const params = [...latest.current.params];
    params[index] = value;
    show(fromParameters(params));
  }

  return (
    <Figure num="1.3" caption="Ein Mini-Netz entscheidet" stamp="toy">
      <div className="tiny-net">
        <div className="tiny-net__summary">
          <p>Dieses Netz <span className="mono">(2 → {HIDDEN_UNITS} → 1)</span><br /><strong className="mono">{PARAMETER_COUNT}</strong> Parameter</p>
          <p>SmolLM2<br />{modelParameters === undefined ? 'Parameterzahl nicht verfügbar' : <><strong className="mono">{formatFact(modelParameters)}</strong> Parameter</>}</p>
        </div>

        <p className="tiny-net__intro">Beim Training ändert das Netz Gewichte und Biases schrittweise, um den Fehler zu senken. Verstelle sie selbst und beobachte, wie sich die Grenze verschiebt.</p>

        <div className="tiny-net__actions">
          <button type="button" className="btn btn--primary" onClick={toggleTraining}>
            {training ? 'Pausieren' : steps > 0 && steps < TRAINING_STEPS ? 'Fortsetzen' : 'Trainieren'}
          </button>
          <button type="button" className="btn" onClick={() => {
            stop('Startgewichte wiederhergestellt.');
            show(fromParameters(makeTinyNetParameters()));
          }}>Zurücksetzen</button>
          <span className="tiny-net__steps">Schritt <span className="mono">{steps} / {TRAINING_STEPS}</span></span>
          <span className="visually-hidden" role="status">{announcement}</span>
        </div>

        <div className="tiny-net__plots">
          <DecisionPlot params={snapshot.params} />
          <LossPlot history={snapshot.history} training={training} />
        </div>

        <details className="tiny-net__manual">
          <summary>Gewichte und Biases von Hand einstellen</summary>
          <p className="tiny-net__note">Beim Verstellen beginnt die Loss-Kurve mit dem aktuellen Fehler neu.</p>
          <div className="tiny-net__parameters">
            {PARAMETER_GROUPS.map(({ title, offset, labels }) => (
              <fieldset className="tiny-net__group" key={title}>
                <legend>{title}</legend>
                {labels.map((label, index) => {
                  const parameter = offset + index;
                  return (
                    <Slider
                      key={label}
                      label={label}
                      min={Math.min(-8, Math.floor(snapshot.params[parameter]))}
                      max={Math.max(8, Math.ceil(snapshot.params[parameter]))}
                      step={0.01}
                      value={snapshot.params[parameter]}
                      onChange={(value) => changeParameter(parameter, value)}
                      format={(value) => WEIGHT_FORMAT.format(value)}
                      ticks={4}
                    />
                  );
                })}
              </fieldset>
            ))}
          </div>
        </details>
      </div>
    </Figure>
  );
}
