import { useState } from 'react';
import katex from 'katex';
import { Figure, Segmented, Slider } from '../../components/primitives';
import { useSettings } from '../../state/settings';
import { activate, weightedSum, type Activation } from './neuronMath';
import './Neuron.css';

const ACTIVATION_LABELS: Record<Activation, string> = { relu: 'ReLU', gelu: 'GELU', sigmoid: 'Sigmoid' };
const ACTIVATIONS = (Object.keys(ACTIVATION_LABELS) as Activation[]).map((value) => ({
  value,
  label: ACTIVATION_LABELS[value],
}));
const INITIAL_INPUTS = [
  { input: 1, weight: 1 },
  { input: 0.5, weight: -0.5 },
  { input: -0.5, weight: 1.5 },
];
const SUBSCRIPTS = ['₁', '₂', '₃'];
const numberFormat = new Intl.NumberFormat('de-DE', { maximumFractionDigits: 3 });
const format = (value: number) => numberFormat.format(Math.abs(value) < 0.0005 ? 0 : value);
const factor = (value: number) => value < 0 ? `(${format(value)})` : format(value);

function ActivationPlot({ kind, label, sum, output }: { kind: Activation; label: string; sum: number; output: number }) {
  const limit = Math.max(3, Math.ceil(Math.abs(sum)));
  const minimum = kind === 'gelu' ? -0.22 : 0;
  const maximum = kind === 'sigmoid' ? 1 : limit;
  const x = (z: number) => 38 + ((z + limit) / (2 * limit)) * 232;
  const y = (value: number) => 130 - ((value - minimum) / (maximum - minimum)) * 97;
  const curve = Array.from({ length: 121 }, (_, i) => {
    const z = -limit + (i / 120) * 2 * limit;
    return `${i === 0 ? 'M' : 'L'}${x(z)} ${y(activate(kind, z))}`;
  }).join(' ');

  return (
    <svg
      className="neuron__diagram"
      viewBox="0 0 300 160"
      role="img"
      aria-label={`${label}-Kurve. Bei z = ${format(sum)} liegt der Ausgang bei ${format(output)}.`}
    >
      <text x="16" y="20">f(z)</text>
      <path className="neuron__axis" d={`M38 ${y(0)} H278 M${x(0)} 30 V134`} />
      <text x="284" y={y(0) + 4}>z</text>
      <text x="30" y={y(maximum) + 4} textAnchor="end">{format(maximum)}</text>
      <text x="30" y={y(0) + 4} textAnchor="end">0</text>
      <text x={x(-limit)} y="151" textAnchor="middle">{format(-limit)}</text>
      <text x={x(limit)} y="151" textAnchor="middle">{format(limit)}</text>
      <path d={curve} />
      <path className="neuron__guide" d={`M${x(sum)} ${y(0)} V${y(output)} H${x(0)}`} />
      <circle className="neuron__point" cx={x(sum)} cy={y(output)} r="4.25" />
    </svg>
  );
}

export function Neuron() {
  const [inputs, setInputs] = useState(INITIAL_INPUTS);
  const [bias, setBias] = useState(0.75);
  const [kind, setKind] = useState<Activation>('relu');
  const math = useSettings((settings) => settings.math);
  const activationName = ACTIVATION_LABELS[kind];
  const sum = weightedSum(inputs, bias);
  const output = activate(kind, sum);
  const terms = inputs.map(({ weight, input }) => `${factor(weight)} × ${factor(input)} +`);
  const formula = math
    ? katex.renderToString(String.raw`z = w_1x_1 + w_2x_2 + w_3x_3 + b = ${format(sum).replace(',', '{,}')}`)
    : '';

  function updateInput(index: number, field: 'input' | 'weight', value: number) {
    setInputs((previous) => previous.map((entry, i) => i === index ? { ...entry, [field]: value } : entry));
  }

  return (
    <Figure num="1.1" caption="Ein Neuron" stamp="toy">
      <div className="neuron">
        <div className="neuron__visuals">
          <svg
            className="neuron__diagram"
            viewBox="0 0 300 160"
            role="img"
            aria-label="Die gewichteten Eingänge und der Bias fließen in die Summe. Die Aktivierungsfunktion berechnet daraus den Ausgang."
          >
            {inputs.map(({ input, weight }, index) => {
              const y = 52 + 32 * index;
              return (
                <g key={index}>
                  <text x="10" y={y + 4}>x{SUBSCRIPTS[index]}</text>
                  <text x="62" y={y + 4} textAnchor="end">{format(input)}</text>
                  <path
                    className="neuron__weight"
                    d={`M72 ${y} C95 ${y}, 101 84, 125 84`}
                    strokeWidth={2 * Math.abs(weight)}
                  />
                </g>
              );
            })}
            <text x="140" y="20" textAnchor="middle">b = {format(bias)}</text>
            <path d="M140 26 V69 m-4 -5 4 5 4 -5" />
            <rect x="125" y="69" width="30" height="30" rx="6" />
            <text x="140" y="88" textAnchor="middle">Σ</text>
            <path d="M155 84 H183 m-5 -4 5 4 -5 4" />
            <rect x="183" y="69" width="61" height="30" rx="6" />
            <text x="213.5" y="88" textAnchor="middle">{activationName}</text>
            <path d="M244 84 H271 m-5 -4 5 4 -5 4" />
            <text x="286" y="88" textAnchor="middle">y</text>
            <text x="140" y="129" textAnchor="middle">Summe</text>
            <text x="286" y="129" textAnchor="end">Ausgang</text>
          </svg>
          <ActivationPlot kind={kind} label={activationName} sum={sum} output={output} />
        </div>

        <div className="neuron__readings">
          <div>
            <div className="meta">Gewichtete Summe</div>
            <div className="neuron__equation mono">
              <span>w₁x₁ + w₂x₂ + w₃x₃ + b</span>
              <div className="neuron__substitution">
                <span>= </span>
                {terms.map((term, index) => <span key={index}>{term} </span>)}
                <span>{factor(bias)} = <strong>{format(sum)}</strong></span>
              </div>
            </div>
            {math && <div className="neuron__formula math-layer" dangerouslySetInnerHTML={{ __html: formula }} />}
          </div>
          <div>
            <div className="meta">Ausgang</div>
            <div className="mono">{activationName}({format(sum)}) = <strong>{format(output)}</strong></div>
          </div>
        </div>

        <div className="neuron__controls">
          {inputs.map(({ input, weight }, index) => (
            <div className="neuron__input-pair" key={index}>
              <Slider
                label={`Eingang x${SUBSCRIPTS[index]}`}
                value={input} min={-2} max={2} step={0.05} format={format}
                onChange={(value) => updateInput(index, 'input', value)}
              />
              <Slider
                label={`Gewicht w${SUBSCRIPTS[index]}`}
                value={weight} min={-2} max={2} step={0.05} format={format}
                onChange={(value) => updateInput(index, 'weight', value)}
              />
            </div>
          ))}
          <Slider label="Bias b" value={bias} min={-2} max={2} step={0.05} format={format} onChange={setBias} />
          <Segmented label="Aktivierung" value={kind} options={ACTIVATIONS} onChange={setKind} />
        </div>
      </div>
    </Figure>
  );
}
