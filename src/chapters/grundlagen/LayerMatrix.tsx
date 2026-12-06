import { motion } from 'motion/react';
import { useId, useState } from 'react';
import { Figure } from '../../components/primitives';
import { useReducedMotionPref } from '../../state/settings';
import './LayerMatrix.css';

const INPUT = [2, -1, 1];
const NEURONS = [
  { weights: [1, 2, -1], bias: 2 },
  { weights: [0, 1, 2], bias: -2 },
  { weights: [-1, 0, 1], bias: 3 },
].map(({ weights, bias }) => ({
  weights,
  bias,
  output: weights.reduce((sum, weight, i) => sum + weight * INPUT[i], bias),
}));

const SUBSCRIPTS = ['₁', '₂', '₃'];
const format = (value: number) => String(value).replace('-', '−');

function Vector({ name, label, values }: { name: string; label: string; values: number[] }) {
  return (
    <div role="group" aria-label={label}>
      <div className="layer-matrix__term" aria-hidden="true">{name}</div>
      <div className="layer-matrix__brackets">
        {values.map((value, i) => <span className="layer-matrix__cell" key={i}>{format(value)}</span>)}
      </div>
    </div>
  );
}

export function LayerMatrix() {
  const [collapsed, setCollapsed] = useState(false);
  const [hovered, setHovered] = useState<number>();
  const [focused, setFocused] = useState<number>();
  const [selected, setSelected] = useState<number>();
  const reduced = useReducedMotionPref();
  const neuronsId = useId();
  const active = hovered ?? focused ?? selected;

  function rowInteraction(i: number) {
    return {
      'aria-pressed': selected === i,
      'data-active': active === i,
      onPointerEnter: () => setHovered(i),
      onPointerLeave: () => setHovered(undefined),
      onFocus: () => {
        setHovered(undefined);
        setFocused(i);
      },
      onBlur: () => setFocused(undefined),
      onClick: () => setSelected(selected === i ? undefined : i),
    };
  }

  return (
    <Figure num="1.2" caption="Eine Schicht als Matrix" stamp="toy">
      <div className="layer-matrix">
        <div className="layer-matrix__intro">
          <p>Alle drei Neuronen nutzen dasselbe <span className="mono">x</span>. Jede Zeile von <span className="mono">W</span> enthält die Gewichte eines Neurons.</p>
          <button type="button" className="btn" aria-expanded={!collapsed} aria-controls={neuronsId} onClick={() => setCollapsed(!collapsed)}>
            {collapsed ? 'Ausklappen' : 'Zusammenklappen'}
          </button>
        </div>

        <div className="layer-matrix__stage mono" data-collapsed={collapsed}>
          <div className="layer-matrix__neurons" id={neuronsId} role="group" aria-label="Drei Neuronen">
            {NEURONS.map(({ weights, bias, output }, i) => (
              <motion.button
                type="button"
                className="layer-matrix__neuron"
                key={i}
                layout={reduced ? false : 'position'}
                transition={{ duration: 0.3, ease: [0.2, 0.7, 0.2, 1] }}
                aria-label={`Neuron ${i + 1}, Gewichte ${weights.join(', ')}, Bias ${bias}, Summe ${output}`}
                {...rowInteraction(i)}
              >
                <span aria-hidden="true">{collapsed ? `N${SUBSCRIPTS[i]}` : `Neuron ${i + 1}`}</span>
                {!collapsed && (
                  <span className="layer-matrix__sum" aria-hidden="true">
                    {weights.map((weight, j) => `${format(weight)}·${INPUT[j] < 0 ? `(${format(INPUT[j])})` : INPUT[j]}`).join(' + ')}
                    <br />{bias < 0 ? '−' : '+'} {Math.abs(bias)} = <strong>{format(output)}</strong>
                  </span>
                )}
              </motion.button>
            ))}
          </div>

          <div className="layer-matrix__formula" role="group" aria-label="Gewichtsmatrix W mal Eingabevektor x plus Biasvektor b ergibt Ausgabevektor y">
            <div role="group" aria-label="Gewichtsmatrix W">
              <div className="layer-matrix__term" aria-hidden="true">W</div>
              <div className="layer-matrix__brackets">
                {NEURONS.map(({ weights }, i) => (
                  <button
                    type="button"
                    className="layer-matrix__cell layer-matrix__row"
                    key={i}
                    aria-label={`Zeile ${i + 1} von W, Gewichte ${weights.join(', ')}`}
                    {...rowInteraction(i)}
                  >
                    {weights.map((weight, j) => <span key={j} aria-hidden="true">{format(weight)}</span>)}
                  </button>
                ))}
              </div>
            </div>
            <span className="layer-matrix__operator" aria-hidden="true">·</span>
            <Vector name="x" label="Eingaben x" values={INPUT} />
            <span className="layer-matrix__operator" aria-hidden="true">+</span>
            <Vector name="b" label="Biases b" values={NEURONS.map(({ bias }) => bias)} />
            <span className="layer-matrix__operator" aria-hidden="true">=</span>
            <Vector name="y" label="Gewichtete Summen y" values={NEURONS.map(({ output }) => output)} />
          </div>
        </div>
      </div>
    </Figure>
  );
}
