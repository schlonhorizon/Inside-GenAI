import { useState, type PointerEvent } from 'react';
import { Figure, Slider } from '../../components/primitives';
import { cosineSimilarity, dotProduct, magnitude, polarVector } from './neuronMath';
import './DotProduct.css';

type Polar = { angle: number; length: number };
type VectorName = 'a' | 'b';

const CENTER = 140;
const SCALE = 34;
const MAX_LENGTH = 3;
const VECTOR_NAMES: VectorName[] = ['a', 'b'];
const numberFormat = new Intl.NumberFormat('de-DE', { maximumFractionDigits: 3 });
const format = (value: number) => numberFormat.format(Math.abs(value) < 0.0005 ? 0 : value);

function AngleArc({ a, b }: { a: Polar; b: Polar }) {
  const delta = ((b.angle - a.angle + 540) % 360) - 180;
  if (!a.length || !b.length || !delta) return null;

  const radius = Math.min(29, Math.min(a.length, b.length) * SCALE * 0.7);
  const end = polarVector(delta, radius);
  return (
    <path
      className="dot-product__angle"
      transform={`translate(${CENTER} ${CENTER}) rotate(${-a.angle})`}
      d={`M${radius} 0 A${radius} ${radius} 0 0 ${delta < 0 ? 1 : 0} ${end.x} ${-end.y}`}
    />
  );
}

export function DotProduct() {
  const [vectors, setVectors] = useState<Record<VectorName, Polar>>({
    a: { angle: 25, length: 2.5 },
    b: { angle: 95, length: 2 },
  });
  const a = polarVector(vectors.a.angle, vectors.a.length);
  const b = polarVector(vectors.b.angle, vectors.b.length);
  const cosine = cosineSimilarity(a, b);

  const setVector = (name: VectorName, values: Partial<Polar>) => {
    setVectors((previous) => ({ ...previous, [name]: { ...previous[name], ...values } }));
  };

  function dragVector(event: PointerEvent<SVGCircleElement>, name: VectorName) {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
    const matrix = event.currentTarget.ownerSVGElement?.getScreenCTM();
    if (!matrix) return;

    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    const x = point.x - CENTER;
    const y = CENTER - point.y;
    const length = Math.min(MAX_LENGTH, Math.round(Math.hypot(x, y) / SCALE * 100) / 100);
    const angle = (Math.round(Math.atan2(y, x) * 180 / Math.PI) + 360) % 360;
    setVector(name, length === 0 ? { length } : { angle, length });
  }

  return (
    <Figure num="1.4" caption="Skalarprodukt als Ähnlichkeitsmaß" stamp="toy">
      <div className="dot-product">
        <div className="dot-product__visuals">
          <svg
            className="dot-product__plot"
            viewBox="0 0 280 280"
            role="img"
            aria-label="Zwei Vektoren in der x-y-Ebene. Winkel und Längen lassen sich über die Regler einstellen."
          >
            <path className="dot-product__axis" d="M22 140 H258 m-4 -3 4 3 -4 3 M140 258 V22 m-3 4 3 -4 3 4" />
            <text x="262" y="144">x</text>
            <text x="136" y="16">y</text>
            {[-3, -2, -1, 1, 2, 3].map((tick) => {
              const position = CENTER + tick * SCALE;
              return <path className="dot-product__axis" key={tick} d={`M${position} 137 v6 M137 ${position} h6`} />;
            })}
            <AngleArc a={vectors.a} b={vectors.b} />
            {VECTOR_NAMES.map((name) => {
              const { angle, length } = vectors[name];
              const distance = length * SCALE;
              const head = Math.min(7, distance / 2);
              const tip = polarVector(angle, distance);
              return (
                <g key={name}>
                  <g transform={`translate(${CENTER} ${CENTER}) rotate(${-angle})`}>
                    <path className={`dot-product__shaft dot-product__shaft--${name}`} d={`M0 0 H${distance}`} />
                    {length === 0
                      ? <circle className="dot-product__zero" r={name === 'a' ? 4 : 7} />
                      : <path className="dot-product__head" d={`M${distance - head} ${-head * 0.65} L${distance} 0 l${-head} ${head * 0.65}`} />}
                  </g>
                  <text
                    className="dot-product__vector-name"
                    x={CENTER + tip.x + (name === 'a' ? 11 : -11)}
                    y={CENTER - tip.y + (name === 'a' ? -7 : 15)}
                    textAnchor={name === 'a' ? 'start' : 'end'}
                  >
                    {name}
                  </text>
                  <circle
                    className="dot-product__handle"
                    aria-hidden="true"
                    cx={CENTER + tip.x}
                    cy={CENTER - tip.y}
                    r="15"
                    onPointerDown={(event) => {
                      if (event.button === 0) event.currentTarget.setPointerCapture(event.pointerId);
                    }}
                    onPointerMove={(event) => dragVector(event, name)}
                  />
                </g>
              );
            })}
          </svg>
          <div className="dot-product__controls">
            {VECTOR_NAMES.map((name) => (
              <fieldset key={name}>
                <legend>Vektor <span className="mono">{name}</span></legend>
                <Slider
                  label={`Winkel ${name}`}
                  value={vectors[name].angle} min={0} max={360} step={1} ticks={4}
                  format={(angle) => `${angle}°`}
                  onChange={(angle) => setVector(name, { angle })}
                />
                <Slider
                  label={`Länge ${name}`}
                  value={vectors[name].length} min={0} max={MAX_LENGTH} step={0.01} ticks={6} format={format}
                  onChange={(length) => setVector(name, { length })}
                />
              </fieldset>
            ))}
          </div>
        </div>

        <dl className="dot-product__results">
          <div><dt aria-label="Skalarprodukt a mal b">a·b</dt><dd>{format(dotProduct(a, b))}</dd></div>
          <div><dt aria-label="Länge von a">|a|</dt><dd>{format(magnitude(a))}</dd></div>
          <div><dt aria-label="Länge von b">|b|</dt><dd>{format(magnitude(b))}</dd></div>
          <div><dt aria-label="Kosinus des Winkels">cos θ</dt><dd>{cosine === null ? 'nicht definiert' : format(cosine)}</dd></div>
        </dl>
        <p className="dot-product__hint">
          Ziehe die Pfeilspitzen oder stelle Winkel und Längen mit den Reglern ein.
          Bei festen Längen gilt: gleiche Richtung → großes Skalarprodukt.
          Attention nutzt dieses Prinzip, um Tokens zu gewichten.
        </p>
      </div>
    </Figure>
  );
}
