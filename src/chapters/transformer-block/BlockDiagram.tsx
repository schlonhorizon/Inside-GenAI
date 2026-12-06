import { useEffect, useId, useRef, useState } from 'react';
import { useInView } from 'motion/react';
import { Figure } from '../../components/primitives';
import { formatFact, getFact } from '../../content/facts';
import { INSTRUCT_MODEL } from '../../engine/real';
import { useActiveRealModel } from '../../state/model';
import { useReducedMotionPref } from '../../state/settings';
import './BlockDiagram.css';

const NODES = [
  { id: 'attn-norm', label: 'Norm', name: 'Norm vor Attention', x: 42, y: 58, w: 70 },
  { id: 'attn', label: 'Attention', name: 'Attention', x: 133, y: 58, w: 101 },
  { id: 'attn-add', label: '+', name: 'Attention zum Residual Stream addieren', x: 246, y: 127, w: 34 },
  { id: 'mlp-norm', label: 'Norm', name: 'Norm vor dem MLP', x: 294, y: 58, w: 70 },
  { id: 'mlp', label: 'MLP', name: 'MLP', x: 385, y: 58, w: 66 },
  { id: 'mlp-add', label: '+', name: 'MLP zum Residual Stream addieren', x: 458, y: 127, w: 34 },
] as const;

type NodeId = (typeof NODES)[number]['id'];

export function BlockDiagram() {
  const real = useActiveRealModel();
  const model = real ? (real.edition.model === INSTRUCT_MODEL ? 'smollm2-instruct' : 'smollm2') : 'toy';
  const fact = (key: string, fallback: string) => formatFact(getFact(model, key) ?? fallback);
  const shape = `[T × ${fact('d_model', 'd_model')}]`;
  const details: Record<NodeId, string> = {
    'attn-norm': `Eingabe und Ausgabe ${shape}`,
    attn: `Ausgabe ${shape} · ${fact('heads', 'H')} Query-Heads mit je ${fact('head_dim', 'd_head')} Kanälen`,
    'attn-add': `${shape} + ${shape} → ${shape}`,
    'mlp-norm': `Eingabe und Ausgabe ${shape}`,
    mlp: `${shape} → [T × ${fact('d_ff', 'd_ff')}] → ${shape}`,
    'mlp-add': `${shape} + ${shape} → ${shape}`,
  };
  const id = useId();
  const diagram = useRef<SVGSVGElement>(null);
  const pulse = useRef<SVGAnimationElement>(null);
  const pulseFade = useRef<SVGAnimationElement>(null);
  const inView = useInView(diagram, { once: true, amount: 0.6 });
  const reduced = useReducedMotionPref();
  const [replay, setReplay] = useState(0);
  const [hovered, setHovered] = useState<NodeId | null>(null);
  const [focused, setFocused] = useState<NodeId | null>(null);
  const [selected, setSelected] = useState<NodeId | null>(null);
  const active = NODES.find((node) => node.id === (hovered ?? focused ?? selected));

  useEffect(() => {
    if (!inView || reduced) return;
    pulse.current?.beginElement();
    pulseFade.current?.beginElement();
  }, [inView, reduced, replay]);

  return (
    <Figure
      num="6.1"
      caption={<>Schaltplan des Transformer-Blocks · {real?.label ?? 'Spielzeugmodell'}</>}
      stamp="illustrative"
    >
      <div className="block-diagram">
        <svg ref={diagram} viewBox="0 0 520 175" role="group" aria-labelledby={`${id}-title ${id}-description`}>
          <title id={`${id}-title`}>Datenfluss im Transformer-Block</title>
          <desc id={`${id}-description`}>
            Der Residual Stream läuft durch den Block. Zuerst wird der Attention-Zweig addiert. Das Ergebnis
            geht in den MLP-Zweig, dessen Ausgabe wieder zum Residual Stream addiert wird.
          </desc>
          <defs>
            <marker id={`${id}-arrow`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto" markerUnits="userSpaceOnUse">
              <path className="block-diagram__line" d="M1 1 L7 4 L1 7" />
            </marker>
          </defs>
          <text x="12" y="24" className="block-diagram__annotation">× {fact('layers', 'N')} Layer</text>
          <path className="block-diagram__line block-diagram__stream" d="M12 144 H510" markerEnd={`url(#${id}-arrow)`} />
          <text x="12" y="167" className="block-diagram__annotation">Residual Stream</text>
          <g className="block-diagram__line" markerEnd={`url(#${id}-arrow)`}>
            <path d="M24 144 V78 H42" />
            <path d="M112 78 H133" />
            <path d="M234 78 H263 V127" />
            <path d="M282 144 V78 H294" />
            <path d="M364 78 H385" />
            <path d="M451 78 H475 V127" />
          </g>
          <circle className="block-diagram__junction" cx="24" cy="144" r="3" />
          <circle className="block-diagram__junction" cx="282" cy="144" r="3" />

          {NODES.map((node) => {
            const toggle = () => setSelected((value) => value === node.id ? null : node.id);
            return (
              <g
                key={node.id}
                className="block-diagram__node"
                role="button"
                tabIndex={0}
                aria-label={`${node.name}. ${details[node.id]}`}
                aria-pressed={selected === node.id}
                data-active={active?.id === node.id}
                onPointerEnter={() => setHovered(node.id)}
                onPointerLeave={() => setHovered(null)}
                onFocus={() => setFocused(node.id)}
                onBlur={() => setFocused(null)}
                onClick={toggle}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    if (!event.repeat) toggle();
                  }
                }}
              >
                {node.label === '+'
                  ? <circle cx={node.x + node.w / 2} cy={144} r={node.w / 2} />
                  : <rect x={node.x} y={node.y} width={node.w} height="40" rx="6" />}
                <text x={node.x + node.w / 2} y={node.label === '+' ? 144 : 78}>{node.label}</text>
              </g>
            );
          })}
          {active && (
            <path
              className="block-diagram__dimension"
              d={`M${active.x} ${active.y - 7} v-10 m0 5 h${active.w} m0 5 v-10`}
            />
          )}
          {!reduced && inView && (
            <circle key={replay} className="block-diagram__pulse" r="5" opacity="0" aria-hidden="true">
              <animateMotion ref={pulse} begin="indefinite" dur="4.2s" path="M12 144 H24 V78 H263 V144 H282 V78 H475 V144 H510" />
              <animate ref={pulseFade} attributeName="opacity" begin="indefinite" dur="4.2s" values="0;1;1;0" keyTimes="0;.04;.96;1" />
            </circle>
          )}
        </svg>
        <div className="block-diagram__measure">
          <span className="meta">{active?.name ?? 'Residual Stream'}</span>
          <span className="mono">{active ? details[active.id] : shape}</span>
          <span className="small muted">T = Anzahl der Tokens</span>
        </div>
        {!reduced && (
          <button type="button" className="btn btn--small" onClick={() => setReplay((run) => run + 1)}>
            Datenfluss abspielen
          </button>
        )}
      </div>
    </Figure>
  );
}
