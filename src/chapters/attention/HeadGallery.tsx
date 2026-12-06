import { memo, useMemo, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { create } from 'zustand';
import { ModelFigure } from '../shared/model';
import './HeadGallery.css';

type AttentionRows = readonly Float32Array[];

// Kapitel 5 bindet Viewer und Galerie als Geschwister ein. Der Viewer liefert
// den Inhalt für den Galerierahmen aus derselben Rechnung und Auswahl.
const useGalleryOutlet = create<{ element: HTMLDivElement | null }>(() => ({ element: null }));
const registerOutlet = (element: HTMLDivElement | null) => useGalleryOutlet.setState({ element });

export function HeadGalleryPortal({ children }: { children: ReactNode }) {
  const element = useGalleryOutlet((state) => state.element);
  return element && createPortal(children, element);
}

export function HeadGallery() {
  return (
    <ModelFigure num="5.3" caption={({ label }) => `Attention-Muster desselben Layers · ${label}`}>
      <div className="head-gallery">
        <h3>Head-Galerie</h3>
        <div ref={registerOutlet} />
      </div>
    </ModelFigure>
  );
}

export const AttentionHeatmap = memo(function AttentionHeatmap({
  rows,
  selectedRow,
}: {
  rows: AttentionRows;
  selectedRow?: number;
}) {
  const paths = useMemo(() => {
    // Ein Pfad je Farbstufe hält auch die Galerie für lange Prompts klein.
    const levels = ['', '', '', '', ''];
    rows.forEach((row, query) => {
      for (let key = 0; key <= query; key++) {
        const level = Math.min(levels.length - 1, Math.floor(row[key] * levels.length));
        levels[level] += `M${key} ${query}h.92v.92h-.92Z`;
      }
    });
    return levels;
  }, [rows]);

  return (
    <svg className="attention-heatmap" viewBox={`0 0 ${rows.length} ${rows.length}`} aria-hidden="true">
      {paths.map((path, level) => path && <path key={level} data-level={level} d={path} />)}
      {selectedRow !== undefined && (
        <rect className="attention-heatmap__selection" x="0.04" y={selectedRow + 0.04} width={rows.length - 0.16} height="0.84" />
      )}
    </svg>
  );
});

export function HeadGalleryGrid({
  layer,
  selectedHead,
  heads,
  onSelect,
}: {
  layer: number;
  selectedHead: number;
  heads: readonly AttentionRows[];
  onSelect: (head: number) => void;
}) {
  return (
    <>
      <p className="small muted">Layer {layer + 1} · Wähle einen Head, um ihn im Viewer zu öffnen.</p>
      <div className="head-gallery__grid">
        {heads.map((rows, head) => (
          <button
            key={head}
            type="button"
            className="head-gallery__head"
            aria-pressed={head === selectedHead}
            onClick={() => onSelect(head)}
          >
            <span className="mono">Head {head + 1}</span>
            <AttentionHeatmap rows={rows} />
          </button>
        ))}
      </div>
    </>
  );
}
