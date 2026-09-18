import { useEffect, useMemo, useRef, useState } from 'react';
import ForceGraph2D, { type NodeObject, type LinkObject } from 'react-force-graph-2d';
import type { GraphData, Prediction } from '../api/types';

interface GraphViewProps {
  graph: GraphData;
  predictions: Prediction[] | null;
}

interface RenderNode extends NodeObject {
  id: string;
  label: string;
  nodeType: string;
  score: number | null;
}

// White -> yellow -> orange -> red, the same relevance-heatmap language
// Phase 12's pyvis map already established (see README.md's Phase 12
// section) - not a new color convention invented independently, so a
// screenshot of this page reads consistently with the existing pyvis
// output someone may already be familiar with.
const HEATMAP_STOPS: Array<[number, [number, number, number]]> = [
  [0, [255, 255, 255]], // white  - no/low relevance
  [1 / 3, [255, 235, 130]], // yellow
  [2 / 3, [255, 160, 60]], // orange
  [1, [220, 40, 40]], // red - highest relevance
];

function heatmapColor(t: number): string {
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < HEATMAP_STOPS.length - 1; i++) {
    const [t0, c0] = HEATMAP_STOPS[i];
    const [t1, c1] = HEATMAP_STOPS[i + 1];
    if (clamped >= t0 && clamped <= t1) {
      const localT = (clamped - t0) / (t1 - t0);
      const r = Math.round(c0[0] + (c1[0] - c0[0]) * localT);
      const g = Math.round(c0[1] + (c1[1] - c0[1]) * localT);
      const b = Math.round(c0[2] + (c1[2] - c0[2]) * localT);
      return `rgb(${r}, ${g}, ${b})`;
    }
  }
  return 'rgb(200, 200, 200)';
}

const NODE_TYPE_BORDER: Record<string, string> = {
  module: '#4a6fa5',
  class: '#7a4fa5',
  function: '#2f8f5b',
  external: '#999999',
};

/**
 * Renders GraphData (verbatim nodes.json/edges.json, see api/types.ts) as
 * a force-directed graph, recoloring nodes by relevance score in place
 * when `predictions` changes - no reload, no re-layout from scratch,
 * which is the actual point of doing this client-side instead of
 * embedding Phase 12's static pyvis HTML (see README's Phase 15 Sub-phase
 * 4 section for the full "(a) vs (b)" writeup this resolves).
 *
 * Edges whose source/target aren't in `graph.nodes` (unresolved calls/
 * imports - see src/parsing/ast_parser.py's "unresolved:" prefix
 * convention) are dropped before rendering, same as any consumer of this
 * JSON that only wants to draw known-to-known edges.
 */
export function GraphView({ graph, predictions }: GraphViewProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 800, height: 520 });

  // ForceGraph2D renders to a <canvas> sized by explicit width/height
  // props - it does not auto-fill its parent element the way a normal
  // block element would, so without this the canvas would either be the
  // library's own default size or clipped by .graph-view's CSS
  // overflow:hidden. A ResizeObserver keeps it matched to the actual
  // rendered container size, including on window resize.
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) {
        setSize({ width: entry.contentRect.width, height: entry.contentRect.height });
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const scoreByNodeId = useMemo(() => {
    if (!predictions) return null;
    return new Map(predictions.map((p) => [p.node_id, p.score]));
  }, [predictions]);

  const { minScore, maxScore } = useMemo(() => {
    if (!predictions || predictions.length === 0) return { minScore: 0, maxScore: 1 };
    const scores = predictions.map((p) => p.score);
    return { minScore: Math.min(...scores), maxScore: Math.max(...scores) };
  }, [predictions]);

  const forceGraphData = useMemo(() => {
    const nodeIds = new Set(graph.nodes.map((n) => n.id));
    const nodes: RenderNode[] = graph.nodes.map((n) => ({
      id: n.id,
      label: n.name,
      nodeType: n.type,
      score: scoreByNodeId?.get(n.id) ?? null,
    }));
    const links: LinkObject[] = graph.edges
      .filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target))
      .map((e) => ({ source: e.source, target: e.target, relation: e.relation }));
    return { nodes, links };
  }, [graph, scoreByNodeId]);

  const scoreRange = Math.max(maxScore - minScore, 1e-9); // avoid div-by-zero when every score is equal

  return (
    <div ref={containerRef} className="graph-view">
      <ForceGraph2D
        width={size.width}
        height={size.height}
        graphData={forceGraphData}
        nodeLabel={(node) => {
          const n = node as RenderNode;
          const scoreText = n.score === null ? '' : ` — score ${n.score.toFixed(4)}`;
          return `${n.id} (${n.nodeType})${scoreText}`;
        }}
        nodeColor={(node) => {
          const n = node as RenderNode;
          if (n.score === null) return '#dddddd'; // no prediction loaded yet - neutral gray, not part of the heatmap
          return heatmapColor((n.score - minScore) / scoreRange);
        }}
        nodeVal={(node) => {
          const n = node as RenderNode;
          // Slightly larger nodes for higher-relevance results, on top of
          // color - redundant encoding is deliberate (color alone isn't
          // reliably distinguishable for every viewer).
          if (n.score === null) return 2;
          return 2 + 4 * ((n.score - minScore) / scoreRange);
        }}
        linkColor={() => 'rgba(120, 120, 120, 0.35)'}
        linkDirectionalArrowLength={3}
        linkDirectionalArrowRelPos={1}
        nodeCanvasObjectMode={() => 'after'}
        nodeCanvasObject={(node, ctx, globalScale) => {
          const n = node as RenderNode;
          if (globalScale < 1.5) return; // avoid unreadable label clutter when zoomed out
          const label = n.label;
          const fontSize = 3;
          ctx.font = `${fontSize}px sans-serif`;
          ctx.fillStyle = NODE_TYPE_BORDER[n.nodeType] ?? '#333333';
          ctx.fillText(label, (n.x ?? 0) + 5, (n.y ?? 0) + 2);
        }}
      />
    </div>
  );
}
