import { useMemo, useState } from 'react';
import type { ResearchDetail } from '../types';
import { JsonViewer } from './JsonViewer';
import { StatusBadge } from './StatusBadge';
import { humanize } from '../utils/format';

type Graph = NonNullable<ResearchDetail['evidence_graph']>;
type GraphNode = Graph['nodes'][string];

const NODE_COLORS: Record<string, string> = {
  source: '#4f8cff',
  claim: '#36c98e',
  limitation: '#e5ab3e',
  statement: '#7c6cf0',
  context: '#9aa5b8',
};

const EDGE_COLORS: Record<string, string> = {
  reports: '#4f8cff',
  corroborates: '#36c98e',
  limits: '#e5ab3e',
  supports: '#36c98e',
  refutes: '#ef5f6f',
  contradicts: '#ef5f6f',
};

// Says on each claim whether a second, independent source reports the same.
const VERIFICATION_LABELS: Record<string, string> = {
  corroborated: ' · CONFIRMED',
  contested: ' · DISPUTED',
  single_source: ' · ONE SOURCE',
};

export function EvidenceGraphView({ graph }: { graph: Graph }) {
  const nodes = useMemo(() => Object.values(graph.nodes), [graph]);
  const [selected, setSelected] = useState<GraphNode | null>(null);

  const layout = useMemo(() => {
    const columns: Record<string, GraphNode[]> = { source: [], claim: [], limitation: [], statement: [] };
    nodes.forEach((n) => {
      (columns[n.node_type] || (columns[n.node_type] = [])).push(n);
    });
    const order = ['source', 'claim', 'limitation', 'statement'];
    const width = 860;
    const colWidth = width / order.length;
    const positions = new Map<string, { x: number; y: number }>();
    let maxRows = 1;
    order.forEach((type, colIdx) => {
      const list = columns[type] || [];
      maxRows = Math.max(maxRows, list.length);
      list.forEach((node, rowIdx) => {
        positions.set(node.id, {
          x: colIdx * colWidth + colWidth / 2,
          y: 50 + rowIdx * 86,
        });
      });
    });
    return { positions, width, height: Math.max(220, maxRows * 86 + 30) };
  }, [nodes]);

  if (!nodes.length) return <div className="muted">EvidenceGraph is empty.</div>;

  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="row" style={{ gap: 12, fontSize: 11.5 }}>
        {Object.entries(NODE_COLORS).map(([type, color]) => (
          <span key={type} className="row" style={{ gap: 5 }}>
            <span style={{ width: 10, height: 10, borderRadius: '50%', background: color, display: 'inline-block' }} />
            {humanize(type)}
          </span>
        ))}
      </div>
      <div style={{ overflowX: 'auto', border: '1px solid var(--border)', borderRadius: 8, background: 'var(--bg)' }}>
        <svg viewBox={`0 0 ${layout.width} ${layout.height}`} style={{ width: '100%', minWidth: 680, height: 'auto', display: 'block' }} role="img" aria-label="EvidenceGraph visualization">
          <defs>
            <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M 0 1 L 9 5 L 0 9 z" fill="#68748a" />
            </marker>
          </defs>
          {graph.edges.map((edge, idx) => {
            const s = layout.positions.get(edge.source_id);
            const t = layout.positions.get(edge.target_id);
            if (!s || !t) return null;
            const color = EDGE_COLORS[edge.relation] || '#68748a';
            return (
              <line
                key={`${edge.source_id}-${edge.target_id}-${idx}`}
                x1={s.x}
                y1={s.y}
                x2={t.x}
                y2={t.y}
                stroke={color}
                strokeOpacity={0.45}
                strokeWidth={Math.max(1, edge.score * 2.5)}
                strokeDasharray={edge.relation === 'refutes' || edge.relation === 'contradicts' ? '4 3' : undefined}
                markerEnd="url(#arrow)"
              >
                <title>{`${edge.relation} (${edge.score.toFixed(2)}): ${edge.evidence}`}</title>
              </line>
            );
          })}
          {nodes.map((node) => {
            const pos = layout.positions.get(node.id)!;
            const color = NODE_COLORS[node.node_type] || '#9aa5b8';
            const isSelected = selected?.id === node.id;
            return (
              <g
                key={node.id}
                transform={`translate(${pos.x}, ${pos.y})`}
                onClick={() => setSelected(node)}
                style={{ cursor: 'pointer' }}
                role="button"
                aria-label={`${node.node_type}: ${node.text.slice(0, 60)}`}
              >
                <rect
                  x={-92}
                  y={-28}
                  width={184}
                  height={56}
                  rx={7}
                  fill={isSelected ? 'var(--surface-3)' : 'var(--surface-1)'}
                  stroke={color}
                  strokeWidth={isSelected ? 2 : 1}
                />
                <text y={-10} textAnchor="middle" fill={color} fontSize={9.5} fontWeight={600}>
                  {node.node_type.toUpperCase()}{VERIFICATION_LABELS[String(node.metadata?.verification)] ?? ''}
                </text>
                <text y={7} textAnchor="middle" fill="#e9edf5" fontSize={9.5}>
                  {truncate(node.text, 34)}
                </text>
                <text y={20} textAnchor="middle" fill="#9aa5b8" fontSize={8.5}>
                  {truncate(node.text.slice(34), 34)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
      {selected ? (
        <div className="list-item">
          <div className="row-between">
            <span className="badge" style={{ color: NODE_COLORS[selected.node_type], background: 'var(--surface-2)' }}>{humanize(selected.node_type)}</span>
            <button className="btn btn-sm btn-ghost" onClick={() => setSelected(null)}>Close</button>
          </div>
          <p style={{ margin: '8px 0' }}>{selected.text}</p>
          {selected.source_url && (
            <a href={selected.source_url} target="_blank" rel="noreferrer" style={{ color: 'var(--info)', fontSize: 12 }}>
              {selected.source_url}
            </a>
          )}
          <div style={{ marginTop: 8 }}><JsonViewer value={selected.metadata} /></div>
        </div>
      ) : (
        <div className="muted" style={{ fontSize: 12 }}>Click any node to inspect its verbatim text, source URL, and metadata.</div>
      )}
    </div>
  );
}

function truncate(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}
