import { useMemo, useRef, useState, type PointerEvent as RPointerEvent, type WheelEvent as RWheelEvent } from 'react';
import type { EvidenceGraphData, GraphNode, InvestigationDetail } from '../../types/research';
import { humanize } from '../../utils/format';

/**
 * Draws the run's own EvidenceGraph (sources, claims, limitations, context and their edges). Question nodes are added
 * from the questions of the run, linked only through each claim's recorded "answers"; no relationship is invented.
 */
type Kind = GraphNode['node_type'] | 'question';
interface VNode {
  id: string;
  kind: Kind;
  label: string;
  text: string;
  x: number;
  y: number;
  data?: GraphNode;
  status?: string;
}
interface VEdge {
  from: string;
  to: string;
  relation: string;
  evidence: string;
}

const COLUMN: Record<Kind, number> = { question: 0, claim: 1, source: 2, limitation: 3, context: 3, statement: 3 };
const COLORS: Record<string, string> = {
  question: '#c7b8ff', claim: '#36c98e', source: '#4f8cff', limitation: '#e5ab3e', context: '#9aa5b8', statement: '#7c6cf0',
};
const EDGE_COLORS: Record<string, string> = {
  reports: '#4f8cff', answers: '#c7b8ff', corroborates: '#36c98e', contradicts: '#ef5f6f', limits: '#e5ab3e', supports: '#36c98e', refutes: '#ef5f6f',
};
const RELATIONS = ['reports', 'answers', 'corroborates', 'contradicts', 'limits'];
const COL_W = 260;
const ROW_H = 74;
const NODE_W = 210;
const NODE_H = 52;

function short(text: string, n = 60) {
  return text.length > n ? `${text.slice(0, n - 1)}…` : text;
}

function build(graph: EvidenceGraphData, detail: InvestigationDetail) {
  const nodes: VNode[] = [];
  const cols: Record<number, number> = {};
  const place = (kind: Kind) => {
    const c = COLUMN[kind];
    const row = (cols[c] = (cols[c] ?? -1) + 1);
    return { x: 40 + c * COL_W, y: 40 + row * ROW_H };
  };
  nodes.push({ id: 'q:0', kind: 'question', label: 'Topic', text: detail.subject, status: 'topic', ...place('question') });
  for (const q of detail.questions) {
    nodes.push({ id: `q:${q.number}`, kind: 'question', label: `Q${q.number}`, text: q.text, status: q.status, ...place('question') });
  }
  const order: Kind[] = ['claim', 'source', 'limitation', 'context', 'statement'];
  for (const kind of order) {
    for (const n of Object.values(graph.nodes).filter((x) => x.node_type === kind)) {
      nodes.push({ id: n.id, kind, label: n.id, text: n.text, data: n, ...place(kind) });
    }
  }
  const edges: VEdge[] = [];
  const seen = new Set<string>();
  for (const e of graph.edges) {
    const key = ['corroborates', 'contradicts'].includes(e.relation) ? [e.source_id, e.target_id].sort().join('|') + e.relation : `${e.source_id}|${e.target_id}|${e.relation}`;
    if (seen.has(key)) continue; // Claim-to-claim edges are stored in both directions.
    seen.add(key);
    edges.push({ from: e.source_id, to: e.target_id, relation: e.relation, evidence: e.evidence });
  }
  const questionIds = new Set(nodes.filter((n) => n.kind === 'question').map((n) => n.id));
  for (const n of Object.values(graph.nodes)) {
    const answers: number[] | undefined = n.metadata?.answers;
    if (n.node_type !== 'claim' || !answers) continue;
    for (const q of answers) if (questionIds.has(`q:${q}`)) edges.push({ from: n.id, to: `q:${q}`, relation: 'answers', evidence: '' });
  }
  return { nodes, edges };
}

export function ResearchGraph({ detail, onOpenClaim }: { detail: InvestigationDetail; onOpenClaim?: (label: string) => void }) {
  const graph = detail.evidence_graph;
  const [visible, setVisible] = useState<Set<string>>(new Set(RELATIONS));
  const [sourceFilter, setSourceFilter] = useState('');
  const [selected, setSelected] = useState<string | null>(null);
  const [view, setView] = useState({ x: 0, y: 0, k: 1 });
  const drag = useRef<{ x: number; y: number; vx: number; vy: number } | null>(null);

  const built = useMemo(() => (graph ? build(graph, detail) : null), [graph, detail]);
  if (!graph || !built || !Object.keys(graph.nodes).length) {
    return (
      <div className="state-box">
        <div className="state-title">No evidence graph yet</div>
        <div className="state-message">The graph is saved when the investigation finishes and has extracted at least one claim.</div>
      </div>
    );
  }

  // A source filter keeps that source, its claims and limitations, and whatever those claims connect to.
  let keep: Set<string> | null = null;
  if (sourceFilter) {
    keep = new Set([sourceFilter]);
    for (const e of built.edges) if (e.from === sourceFilter) keep.add(e.to);
    for (const e of built.edges) if (keep.has(e.from) && e.relation !== 'reports') keep.add(e.to);
  }
  const shownEdges = built.edges.filter((e) => visible.has(e.relation) && (!keep || (keep.has(e.from) && keep.has(e.to))));
  const shownNodes = built.nodes.filter((n) => !keep || keep.has(n.id) || n.kind === 'question');
  const pos = new Map(built.nodes.map((n) => [n.id, n]));
  const height = Math.max(...built.nodes.map((n) => n.y)) + NODE_H + 40;
  const width = 40 + 4 * COL_W;
  const sel = selected ? pos.get(selected) : null;
  const selEdges = selected ? built.edges.filter((e) => e.from === selected || e.to === selected) : [];

  const onWheel = (e: RWheelEvent<SVGSVGElement>) => {
    const k = Math.min(3, Math.max(0.3, view.k * (e.deltaY < 0 ? 1.1 : 0.9)));
    setView((v) => ({ ...v, k }));
  };
  const onDown = (e: RPointerEvent<SVGSVGElement>) => {
    if ((e.target as Element).closest('[data-node]')) return;
    drag.current = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y };
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
  };
  const onMove = (e: RPointerEvent<SVGSVGElement>) => {
    if (!drag.current) return;
    const d = drag.current;
    setView((v) => ({ ...v, x: d.vx + (e.clientX - d.x), y: d.vy + (e.clientY - d.y) }));
  };
  const claimLabel = (n: VNode) => detail.claims.find((c) => c.claim === n.text)?.label;

  return (
    <div className="graph-wrap">
      <div className="graph-toolbar">
        <fieldset className="graph-filters">
          <legend className="sr-only">Relationship types</legend>
          {RELATIONS.map((r) => (
            <label key={r} className="check">
              <input type="checkbox" checked={visible.has(r)} onChange={() => setVisible((s) => { const n = new Set(s); n.has(r) ? n.delete(r) : n.add(r); return n; })} />
              <span className="swatch" style={{ background: EDGE_COLORS[r] }} />{humanize(r)}
            </label>
          ))}
        </fieldset>
        <label className="field-label" htmlFor="graph-source">Source</label>
        <select id="graph-source" className="input input-sm" value={sourceFilter} onChange={(e) => setSourceFilter(e.target.value)}>
          <option value="">All sources</option>
          {built.nodes.filter((n) => n.kind === 'source').map((n) => <option key={n.id} value={n.id}>{short(n.text, 70)}</option>)}
        </select>
        <div className="row" style={{ gap: 4 }}>
          <button type="button" className="btn btn-ghost btn-sm" aria-label="Zoom in" onClick={() => setView((v) => ({ ...v, k: Math.min(3, v.k * 1.2) }))}>+</button>
          <button type="button" className="btn btn-ghost btn-sm" aria-label="Zoom out" onClick={() => setView((v) => ({ ...v, k: Math.max(0.3, v.k / 1.2) }))}>−</button>
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => setView({ x: 0, y: 0, k: 1 })}>Reset</button>
        </div>
      </div>
      <div className="graph-body">
        <svg
          className="graph-svg"
          role="img"
          aria-label="Evidence graph: research questions, claims, sources and their relationships"
          viewBox={`0 0 ${width} ${Math.min(height, 900)}`}
          onWheel={onWheel}
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={() => { drag.current = null; }}
          onPointerLeave={() => { drag.current = null; }}
        >
          <g transform={`translate(${view.x} ${view.y}) scale(${view.k})`}>
            {['Questions', 'Claims', 'Sources', 'Limitations / context'].map((t, i) => (
              <text key={t} x={40 + i * COL_W} y={22} className="graph-col">{t}</text>
            ))}
            {shownEdges.map((e, i) => {
              const a = pos.get(e.from);
              const b = pos.get(e.to);
              if (!a || !b) return null;
              const left = a.x <= b.x ? a : b;
              const right = left === a ? b : a;
              const same = a.x === b.x;
              const x1 = same ? a.x + NODE_W : left.x + NODE_W;
              const x2 = same ? b.x + NODE_W : right.x;
              const path = same
                ? `M${x1},${a.y + NODE_H / 2} C${x1 + 60},${a.y + NODE_H / 2} ${x2 + 60},${b.y + NODE_H / 2} ${x2},${b.y + NODE_H / 2}`
                : `M${x1},${left.y + NODE_H / 2} C${x1 + 30},${left.y + NODE_H / 2} ${x2 - 30},${right.y + NODE_H / 2} ${x2},${right.y + NODE_H / 2}`;
              const hot = selected && (e.from === selected || e.to === selected);
              return (
                <path key={i} d={path} fill="none" stroke={EDGE_COLORS[e.relation] || '#68748a'} strokeWidth={hot ? 2.5 : 1.3}
                  strokeDasharray={e.relation === 'contradicts' ? '6 4' : undefined} opacity={selected && !hot ? 0.18 : 0.8} />
              );
            })}
            {shownNodes.map((n) => {
              const open = n.kind === 'question' && ['unanswered', 'insufficient_evidence'].includes(n.status || '');
              return (
                <g key={n.id} data-node transform={`translate(${n.x} ${n.y})`} role="button" tabIndex={0}
                  aria-label={`${humanize(n.kind)} ${n.label}: ${n.text}`}
                  onClick={() => setSelected(n.id === selected ? null : n.id)}
                  onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setSelected(n.id); } }}
                  className={`graph-node${selected === n.id ? ' selected' : ''}`}>
                  <rect width={NODE_W} height={NODE_H} rx={8} fill="#121722" stroke={open ? '#ef5f6f' : COLORS[n.kind]}
                    strokeDasharray={open ? '5 4' : undefined} strokeWidth={selected === n.id ? 2.5 : 1.4} />
                  <text x={10} y={18} className="graph-node-kind" fill={COLORS[n.kind]}>{n.kind === 'question' ? `${n.label}${n.status && n.status !== 'topic' ? ` · ${humanize(n.status)}` : ''}` : humanize(n.kind)}</text>
                  <text x={10} y={37} className="graph-node-text">{short(n.text, 34)}</text>
                </g>
              );
            })}
          </g>
        </svg>
        <aside className="graph-panel" aria-live="polite">
          {sel ? (
            <div className="stack" style={{ gap: 8 }}>
              <div className="field-label">{humanize(sel.kind)} · <span className="mono">{sel.label}</span></div>
              <div>{sel.text}</div>
              {sel.kind === 'claim' && sel.data?.metadata?.evidence && (
                <>
                  <div className="field-label">Supporting passage</div>
                  <blockquote className="passage">{sel.data.metadata.evidence}</blockquote>
                </>
              )}
              {sel.data?.source_url && <a href={sel.data.source_url} target="_blank" rel="noreferrer noopener" className="small">Original source</a>}
              {sel.kind === 'claim' && onOpenClaim && claimLabel(sel) && (
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => onOpenClaim(claimLabel(sel)!)}>Open in Evidence Explorer</button>
              )}
              <div className="field-label">Relationships ({selEdges.length})</div>
              <ul className="plain small">
                {selEdges.map((e, i) => {
                  const other = pos.get(e.from === sel.id ? e.to : e.from);
                  return <li key={i}><span style={{ color: EDGE_COLORS[e.relation] }}>{humanize(e.relation)}</span> {e.from === sel.id ? '→' : '←'} {other ? `${other.label}: ${short(other.text, 50)}` : ''}{e.evidence && e.relation !== 'reports' ? <div className="muted">{short(e.evidence, 160)}</div> : null}</li>;
                })}
              </ul>
            </div>
          ) : (
            <p className="muted small">Select a node to inspect it. Drag the background to pan; use the wheel or the buttons to zoom. Red dashed questions have no answering evidence.</p>
          )}
        </aside>
      </div>
    </div>
  );
}
