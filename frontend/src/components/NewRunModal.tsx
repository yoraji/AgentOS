import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { api, ApiError } from '../api/client';
import type { RunSummary, ScoutPick } from '../types';
import { Modal } from './Modal';
import { ScoutPanel } from './ScoutPanel';

export function NewRunModal({
  open,
  onClose,
  initialTask,
  initialPillar,
}: {
  open: boolean;
  onClose: () => void;
  /** Pre-fills the topic (e.g. a Content Scout pick); the person still reviews it and starts the run. */
  initialTask?: string;
  initialPillar?: string;
}) {
  const navigate = useNavigate();
  const [task, setTask] = useState('');
  const [discoverTopic, setDiscoverTopic] = useState(false);
  const [duration, setDuration] = useState<string>('');
  const [pillar, setPillar] = useState('');
  const [maxIterations, setMaxIterations] = useState(8);
  const [produceMedia, setProduceMedia] = useState(true);
  const [illustrateScenes, setIllustrateScenes] = useState(true);
  const [autoEvaluate, setAutoEvaluate] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open && initialTask) {
      setDiscoverTopic(false);
      setTask(initialTask);
      setPillar(initialPillar ?? '');
      setError(null);
    }
  }, [open, initialTask, initialPillar]);

  const applyPick = (pick: ScoutPick) => {
    setDiscoverTopic(false);
    setTask(pick.angle);
    setPillar(pick.pillar);
    setError(null);
  };

  const submit = async () => {
    if (!discoverTopic && task.trim().length < 5) {
      setError('Enter a topic or research task of at least 5 characters, or enable topic discovery.');
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const run = await api.post<RunSummary>('/api/v1/runs', {
        task: discoverTopic ? null : task.trim(),
        discover_topic: discoverTopic,
        target_duration_seconds: duration ? Number(duration) : null,
        pillar: pillar || null,
        max_react_iterations: maxIterations,
        produce_media: produceMedia,
        illustrate_scenes: produceMedia ? illustrateScenes : false,
        auto_evaluate: autoEvaluate,
      });
      onClose();
      navigate(`/runs/${encodeURIComponent(run.run_id)}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to start run');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Modal
      open={open}
      title="Start a new AgentOS run"
      description="Runs execute asynchronously in the background. You can inspect live ReAct activity and leave the page safely."
      onClose={submitting ? () => undefined : onClose}
      wide
    >
      <div className="stack" style={{ gap: 12 }}>
        {error && <div className="alert alert-danger">{error}</div>}
        <label className="checkbox-row">
          <input type="checkbox" checked={discoverTopic} onChange={(e) => setDiscoverTopic(e.target.checked)} />
          Autonomously discover and rank the next topic
        </label>
        <ScoutPanel
          onPick={applyPick}
          disabled={submitting}
          onOpenScout={() => {
            onClose();
            navigate('/scout');
          }}
        />
        <div className="field">
          <label className="field-label" htmlFor="run-task">Topic or research task</label>
          <textarea
            id="run-task"
            className="textarea"
            placeholder="e.g. Why do we procrastinate on things that matter?"
            value={task}
            disabled={discoverTopic}
            onChange={(e) => setTask(e.target.value)}
          />
        </div>
        <div className="grid grid-2" style={{ gap: 10 }}>
          <div className="field">
            <label className="field-label" htmlFor="run-pillar">Content pillar</label>
            <select id="run-pillar" className="select" value={pillar} onChange={(e) => setPillar(e.target.value)}>
              <option value="">Auto / inferred</option>
              <option value="psychology_discipline">Psychology & Discipline</option>
              <option value="ai_technology_future">AI, Technology & Future</option>
              <option value="science_discoveries">Science & Discoveries</option>
            </select>
          </div>
          <div className="field">
            <label className="field-label" htmlFor="run-duration">Target duration</label>
            <select id="run-duration" className="select" value={duration} onChange={(e) => setDuration(e.target.value)}>
              <option value="">Auto-recommended</option>
              <option value="20">20 seconds</option>
              <option value="30">30 seconds</option>
              <option value="45">45 seconds</option>
              <option value="60">60 seconds</option>
            </select>
          </div>
        </div>
        <div className="field">
          <label className="field-label" htmlFor="run-iterations">Max ReAct iterations (2–10)</label>
          <input
            id="run-iterations"
            className="input"
            type="number"
            min={2}
            max={10}
            value={maxIterations}
            onChange={(e) => setMaxIterations(Number(e.target.value))}
          />
        </div>
        <label className="checkbox-row">
          <input type="checkbox" checked={produceMedia} onChange={(e) => setProduceMedia(e.target.checked)} />
          Render media (poster, scenes, voiceover, MP4) after quality gate passes
        </label>
        {produceMedia && (
          <>
            <label className="checkbox-row">
              <input type="checkbox" checked={illustrateScenes} onChange={(e) => setIllustrateScenes(e.target.checked)} />
              Generate per-scene cinematic illustrations (slower on free tiers)
            </label>
            <label className="checkbox-row">
              <input type="checkbox" checked={autoEvaluate} onChange={(e) => setAutoEvaluate(e.target.checked)} />
              Run post-render 12-dimension EvaluationEngine automatically
            </label>
          </>
        )}
        <div className="alert alert-info">
          Publishing always remains manual. Completed videos enter the Human Approval queue.
        </div>
      </div>
      <div className="modal-actions">
        <button className="btn btn-ghost" onClick={onClose} disabled={submitting}>
          Cancel
        </button>
        <button className="btn btn-primary" onClick={submit} disabled={submitting}>
          {submitting ? 'Starting…' : 'Start run'}
        </button>
      </div>
    </Modal>
  );
}
