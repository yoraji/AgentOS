import { useEffect, useRef, useState } from 'react';
import { api, streamRunEvents, type StreamStatus } from '../api/client';
import type { RunEvent } from '../types';

const TERMINAL = new Set(['run.completed', 'run.failed', 'run.cancelled']);
export type FeedMode = StreamStatus | 'polling' | 'finished';

/**
 * Persisted events first, then live Server-Sent Events. If the stream cannot be kept open, it falls back to polling
 * the persisted event log every 2 s. Stops once the run reaches a terminal event.
 */
export function useRunEvents(runId: string | null | undefined): { events: RunEvent[]; mode: FeedMode; finished: boolean } {
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [mode, setMode] = useState<FeedMode>('connecting');
  const [finished, setFinished] = useState(false);
  const lastSeq = useRef(0);

  useEffect(() => {
    if (!runId) return;
    setEvents([]);
    setFinished(false);
    lastSeq.current = 0;
    const controller = new AbortController();
    let pollTimer: number | undefined;
    let done = false;

    const accept = (batch: RunEvent[]) => {
      const fresh = batch.filter((e) => e.seq > lastSeq.current);
      if (!fresh.length) return;
      lastSeq.current = fresh[fresh.length - 1].seq;
      setEvents((prev) => [...prev, ...fresh]);
      if (fresh.some((e) => TERMINAL.has(e.event_type))) {
        done = true;
        setFinished(true);
        setMode('finished');
        controller.abort();
      }
    };

    const poll = async () => {
      if (done || controller.signal.aborted) return;
      setMode('polling');
      try {
        accept(await api.get<RunEvent[]>(`/api/v1/runs/${encodeURIComponent(runId)}/events?after_seq=${lastSeq.current}&limit=2000`));
      } catch {
        // Network errors keep the poll going; the next tick retries.
      }
      if (!done) pollTimer = window.setTimeout(poll, 2000);
    };

    (async () => {
      try {
        accept(await api.get<RunEvent[]>(`/api/v1/runs/${encodeURIComponent(runId)}/events?limit=2000`));
      } catch {
        // The stream or the poll below will report the problem.
      }
      if (done) return;
      try {
        await streamRunEvents(runId, {
          afterSeq: lastSeq.current,
          signal: controller.signal,
          maxRetries: 3,
          onStatus: (s) => !done && setMode(s),
          onEvent: (e) => accept([e]),
        });
      } catch {
        // Falls through to polling.
      }
      if (!done && !controller.signal.aborted) void poll();
    })();

    return () => {
      controller.abort();
      if (pollTimer) window.clearTimeout(pollTimer);
    };
  }, [runId]);

  return { events, mode, finished };
}
