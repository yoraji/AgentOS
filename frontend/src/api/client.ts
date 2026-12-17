import type { RunEvent } from '../types';

const TOKEN_KEY = 'agentos_control_center_token';
const authListeners = new Set<() => void>();

export class ApiError extends Error {
  status: number;
  code: string;
  requestId?: string;
  details?: unknown;

  constructor(status: number, code: string, message: string, requestId?: string, details?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
  }
}

export function bootstrapTokenFromHash(): string | null {
  if (typeof window === 'undefined') return null;
  const hash = window.location.hash.replace(/^#/, '');
  if (!hash) return null;
  const params = new URLSearchParams(hash);
  const token = params.get('token');
  if (token) {
    setToken(token);
    const cleanUrl = window.location.pathname + window.location.search;
    window.history.replaceState(null, '', cleanUrl || '/');
    return token;
  }
  return null;
}

export function getToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token: string): void {
  sessionStorage.setItem(TOKEN_KEY, token.trim());
  authListeners.forEach((fn) => fn());
}

export function clearToken(): void {
  sessionStorage.removeItem(TOKEN_KEY);
  authListeners.forEach((fn) => fn());
}

export function subscribeAuth(fn: () => void): () => void {
  authListeners.add(fn);
  return () => authListeners.delete(fn);
}

async function parseError(res: Response): Promise<ApiError> {
  let payload: any = null;
  try {
    payload = await res.json();
  } catch {
    payload = null;
  }
  const err = payload?.error;
  const message =
    err?.message ||
    (typeof payload?.detail === 'string' ? payload.detail : null) ||
    `Request failed with HTTP ${res.status}`;
  return new ApiError(res.status, err?.code || `http_${res.status}`, message, err?.request_id, err?.details);
}

export async function apiRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const token = getToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  if (init.body && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
  headers.set('Accept', 'application/json');

  let res: Response;
  try {
    res = await fetch(path, { ...init, headers });
  } catch (err) {
    throw new ApiError(0, 'network_error', 'Cannot reach the AgentOS API server. Check that the backend is running.');
  }
  if (!res.ok) {
    const error = await parseError(res);
    if (res.status === 401) {
      clearToken();
    }
    throw error;
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  get: <T>(path: string) => apiRequest<T>(path),
  post: <T>(path: string, body?: unknown) =>
    apiRequest<T>(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) }),
};

export async function fetchMediaBlob(url: string): Promise<Blob> {
  const headers = new Headers();
  const token = getToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const res = await fetch(url, { headers });
  if (!res.ok) throw await parseError(res);
  return res.blob();
}

export type StreamStatus = 'connecting' | 'connected' | 'reconnecting' | 'stopped';

export interface StreamOptions {
  afterSeq?: number;
  onEvent: (event: RunEvent) => void;
  onStatus?: (status: StreamStatus) => void;
  signal?: AbortSignal;
  maxRetries?: number;
}

function parseSseBlock(block: string): { id?: string; event?: string; data?: string } | null {
  let id: string | undefined;
  let event: string | undefined;
  const dataLines: string[] = [];
  for (const rawLine of block.split(/\r?\n/)) {
    if (!rawLine || rawLine.startsWith(':')) continue;
    const colon = rawLine.indexOf(':');
    const field = colon === -1 ? rawLine : rawLine.slice(0, colon);
    let value = colon === -1 ? '' : rawLine.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'id') id = value;
    else if (field === 'event') event = value;
    else if (field === 'data') dataLines.push(value);
  }
  if (!dataLines.length) return null;
  return { id, event, data: dataLines.join('\n') };
}

export async function streamRunEvents(runId: string, options: StreamOptions): Promise<void> {
  let lastSeq = options.afterSeq ?? 0;
  let attempt = 0;
  const maxRetries = options.maxRetries ?? Infinity;

  while (!options.signal?.aborted && attempt <= maxRetries) {
    options.onStatus?.(attempt === 0 ? 'connecting' : 'reconnecting');
    try {
      const headers = new Headers({ Accept: 'text/event-stream' });
      const token = getToken();
      if (token) headers.set('Authorization', `Bearer ${token}`);
      const res = await fetch(`/api/v1/runs/${encodeURIComponent(runId)}/stream?after_seq=${lastSeq}`, {
        headers,
        signal: options.signal,
      });
      if (!res.ok) throw await parseError(res);
      if (!res.body) throw new ApiError(0, 'stream_unsupported', 'Streaming is not supported by this browser.');
      options.onStatus?.('connected');
      attempt = 0;

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (!options.signal?.aborted) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let sep = buffer.indexOf('\n\n');
        while (sep !== -1) {
          const block = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          const parsed = parseSseBlock(block);
          if (parsed?.data) {
            try {
              const event = JSON.parse(parsed.data) as RunEvent;
              if (event.seq > lastSeq) {
                lastSeq = event.seq;
                options.onEvent(event);
              }
            } catch {
              // Ignore malformed event frames and keep the stream alive.
            }
          }
          sep = buffer.indexOf('\n\n');
        }
      }
    } catch (err) {
      if (options.signal?.aborted) break;
      if (err instanceof ApiError && (err.status === 401 || err.status === 404)) {
        options.onStatus?.('stopped');
        throw err;
      }
    }
    if (options.signal?.aborted) break;
    attempt += 1;
    if (attempt > maxRetries) break;
    options.onStatus?.('reconnecting');
    const delay = Math.min(15000, 1000 * 2 ** Math.min(attempt - 1, 4));
    await new Promise((resolve) => setTimeout(resolve, delay));
  }
  options.onStatus?.('stopped');
}
