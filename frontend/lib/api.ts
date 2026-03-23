export const API_BASE = process.env.NEXT_PUBLIC_API_BASE || 'http://localhost:8000';

export type Citation = { title: string; section?: string };
export type Chunk = { title: string; section?: string; text: string };
type StreamPayload = { type?: string; content?: string; message?: string; citations?: Citation[]; chunks?: Chunk[]; query?: string; metrics?: any };

export async function apiAsk(query: string, k: number = 4) {
  const r = await fetch(`${API_BASE}/api/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, k })
  });
  if (!r.ok) throw new Error('Ask failed');
  return r.json();
}

export async function apiAskStream(
  query: string,
  k: number,
  handlers: {
    onMeta?: (meta: { citations: Citation[]; chunks: Chunk[]; query?: string }) => void;
    onToken?: (token: string) => void;
    onDone?: (payload?: any) => void;
    onError?: (message: string) => void;
  }
) {
  const r = await fetch(`${API_BASE}/api/ask/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, k }),
  });

  if (!r.ok || !r.body) {
    throw new Error('Stream ask failed');
  }

  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let streamBuffer = '';
  let currentEvent = 'message';
  let eventDataLines: string[] = [];

  const dispatch = (eventName: string, payload: StreamPayload) => {
    if (!payload || typeof payload !== 'object') return;
    const effectiveType = payload.type || eventName;
    if (effectiveType === 'meta') handlers.onMeta?.({
      citations: payload.citations || [],
      chunks: payload.chunks || [],
      query: payload.query,
    });
    if (effectiveType === 'token') handlers.onToken?.(payload.content || '');
    if (effectiveType === 'done') handlers.onDone?.(payload);
    if (effectiveType === 'error') handlers.onError?.(payload.message || 'Unknown stream error');
  };

  const handleDataPayload = (eventName: string, dataText: string) => {
    const trimmed = dataText.trim();
    if (!trimmed || trimmed === '[DONE]') return;

    try {
      dispatch(eventName, JSON.parse(trimmed));
      return;
    } catch {
      // Continue with tolerant recovery parsing below.
    }

    const s = trimmed;
    let depth = 0;
    let inString = false;
    let escaped = false;
    let start = -1;

    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      if (inString) {
        if (escaped) {
          escaped = false;
        } else if (ch === '\\') {
          escaped = true;
        } else if (ch === '"') {
          inString = false;
        }
        continue;
      }

      if (ch === '"') {
        inString = true;
        continue;
      }
      if (ch === '{') {
        if (depth === 0) start = i;
        depth += 1;
        continue;
      }
      if (ch === '}') {
        depth -= 1;
        if (depth === 0 && start >= 0) {
          const candidate = s.slice(start, i + 1);
          try {
            dispatch(eventName, JSON.parse(candidate));
          } catch {
            // Ignore malformed candidate.
          }
          start = -1;
        }
      }
    }
  };

  const flushEvent = () => {
    if (eventDataLines.length === 0) return;
    const dataText = eventDataLines.join('\n');
    eventDataLines = [];
    try {
      handleDataPayload(currentEvent, dataText);
    } catch {
      // Never throw from stream parser.
    }
    currentEvent = 'message';
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    streamBuffer += decoder.decode(value, { stream: true });

    const lines = streamBuffer.split(/\r?\n/);
    streamBuffer = lines.pop() || '';

    for (const line of lines) {
      if (line === '') {
        flushEvent();
        continue;
      }
      if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim() || 'message';
        continue;
      }
      if (line.startsWith('data:')) {
        eventDataLines.push(line.slice(5).trimStart());
      }
    }
  }

  if (streamBuffer) {
    const pending = streamBuffer;
    streamBuffer = '';
    if (pending.startsWith('event:')) {
      currentEvent = pending.slice(6).trim() || 'message';
    } else if (pending.startsWith('data:')) {
      eventDataLines.push(pending.slice(5).trimStart());
    }
  }
  flushEvent();
}

export async function apiIngest() {
  const r = await fetch(`${API_BASE}/api/ingest`, { method: 'POST' });
  if (!r.ok) throw new Error('Ingest failed');
  return r.json();
}

export async function apiMetrics() {
  const r = await fetch(`${API_BASE}/api/metrics`);
  if (!r.ok) throw new Error('Metrics failed');
  return r.json();
}
