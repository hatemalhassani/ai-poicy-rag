'use client';
import React from 'react';
import { apiAskStream } from '../lib/api';

type Citation = { title: string; section?: string };
type Chunk = { title: string; section?: string; text: string };
type Message = {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  streaming?: boolean;
  citations?: Citation[];
  chunks?: Chunk[];
};

function escHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function applyInline(s: string, citations: Citation[]): string {
  // Highlight citation titles (s is already HTML-escaped)
  for (const c of citations) {
    const re = c.title.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    s = s.replace(new RegExp(re, 'gi'), '<cite>$&</cite>');
  }
  s = s.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/\*([^*]+?)\*/g, '<em>$1</em>');
  s = s.replace(/`([^`]+)`/g, '<code class="ic">$1</code>');
  return s;
}

function markdownToHtml(text: string, citations: Citation[] = []): string {
  const lines = text.split('\n');
  let html = '';
  let inCode = false;
  let codeLines: string[] = [];
  let inUL = false;
  let inOL = false;

  const closeList = () => {
    if (inUL) { html += '</ul>'; inUL = false; }
    if (inOL) { html += '</ol>'; inOL = false; }
  };

  for (const raw of lines) {
    if (raw.startsWith('```')) {
      if (inCode) {
        html += `<pre><code>${codeLines.join('\n')}</code></pre>`;
        codeLines = [];
        inCode = false;
      } else {
        closeList();
        inCode = true;
      }
      continue;
    }
    if (inCode) { codeLines.push(escHtml(raw)); continue; }

    if (raw.trim() === '') { closeList(); continue; }

    const h3 = raw.match(/^###\s+(.+)$/);
    const h2 = raw.match(/^##\s+(.+)$/);
    const h1 = raw.match(/^#\s+(.+)$/);
    const ul = raw.match(/^[-*]\s+(.+)$/);
    const ol = raw.match(/^\d+\.\s+(.+)$/);

    if (h3 || h2 || h1) {
      closeList();
      const [, content] = (h3 || h2 || h1)!;
      const tag = h1 ? 'h1' : h2 ? 'h2' : 'h3';
      html += `<${tag}>${applyInline(escHtml(content), citations)}</${tag}>`;
    } else if (ul) {
      if (inOL) { html += '</ol>'; inOL = false; }
      if (!inUL) { html += '<ul>'; inUL = true; }
      html += `<li>${applyInline(escHtml(ul[1]), citations)}</li>`;
    } else if (ol) {
      if (inUL) { html += '</ul>'; inUL = false; }
      if (!inOL) { html += '<ol>'; inOL = true; }
      html += `<li>${applyInline(escHtml(ol[1]), citations)}</li>`;
    } else {
      closeList();
      html += `<p>${applyInline(escHtml(raw), citations)}</p>`;
    }
  }

  closeList();
  if (inCode) html += `<pre><code>${codeLines.join('\n')}</code></pre>`;
  return html;
}

export default function Chat() {
  const [messages, setMessages] = React.useState<Message[]>([]);
  const [q, setQ] = React.useState('');
  const [loading, setLoading] = React.useState(false);
  const bottomRef = React.useRef<HTMLDivElement>(null);

  React.useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const send = async () => {
    if (!q.trim() || loading) return;
    const requestId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const userMsg: Message = { id: `${requestId}-user`, role: 'user', content: q };
    const assistantPlaceholder: Message = {
      id: `${requestId}-assistant`,
      role: 'assistant',
      content: '',
      streaming: true,
      citations: [],
      chunks: [],
    };
    setMessages(m => [...m, userMsg, assistantPlaceholder]);
    setLoading(true);
    const query = q;
    setQ('');

    const updateAssistant = (updater: (msg: Message) => Message) => {
      setMessages(prev => {
        const realIdx = prev.findIndex((m) => m.id === assistantPlaceholder.id);
        if (realIdx < 0) return prev;
        const next = [...prev];
        next[realIdx] = updater(next[realIdx]);
        return next;
      });
    };

    try {
      await apiAskStream(query, 4, {
        onMeta: (meta) => {
          updateAssistant(m => ({ ...m, citations: meta.citations || [], chunks: meta.chunks || [] }));
        },
        onToken: (token) => {
          updateAssistant(m => ({ ...m, content: (m.content || '') + token }));
        },
        onError: (message) => {
          updateAssistant(m => ({ ...m, content: `**Error:** ${message}`, streaming: false }));
        },
        onDone: () => {
          updateAssistant(m => ({ ...m, streaming: false }));
        },
      });
    } catch (e: any) {
      updateAssistant(m => ({ ...m, content: `**Error:** ${e.message}`, streaming: false }));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="chat-shell">
      <div className="chat-header">Chat</div>

      <div className="chat-messages">
        {messages.length === 0 && (
          <div className="chat-empty">Ask a question about our policies and products…</div>
        )}

        {messages.map((m) => (
          <div key={m.id} className={`chat-row chat-row--${m.role}`}>
            {m.role === 'user' ? (
              <div className="bubble bubble--user">{m.content}</div>
            ) : (
              <div className="bubble bubble--assistant">
                {m.streaming && !m.content ? (
                  <div className="bubble--typing">
                    <span className="dot" /><span className="dot" /><span className="dot" />
                  </div>
                ) : m.streaming ? (
                  <div className="prose" style={{ whiteSpace: 'pre-wrap' }}>{m.content}</div>
                ) : (
                  <div
                    className="prose"
                    dangerouslySetInnerHTML={{ __html: markdownToHtml(m.content, m.citations) }}
                  />
                )}
                {m.citations && m.citations.length > 0 && (
                  <div className="sources">
                    <div className="sources-label">Sources</div>
                    <div className="sources-list">
                      {m.citations.map((c, idx) => (
                        <div key={idx} className="source-card">
                          <span className="source-num">{idx + 1}</span>
                          <div className="source-info">
                            <span className="source-title">{c.title}</span>
                            {c.section && <span className="source-section">{c.section}</span>}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        ))}

        <div ref={bottomRef} />
      </div>

      <div className="chat-footer">
        <input
          className="chat-input"
          placeholder="Ask about policy or products…"
          value={q}
          onChange={e => setQ(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } }}
          disabled={loading}
        />
        <button className="send-btn" onClick={send} disabled={loading || !q.trim()}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <line x1="22" y1="2" x2="11" y2="13" />
            <polygon points="22 2 15 22 11 13 2 9 22 2" />
          </svg>
        </button>
      </div>
    </div>
  );
}
