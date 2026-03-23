'use client';
import React from 'react';
import { apiIngest, apiMetrics } from '../lib/api';

const LABELS: Record<string, string> = {
  total_docs: 'Documents',
  total_chunks: 'Chunks',
  avg_retrieval_latency_ms: 'Avg Retrieval',
  avg_generation_latency_ms: 'Avg Generation',
  embedding_model: 'Embedding',
  llm_model: 'LLM',
};
const UNITS: Record<string, string> = {
  avg_retrieval_latency_ms: ' ms',
  avg_generation_latency_ms: ' ms',
};

export default function AdminPanel() {
  const [metrics, setMetrics] = React.useState<any>(null);
  const [busy, setBusy] = React.useState(false);

  const refresh = async () => {
    const m = await apiMetrics();
    setMetrics(m);
  };

  const ingest = async () => {
    setBusy(true);
    try { await apiIngest(); await refresh(); }
    finally { setBusy(false); }
  };

  React.useEffect(() => { refresh(); }, []);

  return (
    <div className="card">
      <h2 style={{ margin: '0 0 12px', fontSize: '0.95rem', fontWeight: 700 }}>Knowledge Base</h2>
      <div className="admin-actions">
        <button className="btn btn--primary" onClick={ingest} disabled={busy}>
          {busy ? '⏳ Indexing…' : '⬆️ Ingest sample docs'}
        </button>
        <button className="btn" onClick={refresh}>↻ Refresh</button>
      </div>
      {metrics && (
        <div className="metrics-grid">
          {Object.entries(LABELS).map(([key, label]) =>
            metrics[key] !== undefined ? (
              <div className="metric-chip" key={key}>
                <div className="metric-chip__label">{label}</div>
                <div className="metric-chip__value">
                  {typeof metrics[key] === 'number'
                    ? metrics[key].toLocaleString()
                    : String(metrics[key])}
                  {UNITS[key] ?? ''}
                </div>
              </div>
            ) : null
          )}
        </div>
      )}
    </div>
  );
}
