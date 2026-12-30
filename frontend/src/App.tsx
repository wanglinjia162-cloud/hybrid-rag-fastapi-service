import React, { useEffect, useState } from "react";

interface SearchHit {
  rank?: number;
  chunk_id: string;
  source: string;
  section: string;
  score: number;
  text: string;
}

interface ServiceStats {
  documents: number;
  chunks: number;
  total_queries: number;
  mean_search_ms: number;
  cache: { backend: string; hits: number; misses: number; hit_rate: number };
}

export default function App() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<"hybrid_rrf" | "bm25" | "vector">("hybrid_rrf");
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [summary, setSummary] = useState("");
  const [stats, setStats] = useState<ServiceStats | null>(null);

  const fetchStats = async () => {
    const res = await fetch("/stats");
    if (res.ok) setStats(await res.json());
  };

  useEffect(() => {
    fetchStats();
  }, []);

  const handleStreamSearch = async () => {
    if (!query.trim()) return;
    setHits([]);
    setSummary("Streaming results via SSE...");
    const resp = await fetch("/search/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, mode, top_k: 5 }),
    });
    const reader = resp.body?.getReader();
    if (!reader) return;
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";
      for (const blk of blocks) {
        const ev = blk.match(/^event:\s*(.+)$/m)?.[1]?.trim();
        const data = blk.match(/^data:\s*(.+)$/m)?.[1];
        if (!ev || !data) continue;
        const parsed = JSON.parse(data);
        if (ev === "hit") setHits((prev) => [...prev, parsed]);
        if (ev === "done") setSummary(parsed.summary);
      }
    }
    fetchStats();
  };

  return (
    <main style={{ maxWidth: 960, margin: "0 auto", padding: 20 }}>
      <h1>Bilingual Hybrid RAG (React + TypeScript + FastAPI SSE)</h1>
      {stats && (
        <p>
          Docs: {stats.documents} | Chunks: {stats.chunks} | Cache Hit Rate:{" "}
          {(stats.cache.hit_rate * 100).toFixed(1)}% | Mean Latency: {stats.mean_search_ms} ms
        </p>
      )}
      <div style={{ display: "flex", gap: 8 }}>
        <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Query engineering docs..." />
        <select value={mode} onChange={(e) => setMode(e.target.value as any)}>
          <option value="hybrid_rrf">Hybrid RRF</option>
          <option value="bm25">BM25</option>
          <option value="vector">TF-IDF Vector</option>
        </select>
        <button onClick={handleStreamSearch}>Stream Search</button>
      </div>
      {summary && <p>{summary}</p>}
      {hits.map((h) => (
        <article key={h.chunk_id} style={{ border: "1px solid #cbd5e1", padding: 12, marginTop: 10 }}>
          <strong>
            {h.source} / {h.section} (score={h.score})
          </strong>
          <pre style={{ whiteSpace: "pre-wrap" }}>{h.text}</pre>
        </article>
      ))}
    </main>
  );
}
