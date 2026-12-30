"""FastAPI + SQLite + TTL/Redis Cache + SSE + Prometheus REST Service for Bilingual Hybrid RAG."""

from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag_engine import Chunk, HybridRAGIndex, strip_frontmatter


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "rag_store.db"
FRONTEND_HTML_PATH = BASE_DIR / "frontend" / "index.html"


class DocumentIn(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=120)
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=15)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: Literal["bm25", "vector", "hybrid_rrf"] = "hybrid_rrf"
    top_k: int = Field(default=5, ge=1, le=20)


class SearchHit(BaseModel):
    chunk_id: str
    source: str
    section: str
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    mode: str
    latency_ms: float
    total_chunks: int
    cache_hit: bool = False
    hits: list[SearchHit]


class TTLCache:
    """Thread-safe LRU TTL cache with optional Redis backend via REDIS_URL."""

    def __init__(self, maxsize: int = 256, ttl_s: float = 120.0, redis_url: str | None = None) -> None:
        self.maxsize = maxsize
        self.ttl_s = ttl_s
        self._lock = threading.RLock()
        self._store: collections.OrderedDict[str, tuple[float, dict[str, Any]]] = collections.OrderedDict()
        self.hits = 0
        self.misses = 0
        self.backend = "memory_lru_ttl"
        self._redis = None
        url = redis_url if redis_url is not None else os.environ.get("REDIS_URL", "").strip()
        if url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=0.5)
                client.ping()
                self._redis = client
                self.backend = "redis"
            except Exception:
                self._redis = None
                self.backend = "memory_lru_ttl"

    @staticmethod
    def make_key(query: str, mode: str, top_k: int, version: int) -> str:
        raw = f"v{version}|{mode}|{top_k}|{query.strip()}".encode("utf-8")
        return "rag:q:" + hashlib.sha256(raw).hexdigest()[:24]

    def get(self, key: str) -> dict[str, Any] | None:
        if self._redis is not None:
            try:
                val = self._redis.get(key)
                if val is not None:
                    with self._lock:
                        self.hits += 1
                    return json.loads(val)
                with self._lock:
                    self.misses += 1
                return None
            except Exception:
                pass
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            exp, payload = entry
            if now > exp:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return payload

    def set(self, key: str, payload: dict[str, Any]) -> None:
        if self._redis is not None:
            try:
                self._redis.setex(key, int(max(1, self.ttl_s)), json.dumps(payload, ensure_ascii=False))
                return
            except Exception:
                pass
        exp = time.monotonic() + self.ttl_s
        with self._lock:
            self._store[key] = (exp, payload)
            self._store.move_to_end(key)
            while len(self._store) > self.maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        if self._redis is not None:
            try:
                for k in self._redis.scan_iter("rag:q:*"):
                    self._redis.delete(k)
            except Exception:
                pass
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            ratio = round(self.hits / total, 4) if total > 0 else 0.0
            return {
                "backend": self.backend,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": ratio,
                "entries": len(self._store),
            }


def _chunk_markdown_doc(doc_id: str, title: str, content: str, max_chars: int = 380) -> list[Chunk]:
    """Heading-aware Markdown chunker for SQLite-stored documents with unique doc_id scope."""
    body = strip_frontmatter(content)
    current_section = title
    buf: list[str] = []
    sec_idx = 0
    chunks: list[Chunk] = []

    def flush() -> None:
        nonlocal sec_idx
        text = "\n".join(buf).strip()
        buf.clear()
        if len(text) < 15:
            return
        if len(text) <= max_chars:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#s{sec_idx}",
                    source=doc_id,
                    section=current_section,
                    text=f"[{current_section}]\n{text}",
                )
            )
            sec_idx += 1
        else:
            sub: list[str] = []
            cur_len = 0
            for line in text.splitlines():
                if cur_len + len(line) > max_chars and sub:
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc_id}#s{sec_idx}",
                            source=doc_id,
                            section=current_section,
                            text=f"[{current_section}]\n" + "\n".join(sub),
                        )
                    )
                    sec_idx += 1
                    sub = [line]
                    cur_len = len(line)
                else:
                    sub.append(line)
                    cur_len += len(line) + 1
            if sub:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}#s{sec_idx}",
                        source=doc_id,
                        section=current_section,
                        text=f"[{current_section}]\n" + "\n".join(sub),
                    )
                )
                sec_idx += 1

    for line in body.splitlines():
        if line.startswith("#"):
            flush()
            current_section = line.lstrip("#").strip() or title
        else:
            buf.append(line)
    flush()
    return chunks


class SQLiteRAGStore:
    """Thread-safe SQLite document + query telemetry store backed by HybridRAGIndex and TTL/Redis cache."""

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        cache_enabled: bool = True,
        cache_ttl_s: float = 120.0,
        redis_url: str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self.cache_enabled = cache_enabled
        self.cache = TTLCache(maxsize=256, ttl_s=cache_ttl_s, redis_url=redis_url)
        self._index_version = 1
        self._init_db()
        self.index = self._rebuild_index()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    hit_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _rebuild_index(self) -> HybridRAGIndex:
        with self._connect() as conn:
            rows = conn.execute("SELECT doc_id, title, content FROM documents ORDER BY doc_id").fetchall()
        all_chunks: list[Chunk] = []
        for row in rows:
            all_chunks.extend(_chunk_markdown_doc(row["doc_id"], row["title"], row["content"]))
        return HybridRAGIndex(all_chunks)

    def _invalidate_cache(self) -> None:
        self._index_version += 1
        self.cache.clear()

    def upsert_document(self, doc: DocumentIn) -> dict:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO documents (doc_id, title, content, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        title = excluded.title,
                        content = excluded.content,
                        updated_at = excluded.updated_at
                    """,
                    (doc.doc_id, doc.title, doc.content, now),
                )
                conn.commit()
            self.index = self._rebuild_index()
            self._invalidate_cache()
            return {"doc_id": doc.doc_id, "total_chunks": len(self.index.chunks), "updated_at": now}

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                conn.commit()
                deleted = cur.rowcount > 0
            if deleted:
                self.index = self._rebuild_index()
                self._invalidate_cache()
            return deleted

    def list_documents(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, title, length(content) AS chars, updated_at FROM documents ORDER BY doc_id"
            ).fetchall()
        return [dict(r) for r in rows]

    def search(self, req: SearchRequest) -> SearchResponse:
        t0 = time.perf_counter()
        with self._lock:
            idx = self.index
            version = self._index_version
        cache_key = TTLCache.make_key(req.query, req.mode, req.top_k, version)
        if self.cache_enabled:
            cached = self.cache.get(cache_key)
            if cached is not None:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                hits = [SearchHit(**h) for h in cached["hits"]]
                self._record_query(req, latency_ms, len(hits))
                return SearchResponse(
                    query=req.query,
                    mode=req.mode,
                    latency_ms=latency_ms,
                    total_chunks=cached["total_chunks"],
                    cache_hit=True,
                    hits=hits,
                )

        if req.mode == "bm25":
            raw_hits, _ = idx.search_bm25(req.query, top_k=req.top_k)
        elif req.mode == "vector":
            raw_hits, _ = idx.search_vector(req.query, top_k=req.top_k)
        else:
            raw_hits, _ = idx.search_hybrid_rrf(req.query, top_k=req.top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        hits = [
            SearchHit(
                chunk_id=c.chunk_id,
                source=c.source,
                section=c.section,
                score=round(score, 6),
                text=c.text,
            )
            for c, score in raw_hits
        ]
        if self.cache_enabled:
            self.cache.set(
                cache_key,
                {
                    "total_chunks": len(idx.chunks),
                    "hits": [h.model_dump() for h in hits],
                },
            )
        self._record_query(req, latency_ms, len(hits))
        return SearchResponse(
            query=req.query,
            mode=req.mode,
            latency_ms=latency_ms,
            total_chunks=len(idx.chunks),
            cache_hit=False,
            hits=hits,
        )

    def _record_query(self, req: SearchRequest, latency_ms: float, hit_count: int) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO query_logs (query, mode, top_k, latency_ms, hit_count, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (req.query, req.mode, req.top_k, latency_ms, hit_count, now),
                )
                conn.commit()

    def stats(self) -> dict:
        with self._connect() as conn:
            doc_cnt = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            q_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(AVG(latency_ms), 0.0) AS avg_ms FROM query_logs"
            ).fetchone()
        return {
            "documents": int(doc_cnt),
            "chunks": len(self.index.chunks),
            "total_queries": int(q_row["cnt"]),
            "mean_search_ms": round(float(q_row["avg_ms"]), 3),
            "cache": self.cache.stats(),
        }

    def prometheus_metrics(self) -> str:
        st = self.stats()
        c = st["cache"]
        lines = [
            "# HELP rag_documents_total Total documents stored in SQLite.",
            "# TYPE rag_documents_total gauge",
            f"rag_documents_total {st['documents']}",
            "# HELP rag_indexed_chunks_total Total indexed chunks currently searchable.",
            "# TYPE rag_indexed_chunks_total gauge",
            f"rag_indexed_chunks_total {st['chunks']}",
            "# HELP rag_queries_total Total search queries executed.",
            "# TYPE rag_queries_total counter",
            f"rag_queries_total {st['total_queries']}",
            "# HELP rag_search_latency_ms_mean Mean search latency in milliseconds.",
            "# TYPE rag_search_latency_ms_mean gauge",
            f"rag_search_latency_ms_mean {st['mean_search_ms']}",
            "# HELP rag_cache_hits_total Cache hit count.",
            "# TYPE rag_cache_hits_total counter",
            f"rag_cache_hits_total {c['hits']}",
            "# HELP rag_cache_misses_total Cache miss count.",
            "# TYPE rag_cache_misses_total counter",
            f"rag_cache_misses_total {c['misses']}",
            "# HELP rag_cache_hit_ratio Ratio of cache hits over total lookups.",
            "# TYPE rag_cache_hit_ratio gauge",
            f"rag_cache_hit_ratio {c['hit_rate']}",
        ]
        return "\n".join(lines) + "\n"


def _sse_stream_search(store: SQLiteRAGStore, req: SearchRequest) -> Iterator[str]:
    resp = store.search(req)
    yield f"event: meta\ndata: {json.dumps({'query': resp.query, 'mode': resp.mode, 'cache_hit': resp.cache_hit, 'latency_ms': resp.latency_ms, 'total_chunks': resp.total_chunks}, ensure_ascii=False)}\n\n"
    for rank, hit in enumerate(resp.hits, start=1):
        payload = {"rank": rank, **hit.model_dump()}
        yield f"event: hit\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
    summary = (
        f"共命中 {len(resp.hits)} 条相关片段（模式 {resp.mode}，耗时 {resp.latency_ms} ms，缓存命中={resp.cache_hit}）。"
        if resp.hits
        else "未检索到相关文档片段。"
    )
    yield f"event: done\ndata: {json.dumps({'summary': summary}, ensure_ascii=False)}\n\n"


def create_app(
    db_path: Path = DEFAULT_DB_PATH,
    cache_enabled: bool = True,
    redis_url: str | None = None,
) -> FastAPI:
    store = SQLiteRAGStore(db_path=db_path, cache_enabled=cache_enabled, redis_url=redis_url)
    app = FastAPI(title="Bilingual Hybrid RAG Service", version="2.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.store = store

    @app.get("/", response_class=HTMLResponse)
    def index_ui() -> HTMLResponse:
        if FRONTEND_HTML_PATH.exists():
            return HTMLResponse(FRONTEND_HTML_PATH.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Bilingual Hybrid RAG Service</h1><p>Open <a href='/docs'>/docs</a>.</p>")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks": len(store.index.chunks), "cache_backend": store.cache.backend}

    @app.get("/documents")
    def get_documents() -> dict:
        return {"documents": store.list_documents()}

    @app.post("/documents", status_code=201)
    def post_document(doc: DocumentIn) -> dict:
        return store.upsert_document(doc)

    @app.delete("/documents/{doc_id}")
    def remove_document(doc_id: str) -> dict:
        if not store.delete_document(doc_id):
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        return {"deleted": doc_id, "remaining_chunks": len(store.index.chunks)}

    @app.post("/search", response_model=SearchResponse)
    def post_search(req: SearchRequest) -> SearchResponse:
        return store.search(req)

    @app.post("/search/stream")
    def post_search_stream(req: SearchRequest) -> StreamingResponse:
        return StreamingResponse(_sse_stream_search(store, req), media_type="text/event-stream")

    @app.get("/stats")
    def get_stats() -> dict:
        return store.stats()

    @app.get("/metrics", response_class=PlainTextResponse)
    def get_metrics() -> PlainTextResponse:
        return PlainTextResponse(store.prometheus_metrics(), media_type="text/plain; version=0.0.4")

    return app


app = create_app()
