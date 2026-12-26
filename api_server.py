"""FastAPI + SQLite REST Service for Bilingual Hybrid RAG (BM25 + TF-IDF Vector + RRF)."""

from __future__ import annotations

import contextlib
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_engine import Chunk, HybridRAGIndex, strip_frontmatter


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "rag_store.db"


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
    hits: list[SearchHit]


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
    """Thread-safe SQLite document + query telemetry store backed by HybridRAGIndex."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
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
            return {"doc_id": doc.doc_id, "total_chunks": len(self.index.chunks), "updated_at": now}

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                conn.commit()
                deleted = cur.rowcount > 0
            if deleted:
                self.index = self._rebuild_index()
            return deleted

    def list_documents(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT doc_id, title, length(content) AS chars, updated_at FROM documents ORDER BY doc_id").fetchall()
        return [dict(r) for r in rows]

    def search(self, req: SearchRequest) -> SearchResponse:
        t0 = time.perf_counter()
        with self._lock:
            idx = self.index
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
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO query_logs (query, mode, top_k, latency_ms, hit_count, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (req.query, req.mode, req.top_k, latency_ms, len(hits), now),
                )
                conn.commit()
        return SearchResponse(
            query=req.query,
            mode=req.mode,
            latency_ms=latency_ms,
            total_chunks=len(idx.chunks),
            hits=hits,
        )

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
        }


def create_app(db_path: Path = DEFAULT_DB_PATH) -> FastAPI:
    store = SQLiteRAGStore(db_path=db_path)
    app = FastAPI(title="Bilingual Hybrid RAG Service", version="1.0.0")
    app.state.store = store

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks": len(store.index.chunks)}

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

    @app.get("/stats")
    def get_stats() -> dict:
        return store.stats()

    return app


app = create_app()
