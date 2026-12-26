"""Heading-aware Markdown chunker & Hybrid RAG retriever (BM25 + TF-IDF Cosine + RRF)."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-+*]+|[\u4e00-\u9fff]")


def tokenize_bilingual(text: str) -> list[str]:
    """Bilingual tokenizer preserving ASCII technical tokens + Chinese unigrams & bigrams."""
    raw = TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    zh_run: list[str] = []

    def flush_zh() -> None:
        if not zh_run:
            return
        tokens.extend(zh_run)
        for i in range(len(zh_run) - 1):
            tokens.append(zh_run[i] + zh_run[i + 1])
        zh_run.clear()

    for tok in raw:
        if len(tok) == 1 and "\u4e00" <= tok <= "\u9fff":
            zh_run.append(tok)
        else:
            flush_zh()
            tokens.append(tok)
    flush_zh()
    return tokens


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    section: str
    text: str


def strip_frontmatter(md_text: str) -> str:
    if md_text.startswith("---"):
        parts = md_text.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return md_text.strip()


def chunk_fixed(paths: list[Path], chunk_chars: int = 320, overlap: int = 60) -> list[Chunk]:
    """Baseline naive fixed-character sliding-window chunker."""
    chunks: list[Chunk] = []
    step = max(1, chunk_chars - overlap)
    for p in paths:
        body = strip_frontmatter(p.read_text(encoding="utf-8"))
        for idx, start in enumerate(range(0, len(body), step)):
            seg = body[start : start + chunk_chars].strip()
            if len(seg) < 20:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{p.parent.name}/{p.stem}#fixed_{idx}",
                    source=f"{p.parent.name}/{p.name}",
                    section="",
                    text=seg,
                )
            )
    return chunks


def chunk_heading_aware(paths: list[Path], max_chars: int = 380) -> list[Chunk]:
    """Structure-aware Markdown chunker preserving section headers as retrieval context."""
    chunks: list[Chunk] = []
    for p in paths:
        body = strip_frontmatter(p.read_text(encoding="utf-8"))
        current_section = p.stem
        buf: list[str] = []
        sec_idx = 0

        def flush_buf() -> None:
            nonlocal sec_idx
            text = "\n".join(buf).strip()
            buf.clear()
            if len(text) < 15:
                return
            # Split overly long sections cleanly by line boundaries
            if len(text) <= max_chars:
                chunks.append(
                    Chunk(
                        chunk_id=f"{p.parent.name}/{p.stem}#s{sec_idx}",
                        source=f"{p.parent.name}/{p.name}",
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
                                chunk_id=f"{p.parent.name}/{p.stem}#s{sec_idx}",
                                source=f"{p.parent.name}/{p.name}",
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
                            chunk_id=f"{p.parent.name}/{p.stem}#s{sec_idx}",
                            source=f"{p.parent.name}/{p.name}",
                            section=current_section,
                            text=f"[{current_section}]\n" + "\n".join(sub),
                        )
                    )
                    sec_idx += 1

        for line in body.splitlines():
            if line.startswith("#"):
                flush_buf()
                current_section = line.lstrip("#").strip() or p.stem
            else:
                buf.append(line)
        flush_buf()
    return chunks


class HybridRAGIndex:
    """In-memory Okapi BM25 + L2-normalized Sublinear TF-IDF Vector + RRF Hybrid Retriever."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75, rrf_k: int = 60) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k

        self.doc_tokens = [tokenize_bilingual(c.text) for c in chunks]
        self.doc_tf = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = np.array([max(1, len(toks)) for toks in self.doc_tokens], dtype=np.float64)
        self.avgdl = float(np.mean(self.doc_lens)) if len(self.doc_lens) else 1.0

        # Build vocabulary & IDF
        df: Counter[str] = Counter()
        for tf in self.doc_tf:
            for term in tf:
                df[term] += 1

        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        n_docs = len(chunks)
        n_vocab = len(self.vocab)

        self.bm25_idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self.tfidf_idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in sorted(df.keys())],
            dtype=np.float64,
        )

        # Dense L2-normalized sublinear TF-IDF matrix: shape (N_docs, N_vocab)
        mat = np.zeros((n_docs, n_vocab), dtype=np.float64)
        for i, tf in enumerate(self.doc_tf):
            for term, count in tf.items():
                j = self.vocab[term]
                mat[i, j] = (1.0 + math.log(count)) * self.tfidf_idf[j]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self.doc_matrix = np.divide(mat, np.where(norms > 0, norms, 1.0))

    def search_bm25(self, query: str, top_k: int = 5) -> tuple[list[tuple[Chunk, float]], float]:
        t0 = time.perf_counter()
        q_tokens = tokenize_bilingual(query)
        scores = np.zeros(len(self.chunks), dtype=np.float64)
        if q_tokens and self.chunks:
            for term in q_tokens:
                idf = self.bm25_idf.get(term)
                if idf is None:
                    continue
                for i, tf in enumerate(self.doc_tf):
                    f = tf.get(term, 0)
                    if f == 0:
                        continue
                    denom = f + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[i] / self.avgdl))
                    scores[i] += idf * (f * (self.k1 + 1.0)) / denom
        order = np.argsort(-scores)[:top_k]
        results = [(self.chunks[i], float(scores[i])) for i in order]
        return results, (time.perf_counter() - t0) * 1000.0

    def search_vector(self, query: str, top_k: int = 5) -> tuple[list[tuple[Chunk, float]], float]:
        t0 = time.perf_counter()
        q_tokens = tokenize_bilingual(query)
        if not q_tokens or not self.chunks:
            return [], (time.perf_counter() - t0) * 1000.0
        q_tf = Counter(q_tokens)
        q_vec = np.zeros(len(self.vocab), dtype=np.float64)
        for term, count in q_tf.items():
            idx = self.vocab.get(term)
            if idx is not None:
                q_vec[idx] = (1.0 + math.log(count)) * self.tfidf_idf[idx]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec /= q_norm
        scores = self.doc_matrix @ q_vec
        order = np.argsort(-scores)[:top_k]
        results = [(self.chunks[i], float(scores[i])) for i in order]
        return results, (time.perf_counter() - t0) * 1000.0

    def search_hybrid_rrf(self, query: str, top_k: int = 5, pool_k: int = 12) -> tuple[list[tuple[Chunk, float]], float]:
        t0 = time.perf_counter()
        bm25_res, _ = self.search_bm25(query, top_k=min(pool_k, len(self.chunks)))
        vec_res, _ = self.search_vector(query, top_k=min(pool_k, len(self.chunks)))
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}

        for rank, (chunk, score) in enumerate(bm25_res, start=1):
            if score <= 0:
                continue
            by_id[chunk.chunk_id] = chunk
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, (chunk, score) in enumerate(vec_res, start=1):
            if score <= 0:
                continue
            by_id[chunk.chunk_id] = chunk
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked_ids = sorted(fused.keys(), key=lambda cid: -fused[cid])[:top_k]
        results = [(by_id[cid], fused[cid]) for cid in ranked_ids]
        return results, (time.perf_counter() - t0) * 1000.0
