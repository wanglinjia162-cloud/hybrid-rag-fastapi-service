# Hybrid RAG FastAPI Service (`hybrid-rag-fastapi-service`)

![CI](https://github.com/wanglinjia162-cloud/hybrid-rag-fastapi-service/actions/workflows/ci.yml/badge.svg)

A lightweight, self-contained **Bilingual Hybrid RAG Retrieval & Evaluation Microservice** built with **Python, NumPy, FastAPI, SQLite (WAL mode), Docker, and GitHub Actions CI**. It compares fixed sliding-window chunking against Markdown heading-aware chunking across Okapi BM25, L2-normalized sublinear TF-IDF cosine retrieval, and Reciprocal Rank Fusion (RRF).

## Features
- **Bilingual Tokenizer & Heading-Aware Chunker (`rag_engine.py`)**: Preserves technical tokens (`PX4`, `v1.12.3`, `C++17`) alongside Chinese unigrams/bigrams and path-scoped `chunk_id`s to prevent multi-directory `README.md` RRF key collisions.
- **FastAPI + SQLite WAL Microservice (`api_server.py`)**: REST endpoints (`/health`, `POST /documents`, `GET /documents`, `DELETE /documents/{doc_id}`, `POST /search`, `GET /stats`) with persistent document storage, query audit telemetry, and automatic index rebuild on startup.
- **Automated Tests & Concurrent HTTP Benchmark (`test_rag.py`, `test_api.py`, `load_test.py`)**: 8 unit & API integration tests (**95% coverage**: `rag_engine.py` 98%, `api_server.py` 92%) + 8-concurrency 400-request live HTTP benchmark.
- **Containerized Deployment**: `Dockerfile`, `docker-compose.yml`, and automated GitHub Actions CI.

## Verified Benchmark Results
- **Unit & API Integration Tests**: `8/8 passed`, **95% total coverage** (`pytest -v --cov=rag_engine --cov=api_server test_rag.py test_api.py`).
- **Live HTTP Load Test (`uvicorn` + `httpx` Keep-Alive + SQLite WAL, 8 concurrency / 400 requests)**:
  - Success Rate: **400 / 400 (0.0% error rate)**
  - Throughput: **124.8 QPS** (peak 148.4 QPS)
  - Latency: Mean **63.57 ms**, P50 **66.05 ms**, P95 **97.13 ms**, P99 **119.94 ms**
- **24-Query Bilingual Engineering Offline Evaluation**:

| Chunking Strategy | Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Mean Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fixed Window (Baseline) | Okapi BM25 | 62.50% | 79.17% | 83.33% | 0.7188 | 0.657 ms |
| Fixed Window (Baseline) | TF-IDF Cosine | 58.33% | 75.00% | 87.50% | 0.6958 | 0.192 ms |
| Fixed Window (Baseline) | Hybrid RRF | 62.50% | 75.00% | 83.33% | 0.7083 | 0.723 ms |
| **Heading-Aware (Optimized)** | Okapi BM25 | **70.83%** | **87.50%** | **91.67%** | **0.7931** | 0.540 ms |
| **Heading-Aware (Optimized)** | TF-IDF Cosine | 66.67% | **87.50%** | **91.67%** | 0.7722 | **0.201 ms** |
| **Heading-Aware (Optimized)** | **Hybrid RRF** | **70.83%** | **87.50%** | **91.67%** | **0.7931** | **0.691 ms** |

## Quick Start
```bash
pip install -r requirements.txt
pytest -v --cov=rag_engine --cov=api_server test_rag.py test_api.py
python load_test.py
uvicorn api_server:app --host 0.0.0.0 --port 8000
```
Or with Docker:
```bash
docker compose up --build
```
