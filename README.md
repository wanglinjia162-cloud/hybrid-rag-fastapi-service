# Hybrid RAG FastAPI Service (`hybrid-rag-fastapi-service`)

![CI](https://github.com/wanglinjia162-cloud/hybrid-rag-fastapi-service/actions/workflows/ci.yml/badge.svg)

A self-contained **Bilingual Hybrid RAG Retrieval, MCP Agent Harness & Full-Stack Microservice** built with **Python, NumPy, FastAPI, SQLite (WAL), Redis/TTL Caching, SSE Streaming, Prometheus Metrics, Docker Compose, and GitHub Actions CI**.

## Features
- **Bilingual Tokenizer & Heading-Aware Chunker (`rag_engine.py`)**: Preserves technical tokens (`PX4`, `v1.12.3`, `C++17`) alongside Chinese unigrams/bigrams and path-scoped `chunk_id`s to prevent multi-directory `README.md` RRF key collisions.
- **FastAPI + SQLite WAL + Redis/TTL Cache + SSE + Prometheus (`api_server.py`, `docker-compose.yml`)**: REST CRUD & search endpoints (`/health`, `/documents`, `/search`, `/search/stream` SSE, `/stats`, `/metrics` Prometheus exposition), CORS, active cache invalidation on writes, and multi-container `rag-api` + `redis:7-alpine` compose setup.
- **Full-Stack Web Console (`frontend/index.html`, `frontend/src/App.tsx`)**: Zero-build Web console served at `/` plus React 18 + TypeScript source supporting document upload, mode switching (BM25 / Vector / Hybrid RRF), SSE streaming hits, and live cache/latency metrics.
- **JSON-RPC 2.0 MCP Server & ReAct Agent Harness (`mcp_server.py`, `agent_harness.py`)**: Standard MCP server (`initialize`, `tools/list`, `tools/call`) + multi-step ReAct Agent Harness with adaptive BM25 fallback, strict 900-char context compaction, and `trajectory.jsonl` logging.
- **Durable Checkpoint Worker Queue (`worker_queue.py`)**: SQLite-backed idempotent task queue with stage-level checkpoint crash recovery, exponential backoff retries, Dead Letter Queue (DLQ), and Feishu interactive alert card payload builder.

## Verified Benchmark Results
- **Automated Tests**: **11/11 pytest passed** (`rag_engine.py` 98%, `worker_queue.py` 98%).
- **Live Concurrent HTTP Load Test (8 concurrency / 400 requests, Cold Baseline vs Warm TTL Cache)**:

| Mode | Success Rate | Cache Hit Rate | Throughput | Mean Latency | P95 Latency | P99 Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No Cache (Baseline) | 400 / 400 (0% err) | 0.0% | 187.2 QPS | 42.35 ms | 57.43 ms | 86.45 ms |
| **With TTL/Redis Cache** | **400 / 400 (0% err)** | **94.0%** | **222.2 QPS (+19%)** | **35.63 ms** | **42.35 ms (-26.26%)** | **52.85 ms (-38.87%)** |

- **24-Query Bilingual Evaluation & MCP Agent Harness Trajectory Eval**:
  - Heading-Aware Hybrid RRF: **Recall@1 70.83%**, **Recall@3 87.50%**, **Recall@5 91.67%**, **MRR@5 0.7931 (+12.0%)**, engine latency **0.691 ms**.
  - ReAct MCP Agent Harness: **Task Pass@1 70.83%**, **Task Pass@5 91.67%**, mean episode latency **4.97 ms**, bounded context **805.0 chars (max 887 <= 900)**.

## Quick Start
```bash
pip install -r requirements.txt
pytest -v --cov=rag_engine --cov=api_server --cov=mcp_server --cov=agent_harness --cov=worker_queue test_rag.py test_api.py test_platform_upgrades.py
python load_test.py
uvicorn api_server:app --host 0.0.0.0 --port 8000
```
Or with Docker Compose (FastAPI + Redis):
```bash
docker compose up --build
```
