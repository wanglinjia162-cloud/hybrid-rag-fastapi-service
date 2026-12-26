# Deepfake Detection & Bilingual Hybrid RAG Microservice

## Deepfake Detection
The CNN + self-attention deepfake detection pipeline trains ResUNet with spatial self-attention on FaceForensics++ and Celeb-DF-v2 datasets, paired with a PyQt5 desktop inspection interface.

## FastAPI Hybrid RAG Service
The bilingual engineering RAG service combines Okapi BM25, L2-normalized TF-IDF cosine retrieval, and Reciprocal Rank Fusion (RRF) with heading-aware Markdown chunking.
Served via FastAPI and SQLite in WAL mode with Docker and GitHub Actions CI, it achieves 124.8 QPS under 8-concurrency load testing (400/400 requests, 0.0% error rate, P95 latency 97.13 ms) and 95% pytest coverage.
