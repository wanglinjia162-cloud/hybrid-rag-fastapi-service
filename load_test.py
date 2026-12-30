"""Live concurrent HTTP load benchmark (Cold Baseline vs Warm TTL Cache) for FastAPI Hybrid RAG."""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import uvicorn

from api_server import create_app
from eval_rag import CORPUS_FILES, EVAL_SET


CODE_DIR = Path(__file__).resolve().parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_single_pass(concurrency: int, total_requests: int, cache_enabled: bool) -> dict:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "load_rag.db"
        app = create_app(db_path=db_path, cache_enabled=cache_enabled)

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        t = threading.Thread(target=server.run, daemon=True)
        t.start()

        with httpx.Client(base_url=base_url, trust_env=False, timeout=5.0) as boot_client:
            for _ in range(50):
                try:
                    if boot_client.get("/health").status_code == 200:
                        break
                except Exception:
                    time.sleep(0.05)

            ingested = 0
            for p in CORPUS_FILES:
                if p.exists():
                    doc_id = f"{p.parent.name}_{p.stem}"
                    r = boot_client.post(
                        "/documents",
                        json={"doc_id": doc_id, "title": p.stem, "content": p.read_text(encoding="utf-8")},
                    )
                    assert r.status_code == 201
                    ingested += 1

        queries = [item.query for item in EVAL_SET]
        latencies_ms: list[float] = []
        errors = 0
        lock = threading.Lock()

        limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
        with httpx.Client(base_url=base_url, limits=limits, trust_env=False, timeout=5.0) as client:
            def worker(req_idx: int) -> None:
                nonlocal errors
                q = queries[req_idx % len(queries)]
                t0 = time.perf_counter()
                try:
                    resp = client.post(
                        "/search",
                        json={"query": q, "mode": "hybrid_rrf", "top_k": 5},
                    )
                    ok = resp.status_code == 200 and len(resp.json().get("hits", [])) > 0
                except Exception:
                    ok = False
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with lock:
                    if ok:
                        latencies_ms.append(dt_ms)
                    else:
                        errors += 1

            t_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                list(pool.map(worker, range(total_requests)))
            total_wall_s = time.perf_counter() - t_start

            stats = client.get("/stats").json()
        server.should_exit = True
        t.join(timeout=3.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "cache_enabled": cache_enabled,
        "corpus_docs_ingested": ingested,
        "indexed_chunks": stats["chunks"],
        "concurrency": concurrency,
        "total_requests": total_requests,
        "success_count": int(len(arr)),
        "error_count": errors,
        "error_rate_pct": round(errors / total_requests * 100.0, 2),
        "wall_time_s": round(total_wall_s, 3),
        "throughput_qps": round(len(arr) / max(total_wall_s, 1e-6), 1),
        "latency_mean_ms": round(float(np.mean(arr)), 2),
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(arr, 99)), 2),
        "cache_stats": stats.get("cache", {}),
    }


def run_load_test(concurrency: int = 8, total_requests: int = 400) -> dict:
    no_cache = _run_single_pass(concurrency, total_requests, cache_enabled=False)
    with_cache = _run_single_pass(concurrency, total_requests, cache_enabled=True)
    report = {
        "no_cache_baseline": no_cache,
        "with_ttl_cache": with_cache,
        "qps_speedup_ratio": round(with_cache["throughput_qps"] / max(no_cache["throughput_qps"], 1e-6), 2),
        "p95_latency_reduction_pct": round(
            (no_cache["latency_p95_ms"] - with_cache["latency_p95_ms"]) / max(no_cache["latency_p95_ms"], 1e-6) * 100.0,
            2,
        ),
    }
    (CODE_DIR / "load_test_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    run_load_test()
