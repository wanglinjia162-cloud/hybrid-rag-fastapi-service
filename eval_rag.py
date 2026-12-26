"""Bilingual offline evaluation benchmark comparing chunking and retrieval strategies."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag_engine import HybridRAGIndex, chunk_fixed, chunk_heading_aware


CODE_DIR = Path(__file__).resolve().parent
SAMPLE_CORPUS_DIR = CODE_DIR / "sample_corpus"
CORPUS_FILES = sorted(SAMPLE_CORPUS_DIR.glob("*.md"))


@dataclass(frozen=True)
class EvalQuery:
    query: str
    expected_keywords: tuple[str, ...]


EVAL_SET: list[EvalQuery] = [
    EvalQuery("LLJ1.0 takeoff mass and thrust-to-weight ratio", ("8.1647", "1.87")),
    EvalQuery("rotor spool constant tau_spool and servo time constant", ("0.15", "0.03")),
    EvalQuery("avoid gimbal lock during vertical hover B_mc B_fw", ("B_mc", "B_fw")),
    EvalQuery("stall blending angle and reverse-flow suppression", ("18", "cos(alpha)")),
    EvalQuery("PX4 8-channel mixing CH3 CH4 Pitch", ("CH3/CH4", "Pitch")),
    EvalQuery("PX4 SITL and HITL airframe numbers", ("1046", "13201")),
    EvalQuery("UE5 5v5 urban simulation buildings and rendezvous time", ("42", "29.15")),
    EvalQuery("QP collision avoidance v_ref and d_safe", ("v_ref", "d_safe")),
    EvalQuery("PX4 transition airspeeds VT_ARSP_BLEND VT_ARSP_TRANS", ("10 m/s", "15 m/s")),
    EvalQuery("A* average speedup over Dijkstra and node reduction", ("4.84", "82.87%")),
    EvalQuery("60x60 warehouse A* and Dijkstra runtime", ("1.589", "11.061")),
    EvalQuery("DWA collision-free safety and goal success rate", ("100.0%", "90.0%")),
    EvalQuery("vectorized DWA frequency and step latency", ("120.5 Hz", "8.30 ms")),
    EvalQuery("Modern C++17 A* speedup and DWA control frequency", ("29.23", "613.1 Hz")),
    EvalQuery("MuJoCo adaptive LM DLS-IK mean position error", ("0.0259", "8.9")),
    EvalQuery("500 Hz qfrc_bias gravity feedforward PD RMS error reduction", ("88.68%", "4.131")),
    EvalQuery("10 N step payload disturbance gravity-compensated PID", ("75.14%", "11.442")),
    EvalQuery("deepfake detection datasets FaceForensics++ Celeb-DF-v2", ("FaceForensics++", "Celeb-DF-v2")),
    EvalQuery("ResUNet self-attention and PyQt5 desktop interface", ("ResUNet", "PyQt5")),
    EvalQuery("FastAPI SQLite WAL concurrency QPS and P95 latency", ("124.8 QPS", "97.13")),
]


def is_hit(chunk_text: str, expected_keywords: tuple[str, ...]) -> bool:
    low = chunk_text.lower()
    return all(kw.lower() in low for kw in expected_keywords)


def evaluate_index(index: HybridRAGIndex) -> dict:
    methods = {
        "bm25": index.search_bm25,
        "vector_tfidf": index.search_vector,
        "hybrid_rrf": index.search_hybrid_rrf,
    }
    report = {}
    for name, fn in methods.items():
        r1 = r3 = r5 = 0
        rr_list: list[float] = []
        lat_ms: list[float] = []

        for item in EVAL_SET:
            hits, ms = fn(item.query, top_k=5)
            lat_ms.append(ms)
            first_rank = 0
            for rank, (chunk, _) in enumerate(hits, start=1):
                if is_hit(chunk.text, item.expected_keywords):
                    first_rank = rank
                    break
            if first_rank == 1:
                r1 += 1
            if 1 <= first_rank <= 3:
                r3 += 1
            if 1 <= first_rank <= 5:
                r5 += 1
            rr_list.append(1.0 / first_rank if first_rank > 0 else 0.0)

        n = len(EVAL_SET)
        report[name] = {
            "queries": n,
            "recall_at_1_pct": round(r1 / n * 100.0, 2),
            "recall_at_3_pct": round(r3 / n * 100.0, 2),
            "recall_at_5_pct": round(r5 / n * 100.0, 2),
            "mrr_at_5": round(float(np.mean(rr_list)), 4),
            "mean_latency_ms": round(float(np.mean(lat_ms)), 3),
        }
    return report


def main() -> None:
    existing = [p for p in CORPUS_FILES if p.exists()]
    fixed_chunks = chunk_fixed(existing, chunk_chars=320, overlap=60)
    struct_chunks = chunk_heading_aware(existing, max_chars=380)

    fixed_idx = HybridRAGIndex(fixed_chunks)
    struct_idx = HybridRAGIndex(struct_chunks)

    results = {
        "corpus_docs": len(existing),
        "eval_queries": len(EVAL_SET),
        "fixed_chunking": {
            "num_chunks": len(fixed_chunks),
            "metrics": evaluate_index(fixed_idx),
        },
        "heading_aware_chunking": {
            "num_chunks": len(struct_chunks),
            "metrics": evaluate_index(struct_idx),
        },
    }
    (CODE_DIR / "eval_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
