"""ReAct Agent Harness with MCP Tool Calling, Context Compaction, and Trajectory Evaluation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from api_server import DocumentIn, SQLiteRAGStore
from eval_rag import CORPUS_FILES, EVAL_SET
from mcp_server import RAGMCPServer


CODE_DIR = Path(__file__).resolve().parent


@dataclass
class AgentStep:
    step_idx: int
    thought: str
    tool_name: str | None
    tool_args: dict[str, Any] | None
    observation_chars: int
    latency_ms: float


@dataclass
class AgentTrajectory:
    query: str
    answer: str
    cited_sources: list[str]
    hit_texts: list[str] = field(default_factory=list)
    steps: list[AgentStep] = field(default_factory=list)
    total_latency_ms: float = 0.0
    compacted_chars: int = 0
    success: bool = False


class ContextCompactor:
    """Bounds tool observation context within a strict character budget while preserving citations."""

    def __init__(self, max_chars: int = 900) -> None:
        self.max_chars = max_chars

    def compact(self, hits: list[dict[str, Any]]) -> tuple[str, int]:
        parts: list[str] = []
        used = 0
        for h in hits:
            snippet = h["text"].replace("\n", " ").strip()
            line = f"[{h['source']} | {h['section']}] {snippet[:220]}"
            if used + len(line) > self.max_chars and parts:
                break
            parts.append(line)
            used += len(line)
        merged = "\n".join(parts)
        return merged, len(merged)


class ReActAgentHarness:
    """Multi-step ReAct Agent Harness executing tool calls via MCP with query refinement & trajectory logging."""

    def __init__(
        self,
        mcp_server: RAGMCPServer,
        max_steps: int = 3,
        context_budget_chars: int = 900,
    ) -> None:
        self.mcp = mcp_server
        self.max_steps = max_steps
        self.compactor = ContextCompactor(max_chars=context_budget_chars)

    def _invoke_mcp(self, tool_name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        resp = self.mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": f"call-{time.monotonic_ns()}",
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if "error" in resp:
            raise RuntimeError(resp["error"]["message"])
        return resp["result"]["structuredContent"], dt_ms

    def run_episode(self, query: str) -> AgentTrajectory:
        t_start = time.perf_counter()
        steps: list[AgentStep] = []
        collected_hits: list[dict[str, Any]] = []

        # Step 1: Primary hybrid_rrf search via MCP
        res1, dt1 = self._invoke_mcp("search_docs", {"query": query, "mode": "hybrid_rrf", "top_k": 5})
        hits1 = res1.get("hits", [])
        collected_hits.extend(hits1)
        ctx1, chars1 = self.compactor.compact(hits1)
        steps.append(
            AgentStep(
                step_idx=1,
                thought="Run primary Hybrid RRF retrieval via MCP search_docs tool.",
                tool_name="search_docs",
                tool_args={"query": query, "mode": "hybrid_rrf", "top_k": 5},
                observation_chars=chars1,
                latency_ms=dt1,
            )
        )

        # Step 2 (adaptive fallback): If fewer than 2 hits or low top score, refine with BM25 lexical lookup
        top_score = hits1[0]["score"] if hits1 else 0.0
        if (len(hits1) < 2 or top_score < 0.015) and self.max_steps >= 2:
            res2, dt2 = self._invoke_mcp("search_docs", {"query": query, "mode": "bm25", "top_k": 3})
            hits2 = res2.get("hits", [])
            seen = {h["chunk_id"] for h in collected_hits}
            for h in hits2:
                if h["chunk_id"] not in seen:
                    collected_hits.append(h)
                    seen.add(h["chunk_id"])
            ctx2, chars2 = self.compactor.compact(collected_hits)
            steps.append(
                AgentStep(
                    step_idx=2,
                    thought="Low confidence on primary RRF hit; invoke BM25 lexical verification via MCP.",
                    tool_name="search_docs",
                    tool_args={"query": query, "mode": "bm25", "top_k": 3},
                    observation_chars=chars2,
                    latency_ms=dt2,
                )
            )
            final_ctx, compacted_chars = ctx2, chars2
        else:
            final_ctx, compacted_chars = ctx1, chars1

        cited_sources = list(dict.fromkeys(h["source"] for h in collected_hits[:5]))
        if collected_hits:
            lead = collected_hits[0]
            answer = f"依据 {lead['source']}（{lead['section']}）：{lead['text'].splitlines()[-1][:160]}"
        else:
            answer = "知识库中未检索到与该问题相关的直接依据。"

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        return AgentTrajectory(
            query=query,
            answer=answer,
            cited_sources=cited_sources,
            hit_texts=[h["text"] for h in collected_hits[:5]],
            steps=steps,
            total_latency_ms=total_ms,
            compacted_chars=compacted_chars,
            success=len(collected_hits) > 0 and len(final_ctx) > 0,
        )


def evaluate_harness(db_path: Path | None = None, out_dir: Path = CODE_DIR) -> dict[str, Any]:
    import tempfile

    ctx_mgr = tempfile.TemporaryDirectory() if db_path is None else None
    try:
        actual_db = Path(ctx_mgr.name) / "harness.db" if ctx_mgr is not None else db_path
        assert actual_db is not None
        store = SQLiteRAGStore(db_path=actual_db, cache_enabled=True)
        for p in CORPUS_FILES:
            if p.exists():
                store.upsert_document(
                    DocumentIn(
                        doc_id=f"{p.parent.name}_{p.stem}",
                        title=p.stem,
                        content=p.read_text(encoding="utf-8"),
                    )
                )

        harness = ReActAgentHarness(RAGMCPServer(store))
        traj_lines: list[str] = []
        pass_at_1 = 0
        pass_at_5 = 0
        total_steps = 0
        total_ms = 0.0
        compacted_list: list[int] = []

        for item in EVAL_SET:
            traj = harness.run_episode(item.query)
            hit_top1 = bool(traj.hit_texts) and all(k.lower() in traj.hit_texts[0].lower() for k in item.expected_keywords)
            hit_top5 = any(all(k.lower() in txt.lower() for k in item.expected_keywords) for txt in traj.hit_texts)
            pass_at_1 += int(hit_top1)
            pass_at_5 += int(hit_top5)
            total_steps += len(traj.steps)
            total_ms += traj.total_latency_ms
            compacted_list.append(traj.compacted_chars)
            traj_lines.append(
                json.dumps(
                    {
                        "query": traj.query,
                        "hit_top1": hit_top1,
                        "hit_top5": hit_top5,
                        "cited_sources": traj.cited_sources,
                        "num_steps": len(traj.steps),
                        "compacted_chars": traj.compacted_chars,
                        "latency_ms": traj.total_latency_ms,
                        "steps": [s.__dict__ for s in traj.steps],
                    },
                    ensure_ascii=False,
                )
            )

        n = len(EVAL_SET)
        summary = {
            "queries": n,
            "task_pass_at_1_pct": round(pass_at_1 / n * 100.0, 2),
            "task_pass_at_5_pct": round(pass_at_5 / n * 100.0, 2),
            "mean_steps_per_query": round(total_steps / n, 2),
            "mean_episode_latency_ms": round(total_ms / n, 3),
            "mean_compacted_context_chars": round(sum(compacted_list) / n, 1),
            "max_compacted_context_chars": max(compacted_list),
            "mcp_cache_stats": store.cache.stats(),
        }
        (out_dir / "trajectory.jsonl").write_text("\n".join(traj_lines) + "\n", encoding="utf-8")
        (out_dir / "agent_eval_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
    finally:
        if ctx_mgr is not None:
            ctx_mgr.cleanup()


if __name__ == "__main__":
    print(json.dumps(evaluate_harness(), ensure_ascii=False, indent=2))
