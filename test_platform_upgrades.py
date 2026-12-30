"""Unit and integration tests for Cache, Prometheus metrics, SSE streaming, MCP server, Agent Harness, and Checkpoint Worker."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from agent_harness import ReActAgentHarness, evaluate_harness
from api_server import DocumentIn, SQLiteRAGStore, create_app
from mcp_server import RAGMCPServer
from worker_queue import CheckpointWorkerQueue


class TestPlatformUpgrades(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "upgrade.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cache_hit_invalidation_metrics_sse_and_ui(self) -> None:
        client = TestClient(create_app(db_path=self.db_path, cache_enabled=True))
        ui = client.get("/")
        self.assertEqual(ui.status_code, 200)
        self.assertIn("Hybrid RAG Studio", ui.text)

        client.post(
            "/documents",
            json={
                "doc_id": "vtol_note",
                "title": "VTOL 飞控",
                "content": "# 混控\nPX4 v1.12.3 8 通道零饱和推力矢量混控 SITL 1046 闭环验证完成。",
            },
        )
        r1 = client.post("/search", json={"query": "PX4 混控 SITL", "mode": "hybrid_rrf", "top_k": 3}).json()
        self.assertFalse(r1["cache_hit"])

        r2 = client.post("/search", json={"query": "PX4 混控 SITL", "mode": "hybrid_rrf", "top_k": 3}).json()
        self.assertTrue(r2["cache_hit"])

        # Updating document must invalidate cache
        client.post(
            "/documents",
            json={
                "doc_id": "vtol_note",
                "title": "VTOL 飞控",
                "content": "# 混控\nPX4 v1.12.3 8 通道零饱和混控更新版 HITL 13201 闭环。",
            },
        )
        r3 = client.post("/search", json={"query": "PX4 混控 SITL", "mode": "hybrid_rrf", "top_k": 3}).json()
        self.assertFalse(r3["cache_hit"])

        # SSE streaming
        sse = client.post("/search/stream", json={"query": "PX4 混控", "mode": "hybrid_rrf", "top_k": 2})
        self.assertEqual(sse.status_code, 200)
        self.assertIn("event: meta", sse.text)
        self.assertIn("event: hit", sse.text)
        self.assertIn("event: done", sse.text)

        # Prometheus metrics
        metrics = client.get("/metrics")
        self.assertEqual(metrics.status_code, 200)
        self.assertIn("rag_cache_hits_total", metrics.text)
        self.assertIn("rag_queries_total", metrics.text)

    def test_mcp_server_protocol_and_agent_harness(self) -> None:
        store = SQLiteRAGStore(db_path=self.db_path)
        mcp = RAGMCPServer(store)

        init_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "hybrid-rag-mcp")

        tools = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
        tool_names = {t["name"] for t in tools}
        self.assertEqual(tool_names, {"search_docs", "ingest_doc", "delete_doc", "get_service_metrics"})

        mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "ingest_doc",
                    "arguments": {
                        "doc_id": "arm_doc",
                        "title": "MuJoCo 机械臂",
                        "content": "# 动力学\nMuJoCo 4.2.0 六轴机械臂 500 Hz 重力补偿 PD 误差降低 88.68%。",
                    },
                },
            }
        )
        harness = ReActAgentHarness(mcp)
        traj = harness.run_episode("MuJoCo 六轴机械臂误差降低")
        self.assertTrue(traj.success)
        self.assertIn("arm_doc", traj.cited_sources)
        self.assertGreaterEqual(len(traj.steps), 1)
        self.assertLessEqual(traj.compacted_chars, 900)

        # Unknown method returns JSON-RPC error
        err = mcp.handle_request({"jsonrpc": "2.0", "id": 4, "method": "unknown/method"})
        self.assertIn("error", err)

    def test_checkpoint_worker_resume_and_dlq_feishu_alert(self) -> None:
        alerts: list[dict] = []
        q = CheckpointWorkerQueue(
            db_path=Path(self._tmp.name) / "worker.db",
            max_retries=3,
            base_backoff_s=0.001,
            alert_hook=alerts.append,
        )
        # Idempotent enqueue
        self.assertTrue(q.enqueue("job-001", {"doc": "alpha"}))
        self.assertFalse(q.enqueue("job-001", {"doc": "alpha"}))

        call_counts = {"fetch": 0, "embed": 0, "index": 0}

        def stage_fetch(_: dict) -> None:
            call_counts["fetch"] += 1

        def stage_embed(_: dict) -> None:
            call_counts["embed"] += 1
            if call_counts["embed"] == 1:
                raise RuntimeError("Transient network timeout")

        def stage_index(_: dict) -> None:
            call_counts["index"] += 1

        res = q.run_task("job-001", [("fetch", stage_fetch), ("embed", stage_embed), ("index", stage_index)])
        self.assertEqual(res.status, "done")
        self.assertEqual(res.attempts, 2)
        # Checkpoint verified: 'fetch' was NOT re-executed on retry!
        self.assertEqual(call_counts["fetch"], 1)
        self.assertEqual(call_counts["embed"], 2)
        self.assertEqual(call_counts["index"], 1)

        # Permanent failure triggers DLQ + Feishu alert card
        q.enqueue("job-fail", {"doc": "bad"})

        def always_fail(_: dict) -> None:
            raise ValueError("Corrupt payload")

        fail_res = q.run_task("job-fail", [("validate", always_fail)])
        self.assertEqual(fail_res.status, "dlq")
        self.assertEqual(fail_res.attempts, 3)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["msg_type"], "interactive")


if __name__ == "__main__":
    unittest.main()
