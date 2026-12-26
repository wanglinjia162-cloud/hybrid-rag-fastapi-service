"""Automated FastAPI + SQLite API integration tests for Bilingual Hybrid RAG Service."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api_server import create_app


class TestRAGApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_rag.db"
        self.client = TestClient(create_app(db_path=self.db_path))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_health_and_empty_stats(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

        s = self.client.get("/stats").json()
        self.assertEqual(s["documents"], 0)
        self.assertEqual(s["total_queries"], 0)

    def test_ingest_search_all_modes_and_sqlite_persistence(self) -> None:
        docs = [
            {
                "doc_id": "arm_sim",
                "title": "MuJoCo 机械臂",
                "content": "# 控制实测\nMuJoCo 4.2.0 六轴机械臂 500 Hz 重力补偿 PD 误差降幅 88.68%，DLS-IK 均值误差 0.0259 mm。",
            },
            {
                "doc_id": "ros_nav",
                "title": "ROS 导航避障",
                "content": "# 基准评测\n差速移动机器人 A* 提速 4.84x，向量化 DWA 控制频率 120.5 Hz，20 组动态障碍 100% 零碰撞。",
            },
        ]
        for d in docs:
            res = self.client.post("/documents", json=d)
            self.assertEqual(res.status_code, 201)

        # Verify listing
        listed = self.client.get("/documents").json()["documents"]
        self.assertEqual(len(listed), 2)

        # Verify all 3 retrieval modes
        for mode in ("bm25", "vector", "hybrid_rrf"):
            res = self.client.post("/search", json={"query": "MuJoCo 六轴机械臂 88.68%", "mode": mode, "top_k": 2})
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertGreaterEqual(len(body["hits"]), 1)
            self.assertEqual(body["hits"][0]["source"], "arm_sim")

        # Verify persistence across fresh app restart on same SQLite DB
        restarted = TestClient(create_app(db_path=self.db_path))
        res2 = restarted.post("/search", json={"query": "DWA 120.5 Hz 零碰撞", "mode": "hybrid_rrf", "top_k": 2})
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.json()["hits"][0]["source"], "ros_nav")

        # Verify query telemetry logged in SQLite
        stats = restarted.get("/stats").json()
        self.assertEqual(stats["documents"], 2)
        self.assertEqual(stats["total_queries"], 4)

    def test_delete_validation_and_404(self) -> None:
        self.client.post(
            "/documents",
            json={"doc_id": "tmp_doc", "title": "Temp", "content": "# Section\nTemporary engineering note for deletion test."},
        )
        d_ok = self.client.delete("/documents/tmp_doc")
        self.assertEqual(d_ok.status_code, 200)
        self.assertEqual(d_ok.json()["remaining_chunks"], 0)

        d_404 = self.client.delete("/documents/nonexistent")
        self.assertEqual(d_404.status_code, 404)

        bad_req = self.client.post("/search", json={"query": "PX4", "mode": "invalid_mode"})
        self.assertEqual(bad_req.status_code, 422)


if __name__ == "__main__":
    unittest.main()
