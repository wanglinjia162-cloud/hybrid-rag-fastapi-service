"""Automated unit tests for bilingual tokenization, chunking, and Hybrid RRF RAG retrieval."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag_engine import (
    Chunk,
    HybridRAGIndex,
    chunk_fixed,
    chunk_heading_aware,
    strip_frontmatter,
    tokenize_bilingual,
)


class TestHybridRAG(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            Chunk("c1", "vtol.md", "动力学", "LLJ1.0 尾座式矢量涡喷 VTOL 质量 8.1647 kg，推重比 1.87，PX4 8通道混控。"),
            Chunk("c2", "nav.md", "DWA", "差速移动机器人 A* 提速 4.84x，DWA 动态避障控制频率 120.5 Hz，零碰撞。"),
            Chunk("c3", "cv.md", "视觉", "FaceForensics++ 与 Celeb-DF-v2 数据集，PyTorch ResUNet 自注意力，PyQt5 展示。"),
        ]
        self.idx = HybridRAGIndex(self.chunks)

    def test_bilingual_tokenizer_preserves_tech_tokens_and_zh_bigrams(self) -> None:
        toks = tokenize_bilingual("PX4 v1.12.3 尾座矢量")
        self.assertIn("px4", toks)
        self.assertIn("v1.12.3", toks)
        self.assertIn("尾座", toks)
        self.assertIn("矢量", toks)

    def test_strip_frontmatter(self) -> None:
        raw = "---\ntitle: Demo\ndate: 2026-12-22\n---\n# Heading\nBody text."
        self.assertEqual(strip_frontmatter(raw), "# Heading\nBody text.")
        self.assertEqual(strip_frontmatter("Plain body"), "Plain body")

    def test_empty_query_safe(self) -> None:
        res_b, _ = self.idx.search_bm25("", top_k=3)
        res_v, _ = self.idx.search_vector("", top_k=3)
        res_h, _ = self.idx.search_hybrid_rrf("", top_k=3)
        self.assertEqual(len(res_b), 3)
        self.assertEqual(res_v, [])
        self.assertEqual(res_h, [])

    def test_hybrid_rrf_retrieves_exact_target_top1(self) -> None:
        hits, _ = self.idx.search_hybrid_rrf("DWA 控制频率 120.5 Hz", top_k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0][0].chunk_id, "c2")

        hits_cv, _ = self.idx.search_hybrid_rrf("FaceForensics++ PyQt5 ResUNet", top_k=2)
        self.assertEqual(hits_cv[0][0].chunk_id, "c3")

    def test_duplicate_basenames_produce_unique_chunk_ids_and_no_rrf_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a = root / "proj_alpha"
            dir_b = root / "proj_beta"
            dir_a.mkdir()
            dir_b.mkdir()
            f_a = dir_a / "README.md"
            f_b = dir_b / "README.md"
            f_a.write_text(
                "---\ntitle: Alpha\n---\n# 概述\n"
                + ("Alpha 项目实现 PX4 矢量涡喷飞行控制与 Dubins 轨迹跟踪。\n" * 6),
                encoding="utf-8",
            )
            f_b.write_text(
                "---\ntitle: Beta\n---\n# 概述\n"
                + ("Beta 项目实现 ROS 差速移动机器人 A* 与 DWA 动态避障，频率 120.5 Hz。\n" * 6),
                encoding="utf-8",
            )

            fixed = chunk_fixed([f_a, f_b], chunk_chars=120, overlap=20)
            struct = chunk_heading_aware([f_a, f_b], max_chars=120)

            self.assertEqual(len(fixed), len({c.chunk_id for c in fixed}))
            self.assertEqual(len(struct), len({c.chunk_id for c in struct}))
            self.assertGreater(len(struct), 2)

            idx = HybridRAGIndex(struct)
            hits_a, _ = idx.search_hybrid_rrf("PX4 矢量涡喷 Dubins", top_k=2)
            hits_b, _ = idx.search_hybrid_rrf("DWA 动态避障 120.5 Hz", top_k=2)
            self.assertTrue(hits_a[0][0].chunk_id.startswith("proj_alpha/README#"))
            self.assertTrue(hits_b[0][0].chunk_id.startswith("proj_beta/README#"))


if __name__ == "__main__":
    unittest.main()
