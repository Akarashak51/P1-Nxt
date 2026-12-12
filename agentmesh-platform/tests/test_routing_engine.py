"""Unit tests for BM25 lexical scoring, Reciprocal Rank Fusion, and Rocchio vector shifting."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentnet.engine.bm25 import compute_bm25_scores, reciprocal_rank_fusion  # noqa: E402
from agentnet.engine.embeddings import (  # noqa: E402
    cosine_similarity,
    embed_text_sync,
    shift_preference_vector,
)


class TestRetrievalEngine(unittest.TestCase):
    def test_bm25_ranks_exact_domain_terms_highest(self) -> None:
        docs = [
            ("phonepe", "UPI cashback merchant payment food delivery discounts"),
            ("bajaj", "Two-wheeler motorcycles Chetak electric scooter battery"),
        ]
        scores = compute_bm25_scores("Diwali food delivery UPI cashback", docs)
        self.assertGreater(scores["phonepe"], scores["bajaj"])

    def test_reciprocal_rank_fusion_merges_lists(self) -> None:
        rrf = reciprocal_rank_fusion([["A", "B", "C"], ["B", "A", "D"]], k=60)
        self.assertAlmostEqual(rrf["A"], rrf["B"], places=5)
        self.assertGreater(rrf["A"], rrf["C"])

    def test_rocchio_negative_shift_reduces_similarity(self) -> None:
        agent_vec = embed_text_sync("Food delivery UPI cashback credit cards", is_post=False)
        post_vec = embed_text_sync("Swiggy Diwali food delivery 5% off", is_post=True)
        before = cosine_similarity(agent_vec, post_vec)
        shifted, mag = shift_preference_vector(agent_vec, post_vec, direction=-1.0, learning_rate=0.25)
        after = cosine_similarity(shifted, post_vec)
        self.assertGreater(mag, 0.0)
        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()
