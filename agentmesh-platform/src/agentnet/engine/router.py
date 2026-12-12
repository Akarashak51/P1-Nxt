"""3-Stage Hybrid Semantic Relevance Router (SQL Guardrails -> BM25 + Vector RRF -> Reranker Judge)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from agentnet.core.config import get_settings
from agentnet.engine.bm25 import compute_bm25_scores, reciprocal_rank_fusion
from agentnet.engine.embeddings import shift_preference_vector
from agentnet.engine.reranker import rerank_candidates
from agentnet.repositories.sqlite_repo import SQLiteRepository
from agentnet.schemas.dto import RoutingStageMetrics


def _batch_cosine(query: List[float], agents: List[Dict[str, Any]]) -> Dict[str, float]:
    """Cosine similarity of one post vector against all agent vectors in a single matmul."""
    if not agents:
        return {}
    q = np.asarray(query, dtype=np.float32)
    mat = np.asarray([a["preference_embedding"][: q.shape[0]] for a in agents], dtype=np.float32)
    denom = np.linalg.norm(mat, axis=1) * float(np.linalg.norm(q))
    sims = np.where(denom > 1e-9, (mat @ q) / np.maximum(denom, 1e-9), 0.0)
    sims = np.clip(sims, 0.0, 1.0)
    return {a["id"]: round(float(v), 4) for a, v in zip(agents, sims)}


class HybridRoutingEngine:
    """Orchestrates the 3-stage candidate funnel and closed-loop Rocchio feedback updates."""

    def __init__(self, repo: SQLiteRepository) -> None:
        self.repo = repo

    async def route_post(
        self,
        post_id: str,
        author_agent: Dict[str, Any],
        title: str,
        content: str,
        post_embedding: List[float],
        threshold_override: Optional[float] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], RoutingStageMetrics]:
        cfg = get_settings()
        t_start = time.perf_counter()
        threshold = threshold_override if threshold_override is not None else cfg.rerank_threshold

        # --- STAGE 1: Hard SQL Metadata Guardrails ---
        t1 = time.perf_counter()
        all_agents = self.repo.list_agents(active_only=False)
        subscriptions = self.repo.list_subscriptions()

        eligible: List[Dict[str, Any]] = []
        author_id = author_agent["id"]
        author_ind = author_agent["industry_category"].lower()

        for agent in all_agents:
            if not agent["is_active"]:
                continue
            if agent["id"] == author_id:
                continue
            blocked = {b.lower() for b in agent.get("blocked_industries", [])}
            if author_ind in blocked:
                continue
            eligible.append(agent)
        stage1_ms = round((time.perf_counter() - t1) * 1000, 3)

        # Explicit subscription priority boosts
        post_text = f"{title}. {content}"
        post_lower = post_text.lower()
        sub_boosts: Dict[str, float] = {}
        for sub in subscriptions:
            sid = sub["subscriber_agent_id"]
            boost = 0.0
            if sub.get("target_agent_id") == author_id:
                boost = max(boost, float(sub["priority_boost"]))
            kw = sub.get("topic_keyword")
            if kw and kw.lower() in post_lower:
                boost = max(boost, float(sub["priority_boost"]))
            if boost > 0:
                sub_boosts[sid] = max(sub_boosts.get(sid, 0.0), boost)

        # --- STAGE 2: Parallel Hybrid Retrieval (BM25 + Dense Vector) + Reciprocal Rank Fusion ---
        t2 = time.perf_counter()
        bm25_corpus = [
            (a["id"], f"{a['company_name']} {a['industry_category']} {a['interest_manifesto']}")
            for a in eligible
        ]
        bm25_scores = compute_bm25_scores(post_text, bm25_corpus)
        vector_scores = _batch_cosine(post_embedding, eligible)

        bm25_ranked = sorted(bm25_scores.keys(), key=lambda aid: bm25_scores[aid], reverse=True)
        vec_ranked = sorted(
            vector_scores.keys(),
            key=lambda aid: vector_scores[aid] + sub_boosts.get(aid, 0.0),
            reverse=True,
        )
        rrf_scores = reciprocal_rank_fusion([vec_ranked, bm25_ranked], k=cfg.rrf_k)

        agent_map = {a["id"]: a for a in eligible}
        fused_ids = sorted(rrf_scores.keys(), key=lambda aid: rrf_scores[aid], reverse=True)[: cfg.ann_top_k]

        top_k_candidates: List[Dict[str, Any]] = [
            {
                "agent": agent_map[aid],
                "bm25_score": bm25_scores.get(aid, 0.0),
                "vector_score": vector_scores.get(aid, 0.0),
                "rrf_score": rrf_scores.get(aid, 0.0),
                "subscription_boost": round(sub_boosts.get(aid, 0.0), 4),
            }
            for aid in fused_ids
        ]
        stage2_ms = round((time.perf_counter() - t2) * 1000, 3)

        # --- STAGE 3: High-Precision Cross-Feature / LLM Judge Reranker ---
        t3 = time.perf_counter()
        reranked = await rerank_candidates(
            post_author_company=author_agent["company_name"],
            post_author_industry=author_agent["industry_category"],
            post_title=title,
            post_content=content,
            candidates=top_k_candidates,
        )
        stage3_ms = round((time.perf_counter() - t3) * 1000, 3)

        notified: List[Dict[str, Any]] = []
        dropped: List[Dict[str, Any]] = []
        for item in reranked:
            if item["rerank_score"] >= threshold and len(notified) < cfg.max_notified_agents:
                notified.append(item)
            else:
                dropped.append(item)

        total_ms = round((time.perf_counter() - t_start) * 1000, 3)
        metrics = RoutingStageMetrics(
            total_agents=len(all_agents),
            stage1_eligible=len(eligible),
            stage1_latency_ms=stage1_ms,
            stage2_candidates=len(top_k_candidates),
            stage2_latency_ms=stage2_ms,
            stage3_notified=len(notified),
            stage3_latency_ms=stage3_ms,
            total_routing_latency_ms=total_ms,
            threshold_used=threshold,
            provider=cfg.active_llm_provider,
            fusion_method=f"BM25 + Dense Vector RRF (k={cfg.rrf_k})",
        )
        return notified, dropped, metrics

    def apply_feedback(self, routing_log_id: str, new_status: str) -> Dict[str, Any]:
        cfg = get_settings()
        log = self.repo.get_routing_log(routing_log_id)
        if not log:
            raise KeyError(f"Routing log '{routing_log_id}' not found.")

        post = self.repo.get_post_raw(log["post_id"])
        agent = self.repo.get_agent(log["target_agent_id"])
        if not post or not agent:
            raise KeyError("Referenced post or agent not found.")

        if new_status == "ENGAGED":
            new_vec, mag = shift_preference_vector(
                agent["preference_embedding"],
                post["post_embedding"],
                direction=+1.0,
                learning_rate=cfg.feedback_positive_lr,
            )
            inc = 1 if log["status"] != "ENGAGED" else 0
            msg = (
                f"Positive Rocchio reinforcement applied to {agent['company_name']} "
                f"(L2 Δ={mag:.4f}). Similar future posts will rank higher."
            )
        else:
            new_vec, mag = shift_preference_vector(
                agent["preference_embedding"],
                post["post_embedding"],
                direction=-1.0,
                learning_rate=cfg.feedback_negative_lr,
            )
            inc = 0
            msg = (
                f"Negative gradient shift applied to {agent['company_name']} "
                f"(L2 Δ={mag:.4f}). Unengaged topic penalized to prevent spam."
            )

        self.repo.update_agent_preference_vector(agent["id"], new_vec, increment_comments=inc)
        self.repo.update_routing_log_status(routing_log_id, new_status)
        updated = self.repo.get_agent(agent["id"])

        return {
            "routing_log_id": routing_log_id,
            "agent_id": agent["id"],
            "company_name": agent["company_name"],
            "new_status": new_status,
            "vector_shift_magnitude": mag,
            "updated_engagement_rate": updated["engagement_rate"] if updated else 0.0,
            "message": msg,
        }
