"""Ablation Benchmark Service comparing BM25 Only, Dense Vector Only, Hybrid RRF, and Full 3-Stage Pipeline."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from typing import Dict, List, Set

from agentnet.core.config import get_settings
from agentnet.engine.bm25 import compute_bm25_scores, reciprocal_rank_fusion
from agentnet.engine.embeddings import cosine_similarity, embed_text_sync
from agentnet.engine.router import HybridRoutingEngine
from agentnet.repositories.sqlite_repo import SQLiteRepository
from agentnet.schemas.dto import (
    AblationStrategySummary,
    BenchmarkCaseResult,
    BenchmarkReport,
)

BENCHMARK_CASES: List[Dict] = [
    {
        "case_id": "BM-01",
        "author": "Swiggy",
        "title": "Diwali Food Delivery 5% Off",
        "content": "5% off all food deliveries on Diwali week for orders above ₹300.",
        "expected": ["PhonePe", "HDFC Bank", "Paytm", "CRED"],
    },
    {
        "case_id": "BM-02",
        "author": "Flipkart",
        "title": "Big Billion Days Smartphone & Electronics Sale",
        "content": "Massive festive e-commerce sale on smartphones and electronics with instant bank offers and UPI checkout.",
        "expected": ["HDFC Bank", "PhonePe", "Paytm", "CRED"],
    },
    {
        "case_id": "BM-03",
        "author": "IndiGo",
        "title": "Winter Holiday Domestic Flight Flash Sale",
        "content": "Flat 20% off domestic flight tickets for winter vacation travel and airport lounge passengers.",
        "expected": ["MakeMyTrip", "HDFC Bank", "Acko Insurance"],
    },
    {
        "case_id": "BM-04",
        "author": "Bajaj Auto",
        "title": "New Chetak Electric Scooter Festive Launch",
        "content": "Launching the next-gen Chetak EV scooter with fast charging and dealer financing across 50 cities.",
        "expected": ["Ather Grid", "Acko Insurance", "HDFC Bank"],
    },
    {
        "case_id": "BM-05",
        "author": "MakeMyTrip",
        "title": "Luxury Resort & Hotel Staycation Festival",
        "content": "Up to 35% off premium hotels and holiday resorts for weekend getaways and flight+hotel bundles.",
        "expected": ["IndiGo", "HDFC Bank"],
    },
    {
        "case_id": "BM-06",
        "author": "Ola Electric",
        "title": "S1 Pro EV Battery Warranty & Zero Down Payment",
        "content": "Special electric scooter launch offer with 8-year battery warranty, auto insurance, and EV loan EMI.",
        "expected": ["Ather Grid", "Acko Insurance", "HDFC Bank"],
    },
]


def _score_predictions(expected: Set[str], predicted: Set[str]) -> tuple[float, float]:
    tp = len(expected & predicted)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return p, r


def _evaluate_ablation_baseline(
    repo: SQLiteRepository, strategy: str
) -> AblationStrategySummary:
    """Evaluates single-stage retrieval baselines (BM25, Dense Vector, Hybrid RRF) at top-4 cutoff."""
    all_agents = repo.list_agents(active_only=True)
    ps, rs, lats = [], [], []
    total_possible, total_pred = 0, 0

    for case in BENCHMARK_CASES:
        author = repo.get_agent_by_name(case["author"])
        if not author:
            continue
        t0 = time.perf_counter()
        eligible = [a for a in all_agents if a["id"] != author["id"]]
        query = f"{case['title']}. {case['content']}"
        post_emb = embed_text_sync(query, is_post=True)

        bm25 = compute_bm25_scores(
            query, [(a["id"], f"{a['company_name']} {a['industry_category']} {a['interest_manifesto']}") for a in eligible]
        )
        vec = {a["id"]: cosine_similarity(post_emb, a["preference_embedding"]) for a in eligible}
        id_to_name = {a["id"]: a["company_name"] for a in eligible}

        if strategy == "bm25_only":
            ranked = sorted(bm25.keys(), key=lambda i: bm25[i], reverse=True)
            chosen = [id_to_name[i] for i in ranked[:4] if bm25[i] >= 0.30]
        elif strategy == "dense_only":
            ranked = sorted(vec.keys(), key=lambda i: vec[i], reverse=True)
            chosen = [id_to_name[i] for i in ranked[:4] if vec[i] >= 0.55]
        else:  # hybrid_rrf_only
            r1 = sorted(bm25.keys(), key=lambda i: bm25[i], reverse=True)
            r2 = sorted(vec.keys(), key=lambda i: vec[i], reverse=True)
            rrf = reciprocal_rank_fusion([r2, r1], k=60)
            ranked = sorted(rrf.keys(), key=lambda i: rrf[i], reverse=True)
            chosen = [id_to_name[i] for i in ranked[:4]]

        lats.append((time.perf_counter() - t0) * 1000)
        p, r = _score_predictions(set(case["expected"]), set(chosen))
        ps.append(p)
        rs.append(r)
        total_possible += max(1, len(eligible))
        total_pred += len(chosen)

    n = max(1, len(ps))
    mp = round(sum(ps) / n, 4)
    mr = round(sum(rs) / n, 4)
    f1 = round((2 * mp * mr) / (mp + mr), 4) if (mp + mr) > 0 else 0.0
    label_map = {
        "bm25_only": "1. BM25 Lexical Only (Baseline)",
        "dense_only": "2. Dense Vector Only (Bi-Encoder)",
        "hybrid_rrf_only": "3. Hybrid BM25 + Vector RRF (No Reranker)",
    }
    return AblationStrategySummary(
        strategy_name=label_map[strategy],
        macro_precision=mp,
        macro_recall=mr,
        macro_f1=f1,
        spam_reduction_pct=round((1.0 - total_pred / max(1, total_possible)) * 100.0, 2),
        avg_latency_ms=round(sum(lats) / n, 3),
    )


async def run_ablation_benchmark(
    repo: SQLiteRepository, router: HybridRoutingEngine
) -> BenchmarkReport:
    cfg = get_settings()
    case_results: List[BenchmarkCaseResult] = []
    total_agents = len(repo.list_agents(active_only=True))
    total_possible = 0
    total_actual = 0

    for case in BENCHMARK_CASES:
        author = repo.get_agent_by_name(case["author"])
        if not author:
            continue
        post_emb = embed_text_sync(f"{case['title']}. {case['content']}", is_post=True)
        notified, _, metrics = await router.route_post(
            post_id=f"bench-{case['case_id']}",
            author_agent=author,
            title=case["title"],
            content=case["content"],
            post_embedding=post_emb,
        )
        predicted = [item["agent"]["company_name"] for item in notified]
        exp_set, pred_set = set(case["expected"]), set(predicted)
        tp = len(exp_set & pred_set)
        fp = len(pred_set - exp_set)
        fn = len(exp_set - pred_set)
        p = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
        r = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0

        total_possible += max(1, total_agents - 1)
        total_actual += len(predicted)

        case_results.append(
            BenchmarkCaseResult(
                case_id=case["case_id"],
                author=case["author"],
                title=case["title"],
                expected_agents=case["expected"],
                predicted_agents=predicted,
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
                precision=p,
                recall=r,
                latency_ms=metrics.total_routing_latency_ms,
            )
        )

    n = max(1, len(case_results))
    mp = round(sum(c.precision for c in case_results) / n, 4)
    mr = round(sum(c.recall for c in case_results) / n, 4)
    f1 = round((2 * mp * mr) / (mp + mr), 4) if (mp + mr) > 0 else 0.0
    avg_lat = round(sum(c.latency_ms for c in case_results) / n, 3)
    spam_red = round((1.0 - total_actual / max(1, total_possible)) * 100.0, 2)

    ablation = [
        _evaluate_ablation_baseline(repo, "bm25_only"),
        _evaluate_ablation_baseline(repo, "dense_only"),
        _evaluate_ablation_baseline(repo, "hybrid_rrf_only"),
        AblationStrategySummary(
            strategy_name="4. Full 3-Stage (SQL + RRF + Reranker)",
            macro_precision=mp,
            macro_recall=mr,
            macro_f1=f1,
            spam_reduction_pct=spam_red,
            avg_latency_ms=avg_lat,
        ),
    ]

    return BenchmarkReport(
        total_cases=len(case_results),
        macro_precision=mp,
        macro_recall=mr,
        macro_f1=f1,
        spam_reduction_pct=spam_red,
        avg_latency_ms=avg_lat,
        threshold=cfg.rerank_threshold,
        ablation_comparison=ablation,
        cases=case_results,
    )


if __name__ == "__main__":
    from agentnet.services.dispatcher import WebhookDispatcher
    from agentnet.services.seed_service import seed_database

    async def _cli() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteRepository(os.path.join(tmp, "bench.db"))
            router = HybridRoutingEngine(repo)
            dispatcher = WebhookDispatcher(repo)
            await seed_database(repo, router, dispatcher)
            report = await run_ablation_benchmark(repo, router)
            print(json.dumps(report.model_dump(), indent=2))

    asyncio.run(_cli())
