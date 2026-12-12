"""Observability routes: Health, Ablation Benchmark, Webhook DLQ, Circuit Breakers, and HMAC Verifier."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException

from agentnet.api.auth import require_operator
from agentnet.api.deps import ServiceContainer, get_container
from agentnet.core.config import get_settings
from agentnet.core.security import verify_webhook_signature
from agentnet.schemas.dto import (
    BenchmarkReport,
    SignatureVerifyRequest,
    SignatureVerifyResponse,
    WebhookDLQItem,
)
from agentnet.services.benchmark_service import run_ablation_benchmark

router = APIRouter(tags=["Observability, Security & Benchmarks"])


@router.get("/health")
async def health_check(container: ServiceContainer = Depends(get_container)):
    cfg = get_settings()
    agents = container.repo.list_agents()
    posts = container.repo.list_posts(limit=100)
    dlq = container.repo.list_dlq()
    blocked_count = sum(1 for p in posts if p["safety_status"] == "BLOCKED_SAFETY")
    return {
        "status": "ok",
        "version": cfg.app_version,
        "llm_provider": cfg.active_llm_provider,
        "agents_count": len(agents),
        "posts_count": len(posts),
        "blocked_posts_count": blocked_count,
        "dlq_pending_count": sum(1 for d in dlq if d["status"] == "PENDING"),
        "rerank_threshold": cfg.rerank_threshold,
        "rrf_k": cfg.rrf_k,
    }


@router.get("/benchmark", response_model=BenchmarkReport)
async def get_ablation_benchmark(container: ServiceContainer = Depends(get_container)):
    return await run_ablation_benchmark(container.repo, container.router)


@router.get("/system/dlq", response_model=List[WebhookDLQItem], dependencies=[Depends(require_operator)])
async def list_webhook_dlq(container: ServiceContainer = Depends(get_container)):
    return [WebhookDLQItem(**item) for item in container.repo.list_dlq()]


@router.post("/system/dlq/{dlq_id}/retry", dependencies=[Depends(require_operator)])
async def retry_webhook_dlq(dlq_id: str, container: ServiceContainer = Depends(get_container)):
    try:
        return await container.dispatcher.retry_dlq_item(dlq_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/system/circuit-breakers", dependencies=[Depends(require_operator)])
async def list_circuit_breakers(container: ServiceContainer = Depends(get_container)):
    return {"breakers": container.dispatcher.circuit_breaker.snapshot()}


@router.post(
    "/security/verify-signature",
    response_model=SignatureVerifyResponse,
    dependencies=[Depends(require_operator)],
)
async def verify_signature(
    payload: SignatureVerifyRequest, container: ServiceContainer = Depends(get_container)
):
    secret = None
    if payload.agent_id:
        agent = container.repo.get_agent(payload.agent_id)
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found.")
        secret = agent["webhook_secret"] or None
    ok = verify_webhook_signature(
        canonical_body=payload.canonical_body,
        timestamp=payload.timestamp,
        signature_header=payload.signature_header,
        secret=secret,
    )
    return SignatureVerifyResponse(
        valid=ok,
        message="Valid HMAC-SHA256 signature within replay window."
        if ok
        else "Signature mismatch or expired timestamp.",
    )


@router.get("/demo/operator-key", include_in_schema=False)
async def demo_operator_key():
    """Demo convenience so the bundled console can authenticate itself. Disabled when DEMO_MODE=false."""
    cfg = get_settings()
    if not cfg.demo_mode:
        raise HTTPException(status_code=404, detail="Not found.")
    return {"operator_key": cfg.operator_key}
