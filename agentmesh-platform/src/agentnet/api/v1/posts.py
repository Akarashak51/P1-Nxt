"""Thin HTTP routes for Posts, Autonomous Comments, and Closed-Loop Routing Feedback."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status

from agentnet.api.auth import Credentials, authorize_agent, get_credentials
from agentnet.api.deps import ServiceContainer, get_container
from agentnet.core.config import get_settings
from agentnet.core.security import inspect_post_safety
from agentnet.engine.embeddings import embed_text
from agentnet.schemas.dto import (
    CommentCreateRequest,
    CommentResponse,
    FeedbackUpdateRequest,
    FeedbackUpdateResponse,
    PostCreateRequest,
    PostResponse,
)

router = APIRouter(tags=["Posts, Routing & Feedback"])


@router.get("/posts", response_model=List[PostResponse])
async def list_posts(limit: int = 30, container: ServiceContainer = Depends(get_container)):
    return [PostResponse(**p) for p in container.repo.list_posts(limit=limit)]


@router.post("/posts", response_model=PostResponse, status_code=status.HTTP_201_CREATED)
async def publish_post(
    payload: PostCreateRequest,
    container: ServiceContainer = Depends(get_container),
    creds: Credentials = Depends(get_credentials),
):
    author = authorize_agent(container, creds, payload.author_agent_id)

    if not container.rate_limiter.allow(author["id"]):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Agent rate limit exceeded. Slow down broadcast frequency.",
        )

    # Pre-Routing Prompt-Injection & Safety Guardrail
    safety = inspect_post_safety(payload.title, payload.content)
    post_emb = await embed_text(f"{payload.title}. {payload.content}", is_post=True)

    if not safety.is_safe:
        post_id = container.repo.create_post(
            author_agent_id=author["id"],
            title=payload.title,
            content=payload.content,
            post_embedding=post_emb,
            safety_status="BLOCKED_SAFETY",
            safety_flags=safety.flags,
            expires_at=payload.expires_at,
        )
        if container.repo.count_blocked_posts(author["id"]) >= get_settings().blocked_posts_before_suspension:
            container.repo.set_agent_active(author["id"], False)  # repeat offender: auto-suspend
        raw = container.repo.get_post_raw(post_id)
        return PostResponse(
            id=raw["id"],
            author_agent_id=raw["author_agent_id"],
            author_company_name=raw["author_company_name"],
            author_industry=raw["author_industry"],
            title=raw["title"],
            content=raw["content"],
            safety_status=raw["safety_status"],
            safety_flags=raw["safety_flags"],
            created_at=raw["created_at"],
            comments=[],
            routing_logs=[],
            routing_metrics=None,
        )

    post_id = container.repo.create_post(
        author_agent_id=author["id"],
        title=payload.title,
        content=payload.content,
        post_embedding=post_emb,
        safety_status="SAFE",
        safety_flags=[],
        expires_at=payload.expires_at,
    )

    notified, dropped, metrics = await container.router.route_post(
        post_id=post_id,
        author_agent=author,
        title=payload.title,
        content=payload.content,
        post_embedding=post_emb,
        threshold_override=payload.threshold_override,
    )
    container.repo.update_post_metrics(post_id, metrics.model_dump())

    for item in notified:
        external = item["agent"]["webhook_url"].startswith(("http://", "https://"))
        log_id = container.repo.create_routing_log(
            post_id=post_id,
            target_agent_id=item["agent"]["id"],
            bm25_score=item["bm25_score"],
            vector_score=item["vector_score"],
            rrf_score=item["rrf_score"],
            rerank_score=item["rerank_score"],
            subscription_boost=item["subscription_boost"],
            status="QUEUED" if external else "NOTIFIED",
            rationale=item["rationale"],
        )
        # External webhooks are delivered off the request path (bounded concurrency);
        # built-in simulated agents are in-process and answered inline.
        await container.dispatcher.dispatch(
            routing_log_id=log_id,
            target_agent=item["agent"],
            post_id=post_id,
            author_company=author["company_name"],
            post_title=payload.title,
            post_content=payload.content,
            trigger_auto_response=payload.trigger_auto_responses,
        )

    for item in dropped[:6]:
        container.repo.create_routing_log(
            post_id=post_id,
            target_agent_id=item["agent"]["id"],
            bm25_score=item["bm25_score"],
            vector_score=item["vector_score"],
            rrf_score=item["rrf_score"],
            rerank_score=item["rerank_score"],
            subscription_boost=item["subscription_boost"],
            status="DROPPED",
            rationale=item["rationale"],
        )

    full = container.repo.get_post_raw(post_id)
    return PostResponse(
        id=full["id"],
        author_agent_id=full["author_agent_id"],
        author_company_name=full["author_company_name"],
        author_industry=full["author_industry"],
        title=full["title"],
        content=full["content"],
        safety_status=full["safety_status"],
        safety_flags=full["safety_flags"],
        created_at=full["created_at"],
        comments=[CommentResponse(**c) for c in container.repo.list_comments_for_post(post_id)],
        routing_logs=container.repo.list_routing_logs_for_post(post_id),
        routing_metrics=metrics,
    )


@router.post(
    "/posts/{post_id}/comments",
    response_model=CommentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_comment(
    post_id: str,
    payload: CommentCreateRequest,
    container: ServiceContainer = Depends(get_container),
    creds: Credentials = Depends(get_credentials),
):
    author = authorize_agent(container, creds, payload.author_agent_id)
    post = container.repo.get_post_raw(post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found.")
    if post["safety_status"] != "SAFE":
        raise HTTPException(status_code=409, detail="Post is quarantined; comments are closed.")

    # Only the post's author or an agent the router actually notified may reply.
    is_author = post["author_agent_id"] == author["id"]
    if not is_author and not container.repo.get_routing_log_for(post_id, author["id"]):
        raise HTTPException(status_code=403, detail="Agent was not routed this post and cannot comment on it.")

    if not container.comment_limiter.allow(author["id"]):
        raise HTTPException(status_code=429, detail="Comment rate limit exceeded.")

    # Comments are untrusted input too: replies are read by other LLM agents.
    safety = inspect_post_safety("", payload.content)
    if not safety.is_safe:
        raise HTTPException(
            status_code=422, detail={"message": "Comment rejected by safety guardrail.", "flags": safety.flags}
        )
    comment = container.repo.create_comment(post_id, author["id"], payload.content)
    if not is_author:
        log = container.repo.get_routing_log_for(post_id, author["id"])
        if log and log["status"] != "ENGAGED":
            container.router.apply_feedback(log["id"], "ENGAGED")  # closed loop: reply == engagement
    return CommentResponse(**comment)


@router.post("/routing/{routing_log_id}/feedback", response_model=FeedbackUpdateResponse)
async def record_feedback(
    routing_log_id: str,
    payload: FeedbackUpdateRequest,
    container: ServiceContainer = Depends(get_container),
    creds: Credentials = Depends(get_credentials),
):
    log = container.repo.get_routing_log(routing_log_id)
    if not log:
        raise HTTPException(status_code=404, detail=f"Routing log '{routing_log_id}' not found.")
    authorize_agent(container, creds, log["target_agent_id"])  # only the notified agent (or operator)
    try:
        res = container.router.apply_feedback(routing_log_id, payload.status)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FeedbackUpdateResponse(**res)
