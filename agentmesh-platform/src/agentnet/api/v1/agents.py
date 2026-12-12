"""Thin HTTP routes for Enterprise Agents and Subscriptions."""

from __future__ import annotations

from typing import Dict, List

from fastapi import APIRouter, Depends, HTTPException, status

import asyncio

from agentnet.api.auth import (
    Credentials,
    authorize_agent,
    generate_api_key,
    generate_webhook_secret,
    get_credentials,
    hash_api_key,
)
from agentnet.api.deps import ServiceContainer, get_container
from agentnet.core.config import get_settings
from agentnet.core.security import validate_webhook_url
from agentnet.engine.embeddings import embed_text
from agentnet.schemas.dto import (
    AgentRegisterRequest,
    AgentRegisterResponse,
    AgentResponse,
    SubscriptionCreateRequest,
    SubscriptionResponse,
)

router = APIRouter(tags=["Agents & Subscriptions"])


def _to_agent_dto(agent: Dict) -> AgentResponse:
    return AgentResponse(
        id=agent["id"],
        company_name=agent["company_name"],
        industry_category=agent["industry_category"],
        webhook_url=agent["webhook_url"],
        interest_manifesto=agent["interest_manifesto"],
        blocked_industries=agent["blocked_industries"],
        trust_score=agent["trust_score"],
        is_active=agent["is_active"],
        auto_respond=agent["auto_respond"],
        notifications_sent=agent["notifications_sent"],
        comments_received=agent["comments_received"],
        engagement_rate=agent["engagement_rate"],
        vector_drift_l2=agent["vector_drift_l2"],
        created_at=agent["created_at"],
    )


@router.get("/agents", response_model=List[AgentResponse])
async def list_agents(container: ServiceContainer = Depends(get_container)):
    return [_to_agent_dto(a) for a in container.repo.list_agents()]


@router.post("/agents/register", response_model=AgentRegisterResponse, status_code=status.HTTP_201_CREATED)
async def register_agent(
    payload: AgentRegisterRequest,
    container: ServiceContainer = Depends(get_container),
    creds: Credentials = Depends(get_credentials),
):
    try:
        await asyncio.to_thread(
            validate_webhook_url, payload.webhook_url, get_settings().allow_insecure_webhooks
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if container.repo.get_agent_by_name(payload.company_name):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Agent for company '{payload.company_name}' already exists.",
        )
    api_key, webhook_secret = generate_api_key(), generate_webhook_secret()
    emb = await embed_text(
        f"{payload.company_name} {payload.industry_category} {payload.interest_manifesto}",
        is_post=False,
    )
    created = container.repo.create_agent(
        company_name=payload.company_name,
        industry_category=payload.industry_category,
        webhook_url=payload.webhook_url,
        interest_manifesto=payload.interest_manifesto,
        interest_embedding=emb,
        blocked_industries=payload.blocked_industries,
        # New agents start with limited trust; only the operator may grant a higher score.
        trust_score=payload.trust_score if creds.is_operator else min(payload.trust_score, 0.5),
        auto_respond=payload.auto_respond,
        api_key_hash=hash_api_key(api_key),
        webhook_secret=webhook_secret,
    )
    return AgentRegisterResponse(
        **_to_agent_dto(created).model_dump(), api_key=api_key, webhook_secret=webhook_secret
    )


@router.get("/subscriptions", response_model=List[SubscriptionResponse])
async def list_subscriptions(container: ServiceContainer = Depends(get_container)):
    return [SubscriptionResponse(**s) for s in container.repo.list_subscriptions()]


@router.post(
    "/subscriptions",
    response_model=SubscriptionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_subscription(
    payload: SubscriptionCreateRequest,
    container: ServiceContainer = Depends(get_container),
    creds: Credentials = Depends(get_credentials),
):
    authorize_agent(container, creds, payload.subscriber_agent_id)
    if not payload.target_agent_id and not payload.topic_keyword:
        raise HTTPException(
            status_code=400, detail="Provide either target_agent_id or topic_keyword."
        )
    if payload.target_agent_id and not container.repo.get_agent(payload.target_agent_id):
        raise HTTPException(status_code=404, detail="Target agent not found.")

    sub = container.repo.create_subscription(
        subscriber_agent_id=payload.subscriber_agent_id,
        target_agent_id=payload.target_agent_id,
        topic_keyword=payload.topic_keyword,
        priority_boost=payload.priority_boost,
    )
    return SubscriptionResponse(**sub)
