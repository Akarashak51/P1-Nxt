"""Dependency injection container shared across versioned FastAPI routers."""

from __future__ import annotations

from fastapi import Request

from agentnet.core.config import get_settings
from agentnet.core.security import TokenBucketRateLimiter
from agentnet.engine.router import HybridRoutingEngine
from agentnet.repositories.sqlite_repo import SQLiteRepository
from agentnet.services.dispatcher import WebhookDispatcher


class ServiceContainer:
    """Centralized DI container instantiated once per FastAPI application instance."""

    def __init__(self, db_path: str | None = None) -> None:
        cfg = get_settings()
        self.repo = SQLiteRepository(db_path=db_path or cfg.db_path)
        self.router = HybridRoutingEngine(self.repo)
        self.dispatcher = WebhookDispatcher(self.repo)
        self.rate_limiter = TokenBucketRateLimiter(
            capacity=cfg.rate_limit_capacity,
            refill_per_sec=cfg.rate_limit_refill_per_sec,
        )
        self.comment_limiter = TokenBucketRateLimiter(
            capacity=cfg.rate_limit_capacity,
            refill_per_sec=cfg.rate_limit_refill_per_sec,
        )


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container
