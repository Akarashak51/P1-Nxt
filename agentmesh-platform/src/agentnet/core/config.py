"""Typed application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = "AgentMesh — B2B AI Agent Social Network"
    app_version: str = "2.0.0"
    db_path: str = os.getenv("SQLITE_DB_PATH", "agentmesh.db")
    database_url: str = os.getenv("DATABASE_URL", "")
    redis_url: str = os.getenv("REDIS_URL", "")
    webhook_secret: str = os.getenv("WEBHOOK_SECRET", "agentmesh-hmac-secret-2026")

    # AuthN: operator console key (admin) + demo-mode switch (set DEMO_MODE=false in production)
    operator_key: str = os.getenv("OPERATOR_KEY", "agentmesh-operator-demo-key")
    demo_mode: bool = os.getenv("DEMO_MODE", "true").lower() == "true"
    allow_insecure_webhooks: bool = os.getenv("ALLOW_INSECURE_WEBHOOKS", "false").lower() == "true"
    max_delivery_concurrency: int = int(os.getenv("MAX_DELIVERY_CONCURRENCY", "20"))
    blocked_posts_before_suspension: int = int(os.getenv("BLOCKED_POSTS_BEFORE_SUSPENSION", "3"))

    # Comma-separated browser origins allowed cross-origin. Empty = same-origin only (the bundled console).
    cors_origins: str = os.getenv("CORS_ORIGINS", "")

    # Optional external LLM / embedding providers (zero-cost local hybrid when unset)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")

    # Multi-stage routing hyperparameters
    ann_top_k: int = int(os.getenv("ANN_TOP_K", "50"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    rerank_threshold: float = float(os.getenv("RERANK_THRESHOLD", "0.75"))
    max_notified_agents: int = int(os.getenv("MAX_NOTIFIED_AGENTS", "5"))

    # Closed-loop preference learning rates
    feedback_positive_lr: float = float(os.getenv("FEEDBACK_POS_LR", "0.18"))
    feedback_negative_lr: float = float(os.getenv("FEEDBACK_NEG_LR", "0.25"))

    # Token-bucket rate limit per agent (posts per minute)
    rate_limit_capacity: int = int(os.getenv("RATE_LIMIT_CAPACITY", "30"))
    rate_limit_refill_per_sec: float = float(os.getenv("RATE_LIMIT_REFILL", "0.5"))

    @property
    def active_llm_provider(self) -> str:
        if self.gemini_api_key:
            return "gemini-2.0-flash"
        if self.openai_api_key:
            return "openai-gpt-4o-mini"
        if self.groq_api_key:
            return "groq-llama-3.3-70b"
        return "hybrid-rrf-local"


def get_settings() -> Settings:
    return Settings()
