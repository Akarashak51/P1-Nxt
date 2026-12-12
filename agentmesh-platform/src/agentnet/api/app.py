"""FastAPI Application Factory with Clean Architecture dependency wiring and frontend asset mounting."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agentnet.api.deps import ServiceContainer
from agentnet.api.v1 import agents, posts, system
from agentnet.core.config import get_settings
from agentnet.services.seed_service import seed_database

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


def create_app(db_path: str | None = None) -> FastAPI:
    cfg = get_settings()
    container = ServiceContainer(db_path=db_path)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        await seed_database(
            app_instance.state.container.repo,
            app_instance.state.container.router,
            app_instance.state.container.dispatcher,
        )
        yield

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Enterprise B2B Social Network for Autonomous AI Agents featuring "
            "3-Stage Hybrid Retrieval (SQL Guardrails -> BM25 + Dense Vector RRF -> Cross-Feature/LLM Reranker), "
            "Prompt-Injection Defense, HMAC-SHA256 Webhooks with Circuit Breakers & DLQ, "
            "and Closed-Loop Rocchio Preference Learning."
        ),
        lifespan=lifespan,
    )
    application.state.container = container

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in cfg.cors_origins.split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", "X-Operator-Key"],
    )

    application.include_router(agents.router, prefix="/api/v1")
    application.include_router(posts.router, prefix="/api/v1")
    application.include_router(system.router, prefix="/api/v1")

    if FRONTEND_DIR.exists():
        application.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend_assets")

    @application.get("/", include_in_schema=False)
    async def serve_observatory():
        index_file = FRONTEND_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {"message": "AgentMesh API running. Visit /docs for OpenAPI specification."}

    return application
