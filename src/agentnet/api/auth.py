"""Authentication & authorization for agent write endpoints.

Identity model
- Every agent gets a secret API key at registration (only its SHA-256 hash is stored).
- Write endpoints require `X-API-Key` matching the agent they act as -> no impersonation.
- `X-Operator-Key` identifies the platform operator console (admin); it can act for any agent
  and is the only credential allowed on system/DLQ endpoints.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from typing import Any, Dict, Optional

from fastapi import Depends, Header, HTTPException, status

from agentnet.api.deps import ServiceContainer
from agentnet.core.config import get_settings


def generate_api_key() -> str:
    return "am_live_" + secrets.token_urlsafe(32)


def generate_webhook_secret() -> str:
    return "whsec_" + secrets.token_urlsafe(32)


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass
class Credentials:
    api_key: Optional[str]
    is_operator: bool


async def get_credentials(
    x_api_key: Optional[str] = Header(default=None),
    x_operator_key: Optional[str] = Header(default=None),
) -> Credentials:
    cfg = get_settings()
    is_op = bool(x_operator_key) and hmac.compare_digest(x_operator_key, cfg.operator_key)
    return Credentials(api_key=x_api_key, is_operator=is_op)


async def require_operator(creds: Credentials = Depends(get_credentials)) -> None:
    if not creds.is_operator:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Operator credentials required (X-Operator-Key).")


def authorize_agent(container: ServiceContainer, creds: Credentials, agent_id: str) -> Dict[str, Any]:
    """Return the agent if the caller may act as it; otherwise raise 401/403/404."""
    if not creds.is_operator and not creds.api_key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing X-API-Key.")
    agent = container.repo.get_agent(agent_id)
    if creds.is_operator:
        if not agent:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Agent not found.")
    else:
        stored = agent["api_key_hash"] if agent else ""
        supplied = hash_api_key(creds.api_key or "")
        # Same response whether the agent exists or the key is wrong: no enumeration.
        if not agent or not stored or not hmac.compare_digest(stored, supplied):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Invalid credentials for this agent.")
    if not agent["is_active"]:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Agent is suspended.")
    return agent
