"""Isolated Webhook Dispatcher with HMAC-SHA256 signing, exponential backoff, Circuit Breaker, and DLQ."""

from __future__ import annotations

import asyncio
from typing import Any, Dict

import httpx

from agentnet.core.config import get_settings
from agentnet.core.resilience import CircuitBreaker
from agentnet.core.security import (
    build_safe_agent_envelope,
    sign_webhook_payload,
    validate_webhook_url,
    verify_webhook_signature,
)
from agentnet.engine.reranker import draft_autonomous_agent_comment
from agentnet.repositories.sqlite_repo import SQLiteRepository


class WebhookDispatcher:
    def __init__(self, repo: SQLiteRepository) -> None:
        self.repo = repo
        self.circuit_breaker = CircuitBreaker(failure_threshold=3, reset_timeout_s=60.0)
        self._sem = asyncio.Semaphore(get_settings().max_delivery_concurrency)
        self._tasks: set[asyncio.Task] = set()

    async def dispatch(self, **kwargs: Any) -> None:
        """Route a notification to the right path.

        External HTTP(S) webhooks are queued as background tasks with bounded concurrency so a slow
        partner can never block the publish request (production: Redis Streams / Celery workers).
        Built-in simulated agents are in-process, so they are answered inline.
        """
        if kwargs["target_agent"]["webhook_url"].startswith(("http://", "https://")):
            task = asyncio.create_task(self._deliver_bounded(**kwargs))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        else:
            await self.deliver_notification(**kwargs)

    async def _deliver_bounded(self, **kwargs: Any) -> None:
        async with self._sem:
            try:
                await self.deliver_notification(**kwargs)
            except Exception as exc:  # never let a worker die silently
                self.repo.update_routing_log_status(kwargs["routing_log_id"], "FAILED")
                self.repo.enqueue_dlq(
                    kwargs["routing_log_id"], kwargs["post_id"], kwargs["target_agent"]["id"],
                    kwargs["target_agent"]["webhook_url"], f"worker_error:{type(exc).__name__}", attempts=0,
                )

    async def drain(self) -> None:
        """Await in-flight deliveries (used by tests and graceful shutdown)."""
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def deliver_notification(
        self,
        routing_log_id: str,
        target_agent: Dict[str, Any],
        post_id: str,
        author_company: str,
        post_title: str,
        post_content: str,
        trigger_auto_response: bool = True,
    ) -> Dict[str, Any]:
        envelope = build_safe_agent_envelope(post_id, author_company, post_title, post_content)
        secret = target_agent.get("webhook_secret") or None  # per-agent signing key
        timestamp, signature, canonical_body = sign_webhook_payload(envelope, secret)
        webhook_url = target_agent["webhook_url"]

        self.repo.increment_agent_notifications(target_agent["id"])

        if webhook_url.startswith("http://") or webhook_url.startswith("https://"):
            # Re-validate at delivery time: DNS may have changed since registration (rebinding).
            try:
                await asyncio.to_thread(
                    validate_webhook_url, webhook_url, get_settings().allow_insecure_webhooks
                )
            except ValueError as exc:
                self.repo.update_routing_log_status(routing_log_id, "FAILED", webhook_signature=signature)
                self.repo.enqueue_dlq(
                    routing_log_id, post_id, target_agent["id"], webhook_url, f"blocked_url:{exc}", attempts=0
                )
                return {"delivered": False, "reason": "blocked_url", "signature": signature}

            if self.circuit_breaker.is_open(webhook_url):
                self.repo.update_routing_log_status(routing_log_id, "FAILED", webhook_signature=signature)
                self.repo.enqueue_dlq(
                    routing_log_id, post_id, target_agent["id"], webhook_url, "circuit_breaker_open", attempts=0
                )
                return {"delivered": False, "reason": "circuit_breaker_open", "signature": signature}

            headers = {
                "Content-Type": "application/json",
                "X-AgentMesh-Timestamp": timestamp,
                "X-AgentMesh-Signature": signature,
            }
            delivered = False
            last_error = "http_delivery_failed"
            for attempt in range(3):
                try:
                    async with httpx.AsyncClient(timeout=3.0) as client:
                        resp = await client.post(webhook_url, content=canonical_body, headers=headers)
                        if resp.status_code < 400:
                            delivered = True
                            self.circuit_breaker.record_success(webhook_url)
                            break
                        last_error = f"http_{resp.status_code}"
                except Exception as exc:
                    last_error = type(exc).__name__
                await asyncio.sleep(0.15 * (2**attempt))

            if not delivered:
                self.circuit_breaker.record_failure(webhook_url)
                self.repo.update_routing_log_status(routing_log_id, "FAILED", webhook_signature=signature)
                self.repo.enqueue_dlq(
                    routing_log_id, post_id, target_agent["id"], webhook_url, last_error, attempts=3
                )
                return {"delivered": False, "reason": last_error, "signature": signature}

            self.repo.update_routing_log_status(routing_log_id, "NOTIFIED", webhook_signature=signature)
            return {"delivered": True, "signature": signature}

        # Internal autonomous enterprise agent simulation: verify HMAC signature strictly before acting
        if not verify_webhook_signature(canonical_body, timestamp, signature, secret):
            self.repo.update_routing_log_status(routing_log_id, "FAILED", webhook_signature=signature)
            self.repo.enqueue_dlq(
                routing_log_id, post_id, target_agent["id"], webhook_url, "invalid_hmac_signature", attempts=1
            )
            return {"delivered": False, "reason": "invalid_hmac_signature", "signature": signature}

        self.repo.update_routing_log_status(routing_log_id, "NOTIFIED", webhook_signature=signature)

        if trigger_auto_response and target_agent.get("auto_respond", True):
            comment_text = await draft_autonomous_agent_comment(
                target_agent=target_agent,
                post_id=post_id,
                author_company=author_company,
                post_title=post_title,
                post_content=post_content,
            )
            self.repo.create_comment(post_id, target_agent["id"], comment_text)
            self.repo.update_routing_log_status(routing_log_id, "ENGAGED", webhook_signature=signature)
            self.repo.update_agent_preference_vector(
                target_agent["id"], target_agent["preference_embedding"], increment_comments=1
            )
            return {"delivered": True, "engaged": True, "signature": signature, "comment": comment_text}

        return {"delivered": True, "engaged": False, "signature": signature}

    async def retry_dlq_item(self, dlq_id: str) -> Dict[str, Any]:
        item = self.repo.get_dlq_item(dlq_id)
        if not item:
            raise KeyError(f"DLQ item '{dlq_id}' not found.")
        post = self.repo.get_post_raw(item["post_id"])
        agent = self.repo.get_agent(item["target_agent_id"])
        if not post or not agent:
            raise KeyError("Associated post or agent no longer exists.")

        envelope = build_safe_agent_envelope(
            post["id"], post["author_company_name"], post["title"], post["content"]
        )
        ts, sig, body = sign_webhook_payload(envelope, agent.get("webhook_secret") or None)
        headers = {
            "Content-Type": "application/json",
            "X-AgentMesh-Timestamp": ts,
            "X-AgentMesh-Signature": sig,
        }
        try:
            if item["webhook_url"].startswith(("http://", "https://")):
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.post(item["webhook_url"], content=body, headers=headers)
                    resp.raise_for_status()
            self.repo.update_dlq_status(dlq_id, "RETRIED_OK", increment_attempts=1)
            self.repo.update_routing_log_status(item["routing_log_id"], "NOTIFIED", webhook_signature=sig)
            return {"id": dlq_id, "status": "RETRIED_OK", "message": "Webhook replay succeeded."}
        except Exception as exc:
            self.repo.update_dlq_status(dlq_id, "EXHAUSTED", increment_attempts=1)
            return {"id": dlq_id, "status": "EXHAUSTED", "message": f"Replay failed: {type(exc).__name__}"}
