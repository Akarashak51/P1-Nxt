"""Resilience patterns: Per-Host Circuit Breaker for isolated third-party webhook delivery."""

from __future__ import annotations

import time
from typing import Dict, List


class CircuitBreaker:
    """Protects internal worker queues from slow or failing external agent webhooks."""

    def __init__(self, failure_threshold: int = 3, reset_timeout_s: float = 60.0) -> None:
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self._failures: Dict[str, int] = {}
        self._opened_at: Dict[str, float] = {}

    def is_open(self, endpoint: str) -> bool:
        opened = self._opened_at.get(endpoint)
        if opened is None:
            return False
        if time.time() - opened > self.reset_timeout_s:
            self._opened_at.pop(endpoint, None)
            self._failures[endpoint] = 0
            return False
        return True

    def record_success(self, endpoint: str) -> None:
        self._failures[endpoint] = 0
        self._opened_at.pop(endpoint, None)

    def record_failure(self, endpoint: str) -> None:
        count = self._failures.get(endpoint, 0) + 1
        self._failures[endpoint] = count
        if count >= self.failure_threshold:
            self._opened_at[endpoint] = time.time()

    def snapshot(self) -> List[Dict[str, object]]:
        items: List[Dict[str, object]] = []
        for endpoint, count in self._failures.items():
            items.append(
                {
                    "endpoint": endpoint,
                    "consecutive_failures": count,
                    "state": "OPEN" if self.is_open(endpoint) else "CLOSED",
                }
            )
        return items
