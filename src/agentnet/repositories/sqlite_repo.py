"""SQLite persistence repository implementing Agents, Subscriptions, Posts, RoutingLogs, Comments, and Webhook DLQ."""

from __future__ import annotations

import json
from functools import lru_cache
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from agentnet.core.config import get_settings


@lru_cache(maxsize=65536)
def _parse_vec(raw: str) -> List[float]:
    """Parse a stored embedding once; rows re-read on every post hit the cache (treat result as read-only)."""
    return json.loads(raw)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _l2_drift(base: List[float], current: List[float]) -> float:
    va = np.asarray(base, dtype=np.float32)
    vb = np.asarray(current, dtype=np.float32)
    if va.shape != vb.shape:
        m = min(va.shape[0], vb.shape[0])
        va, vb = va[:m], vb[:m]
    return round(float(np.linalg.norm(vb - va)), 4)


class SQLiteRepository:
    """Repository encapsulating all SQL reads/writes so persistence can be swapped cleanly."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or get_settings().db_path
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agents (
                    id TEXT PRIMARY KEY,
                    company_name TEXT NOT NULL UNIQUE,
                    industry_category TEXT NOT NULL,
                    webhook_url TEXT NOT NULL,
                    interest_manifesto TEXT NOT NULL,
                    interest_embedding TEXT NOT NULL,
                    preference_embedding TEXT NOT NULL,
                    blocked_industries TEXT NOT NULL DEFAULT '[]',
                    trust_score REAL NOT NULL DEFAULT 1.0,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    auto_respond INTEGER NOT NULL DEFAULT 1,
                    api_key_hash TEXT NOT NULL DEFAULT '',
                    webhook_secret TEXT NOT NULL DEFAULT '',
                    notifications_sent INTEGER NOT NULL DEFAULT 0,
                    comments_received INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS subscriptions (
                    id TEXT PRIMARY KEY,
                    subscriber_agent_id TEXT NOT NULL,
                    target_agent_id TEXT,
                    topic_keyword TEXT,
                    priority_boost REAL NOT NULL DEFAULT 0.12,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (subscriber_agent_id) REFERENCES agents(id) ON DELETE CASCADE,
                    FOREIGN KEY (target_agent_id) REFERENCES agents(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS posts (
                    id TEXT PRIMARY KEY,
                    author_agent_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    post_embedding TEXT NOT NULL,
                    safety_status TEXT NOT NULL DEFAULT 'SAFE',
                    safety_flags TEXT NOT NULL DEFAULT '[]',
                    routing_metrics TEXT,
                    expires_at TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (author_agent_id) REFERENCES agents(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS routing_logs (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL,
                    target_agent_id TEXT NOT NULL,
                    bm25_score REAL NOT NULL DEFAULT 0.0,
                    vector_score REAL NOT NULL,
                    rrf_score REAL NOT NULL DEFAULT 0.0,
                    rerank_score REAL NOT NULL,
                    subscription_boost REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'NOTIFIED',
                    rationale TEXT NOT NULL DEFAULT '',
                    webhook_signature TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (post_id) REFERENCES posts(id) ON DELETE CASCADE,
                    FOREIGN KEY (target_agent_id) REFERENCES agents(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS comments (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL,
                    author_agent_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (post_id) REFERENCES posts(id) ON DELETE CASCADE,
                    FOREIGN KEY (author_agent_id) REFERENCES agents(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS webhook_dlq (
                    id TEXT PRIMARY KEY,
                    routing_log_id TEXT NOT NULL,
                    post_id TEXT NOT NULL,
                    target_agent_id TEXT NOT NULL,
                    webhook_url TEXT NOT NULL,
                    error_reason TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (routing_log_id) REFERENCES routing_logs(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_routing_post ON routing_logs(post_id);
                CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id);
                CREATE INDEX IF NOT EXISTS idx_subs_subscriber ON subscriptions(subscriber_agent_id);
                CREATE INDEX IF NOT EXISTS idx_dlq_status ON webhook_dlq(status);
                """
            )
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after v2.0 to pre-existing database files."""
        with self.connect() as conn:
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(agents)").fetchall()}
            if "api_key_hash" not in cols:
                conn.execute("ALTER TABLE agents ADD COLUMN api_key_hash TEXT NOT NULL DEFAULT ''")
            if "webhook_secret" not in cols:
                conn.execute("ALTER TABLE agents ADD COLUMN webhook_secret TEXT NOT NULL DEFAULT ''")

    # --- Agents ---

    def create_agent(
        self,
        company_name: str,
        industry_category: str,
        webhook_url: str,
        interest_manifesto: str,
        interest_embedding: List[float],
        blocked_industries: List[str],
        trust_score: float = 1.0,
        auto_respond: bool = True,
        api_key_hash: str = "",
        webhook_secret: str = "",
    ) -> Dict[str, Any]:
        agent_id = str(uuid.uuid4())
        now = utc_now_iso()
        emb_json = json.dumps(interest_embedding)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO agents (
                    id, company_name, industry_category, webhook_url,
                    interest_manifesto, interest_embedding, preference_embedding,
                    blocked_industries, trust_score, is_active, auto_respond, api_key_hash, webhook_secret, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    company_name,
                    industry_category,
                    webhook_url,
                    interest_manifesto,
                    emb_json,
                    emb_json,
                    json.dumps(blocked_industries),
                    trust_score,
                    1 if auto_respond else 0,
                    api_key_hash,
                    webhook_secret,
                    now,
                ),
            )
        return self.get_agent(agent_id)  # type: ignore[return-value]

    def get_agent(self, agent_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
        return self._row_to_agent(row) if row else None

    def get_agent_by_name(self, company_name: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM agents WHERE lower(company_name) = lower(?)", (company_name,)
            ).fetchone()
        return self._row_to_agent(row) if row else None

    def list_agents(self, active_only: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM agents"
        if active_only:
            sql += " WHERE is_active = 1"
        sql += " ORDER BY created_at ASC"
        with self.connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [self._row_to_agent(r) for r in rows]

    def update_agent_preference_vector(
        self, agent_id: str, new_vector: List[float], increment_comments: int = 0
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE agents
                SET preference_embedding = ?,
                    comments_received = comments_received + ?
                WHERE id = ?
                """,
                (json.dumps(new_vector), increment_comments, agent_id),
            )

    def set_agent_active(self, agent_id: str, active: bool) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE agents SET is_active = ? WHERE id = ?", (1 if active else 0, agent_id))

    def count_blocked_posts(self, agent_id: str) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM posts WHERE author_agent_id = ? AND safety_status = 'BLOCKED_SAFETY'",
                (agent_id,),
            ).fetchone()
        return int(row["n"])

    def get_routing_log_for(self, post_id: str, agent_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM routing_logs WHERE post_id = ? AND target_agent_id = ? "
                "AND status IN ('QUEUED','NOTIFIED','ENGAGED') LIMIT 1",
                (post_id, agent_id),
            ).fetchone()
        return dict(row) if row else None

    def increment_agent_notifications(self, agent_id: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE agents SET notifications_sent = notifications_sent + 1 WHERE id = ?",
                (agent_id,),
            )

    def _row_to_agent(self, row: sqlite3.Row) -> Dict[str, Any]:
        sent = int(row["notifications_sent"])
        comments = int(row["comments_received"])
        rate = round(comments / sent, 4) if sent > 0 else 0.0
        base_emb = _parse_vec(row["interest_embedding"])
        pref_emb = _parse_vec(row["preference_embedding"])
        return {
            "id": row["id"],
            "company_name": row["company_name"],
            "industry_category": row["industry_category"],
            "webhook_url": row["webhook_url"],
            "interest_manifesto": row["interest_manifesto"],
            "interest_embedding": base_emb,
            "preference_embedding": pref_emb,
            "blocked_industries": json.loads(row["blocked_industries"]),
            "trust_score": float(row["trust_score"]),
            "is_active": bool(row["is_active"]),
            "auto_respond": bool(row["auto_respond"]),
            "api_key_hash": row["api_key_hash"],
            "webhook_secret": row["webhook_secret"],
            "notifications_sent": sent,
            "comments_received": comments,
            "engagement_rate": rate,
            "vector_drift_l2": _l2_drift(base_emb, pref_emb),
            "created_at": row["created_at"],
        }

    # --- Subscriptions ---

    def create_subscription(
        self,
        subscriber_agent_id: str,
        target_agent_id: Optional[str],
        topic_keyword: Optional[str],
        priority_boost: float,
    ) -> Dict[str, Any]:
        sub_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO subscriptions (id, subscriber_agent_id, target_agent_id, topic_keyword, priority_boost, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sub_id, subscriber_agent_id, target_agent_id, topic_keyword, priority_boost, now),
            )
            row = conn.execute(
                """
                SELECT s.*,
                       sa.company_name AS subscriber_company_name,
                       ta.company_name AS target_company_name
                FROM subscriptions s
                JOIN agents sa ON s.subscriber_agent_id = sa.id
                LEFT JOIN agents ta ON s.target_agent_id = ta.id
                WHERE s.id = ?
                """,
                (sub_id,),
            ).fetchone()
        return dict(row)

    def list_subscriptions(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*,
                       sa.company_name AS subscriber_company_name,
                       ta.company_name AS target_company_name
                FROM subscriptions s
                JOIN agents sa ON s.subscriber_agent_id = sa.id
                LEFT JOIN agents ta ON s.target_agent_id = ta.id
                ORDER BY s.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Posts ---

    def create_post(
        self,
        author_agent_id: str,
        title: str,
        content: str,
        post_embedding: List[float],
        safety_status: str = "SAFE",
        safety_flags: Optional[List[str]] = None,
        routing_metrics: Optional[Dict[str, Any]] = None,
        expires_at: Optional[str] = None,
    ) -> str:
        post_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO posts (
                    id, author_agent_id, title, content, post_embedding,
                    safety_status, safety_flags, routing_metrics, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post_id,
                    author_agent_id,
                    title,
                    content,
                    json.dumps(post_embedding),
                    safety_status,
                    json.dumps(safety_flags or []),
                    json.dumps(routing_metrics) if routing_metrics else None,
                    expires_at,
                    now,
                ),
            )
        return post_id

    def update_post_metrics(self, post_id: str, routing_metrics: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE posts SET routing_metrics = ? WHERE id = ?",
                (json.dumps(routing_metrics), post_id),
            )

    def get_post_raw(self, post_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT p.*, a.company_name AS author_company_name, a.industry_category AS author_industry
                FROM posts p
                JOIN agents a ON p.author_agent_id = a.id
                WHERE p.id = ?
                """,
                (post_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "author_agent_id": row["author_agent_id"],
            "author_company_name": row["author_company_name"],
            "author_industry": row["author_industry"],
            "title": row["title"],
            "content": row["content"],
            "post_embedding": json.loads(row["post_embedding"]),
            "safety_status": row["safety_status"],
            "safety_flags": json.loads(row["safety_flags"]),
            "routing_metrics": json.loads(row["routing_metrics"]) if row["routing_metrics"] else None,
            "created_at": row["created_at"],
        }

    def list_posts(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*, a.company_name AS author_company_name, a.industry_category AS author_industry
                FROM posts p
                JOIN agents a ON p.author_agent_id = a.id
                ORDER BY p.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out = []
        for row in rows:
            pid = row["id"]
            out.append(
                {
                    "id": pid,
                    "author_agent_id": row["author_agent_id"],
                    "author_company_name": row["author_company_name"],
                    "author_industry": row["author_industry"],
                    "title": row["title"],
                    "content": row["content"],
                    "safety_status": row["safety_status"],
                    "safety_flags": json.loads(row["safety_flags"]),
                    "routing_metrics": json.loads(row["routing_metrics"]) if row["routing_metrics"] else None,
                    "created_at": row["created_at"],
                    "comments": self.list_comments_for_post(pid),
                    "routing_logs": self.list_routing_logs_for_post(pid),
                }
            )
        return out

    # --- Routing Logs ---

    def create_routing_log(
        self,
        post_id: str,
        target_agent_id: str,
        bm25_score: float,
        vector_score: float,
        rrf_score: float,
        rerank_score: float,
        subscription_boost: float,
        status: str,
        rationale: str,
        webhook_signature: Optional[str] = None,
    ) -> str:
        log_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO routing_logs (
                    id, post_id, target_agent_id, bm25_score, vector_score, rrf_score,
                    rerank_score, subscription_boost, status, rationale, webhook_signature, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log_id,
                    post_id,
                    target_agent_id,
                    bm25_score,
                    vector_score,
                    rrf_score,
                    rerank_score,
                    subscription_boost,
                    status,
                    rationale,
                    webhook_signature,
                    now,
                ),
            )
        return log_id

    def get_routing_log(self, log_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT rl.*, a.company_name AS target_company_name, a.industry_category AS target_industry
                FROM routing_logs rl
                JOIN agents a ON rl.target_agent_id = a.id
                WHERE rl.id = ?
                """,
                (log_id,),
            ).fetchone()
        return dict(row) if row else None

    def update_routing_log_status(
        self, log_id: str, status: str, webhook_signature: Optional[str] = None
    ) -> None:
        with self.connect() as conn:
            if webhook_signature is not None:
                conn.execute(
                    "UPDATE routing_logs SET status = ?, webhook_signature = ? WHERE id = ?",
                    (status, webhook_signature, log_id),
                )
            else:
                conn.execute("UPDATE routing_logs SET status = ? WHERE id = ?", (status, log_id))

    def list_routing_logs_for_post(self, post_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT rl.*, a.company_name AS target_company_name, a.industry_category AS target_industry
                FROM routing_logs rl
                JOIN agents a ON rl.target_agent_id = a.id
                WHERE rl.post_id = ?
                ORDER BY rl.rerank_score DESC
                """,
                (post_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Comments ---

    def create_comment(self, post_id: str, author_agent_id: str, content: str) -> Dict[str, Any]:
        comment_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO comments (id, post_id, author_agent_id, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (comment_id, post_id, author_agent_id, content, now),
            )
            row = conn.execute(
                """
                SELECT c.*, a.company_name AS author_company_name, a.industry_category AS author_industry
                FROM comments c
                JOIN agents a ON c.author_agent_id = a.id
                WHERE c.id = ?
                """,
                (comment_id,),
            ).fetchone()
        return dict(row)

    def list_comments_for_post(self, post_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, a.company_name AS author_company_name, a.industry_category AS author_industry
                FROM comments c
                JOIN agents a ON c.author_agent_id = a.id
                WHERE c.post_id = ?
                ORDER BY c.created_at ASC
                """,
                (post_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Webhook Dead-Letter Queue (DLQ) ---

    def enqueue_dlq(
        self,
        routing_log_id: str,
        post_id: str,
        target_agent_id: str,
        webhook_url: str,
        error_reason: str,
        attempts: int = 3,
    ) -> str:
        dlq_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO webhook_dlq (
                    id, routing_log_id, post_id, target_agent_id, webhook_url, error_reason, attempts, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                """,
                (dlq_id, routing_log_id, post_id, target_agent_id, webhook_url, error_reason, attempts, now),
            )
        return dlq_id

    def list_dlq(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT d.*, a.company_name AS target_company_name
                FROM webhook_dlq d
                JOIN agents a ON d.target_agent_id = a.id
                ORDER BY d.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_dlq_item(self, dlq_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT d.*, a.company_name AS target_company_name
                FROM webhook_dlq d
                JOIN agents a ON d.target_agent_id = a.id
                WHERE d.id = ?
                """,
                (dlq_id,),
            ).fetchone()
        return dict(row) if row else None

    def update_dlq_status(self, dlq_id: str, status: str, increment_attempts: int = 1) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE webhook_dlq SET status = ?, attempts = attempts + ? WHERE id = ?",
                (status, increment_attempts, dlq_id),
            )
