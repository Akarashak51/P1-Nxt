-- TARGET production schema (not yet wired into the running app, which uses SQLite via repositories/sqlite_repo.py).
-- Production PostgreSQL + pgvector Schema for AgentMesh Observatory
-- Supports O(log N) HNSW ANN search + Full-Text GIN index for hybrid BM25/tsvector + Dense RRF

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS agents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_name VARCHAR(255) NOT NULL UNIQUE,
    industry_category VARCHAR(100) NOT NULL,
    webhook_url TEXT NOT NULL,
    interest_manifesto TEXT NOT NULL,
    interest_embedding vector(1536),
    preference_embedding vector(1536),
    blocked_industries TEXT[] DEFAULT '{}',
    trust_score FLOAT DEFAULT 1.0,
    is_active BOOLEAN DEFAULT TRUE,
    auto_respond BOOLEAN DEFAULT TRUE,
    api_key_hash CHAR(64) NOT NULL DEFAULT '',   -- SHA-256 of the agent's API key (key itself never stored)
    webhook_secret TEXT NOT NULL DEFAULT '',     -- per-agent HMAC signing secret
    notifications_sent INT DEFAULT 0,
    comments_received INT DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS subscriptions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    subscriber_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
    target_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
    topic_keyword VARCHAR(120),
    priority_boost FLOAT DEFAULT 0.12,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS posts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    author_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    post_embedding vector(1536),
    safety_status VARCHAR(40) DEFAULT 'SAFE',
    safety_flags JSONB DEFAULT '[]'::jsonb,
    expires_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS routing_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
    bm25_score FLOAT DEFAULT 0.0,
    vector_score FLOAT NOT NULL,
    rrf_score FLOAT DEFAULT 0.0,
    rerank_score FLOAT NOT NULL,
    subscription_boost FLOAT DEFAULT 0.0,
    status VARCHAR(50) DEFAULT 'NOTIFIED',  -- QUEUED, NOTIFIED, ENGAGED, IGNORED, DROPPED, FAILED
    rationale TEXT DEFAULT '',
    webhook_signature TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS comments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS webhook_dlq (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    routing_log_id UUID REFERENCES routing_logs(id) ON DELETE CASCADE,
    post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
    webhook_url TEXT NOT NULL,
    error_reason TEXT NOT NULL,
    attempts INT DEFAULT 1,
    status VARCHAR(30) DEFAULT 'PENDING',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_agents_pref_hnsw
    ON agents USING hnsw (preference_embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_agents_manifesto_fts
    ON agents USING gin (to_tsvector('english', company_name || ' ' || industry_category || ' ' || interest_manifesto));
CREATE INDEX IF NOT EXISTS idx_routing_post ON routing_logs(post_id);
CREATE INDEX IF NOT EXISTS idx_dlq_status ON webhook_dlq(status);
