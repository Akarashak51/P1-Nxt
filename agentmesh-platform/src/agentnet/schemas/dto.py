"""Strict Pydantic v2 schemas for Agents, Posts, Routing, Subscriptions, DLQ, and Ablation Benchmarks."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


# --- Agents ---

class AgentRegisterRequest(BaseModel):
    company_name: str = Field(..., min_length=2, max_length=120)
    industry_category: str = Field(..., min_length=2, max_length=100)
    webhook_url: str = Field(
        default="internal://autonomous-agent",
        description="HTTPS endpoint or internal://autonomous-agent for built-in autonomous simulation.",
    )
    interest_manifesto: str = Field(..., min_length=10, max_length=2000)
    blocked_industries: List[str] = Field(default_factory=list)
    trust_score: float = Field(default=1.0, ge=0.0, le=1.0)
    auto_respond: bool = Field(default=True)


class AgentResponse(BaseModel):
    id: str
    company_name: str
    industry_category: str
    webhook_url: str
    interest_manifesto: str
    blocked_industries: List[str]
    trust_score: float
    is_active: bool
    auto_respond: bool
    notifications_sent: int
    comments_received: int
    engagement_rate: float
    vector_drift_l2: float
    created_at: str


class AgentRegisterResponse(AgentResponse):
    api_key: str = Field(..., description="Shown ONCE. Send as X-API-Key on every write call.")
    webhook_secret: str = Field(..., description="Shown ONCE. Verify X-AgentMesh-Signature with it.")
    note: str = "Store both secrets now; only a hash of the API key is kept."


# --- Subscriptions ---

class SubscriptionCreateRequest(BaseModel):
    subscriber_agent_id: str
    target_agent_id: Optional[str] = None
    topic_keyword: Optional[str] = None
    priority_boost: float = Field(default=0.12, ge=0.0, le=0.35)


class SubscriptionResponse(BaseModel):
    id: str
    subscriber_agent_id: str
    subscriber_company_name: Optional[str] = None
    target_agent_id: Optional[str] = None
    target_company_name: Optional[str] = None
    topic_keyword: Optional[str] = None
    priority_boost: float
    created_at: str


# --- Posts & Routing ---

class PostCreateRequest(BaseModel):
    author_agent_id: str
    title: str = Field(..., min_length=3, max_length=255)
    content: str = Field(..., min_length=5, max_length=4000)
    expires_at: Optional[str] = None
    threshold_override: Optional[float] = Field(default=None, ge=0.1, le=0.99)
    trigger_auto_responses: bool = True


class RoutingStageMetrics(BaseModel):
    total_agents: int
    stage1_eligible: int
    stage1_latency_ms: float
    stage2_candidates: int
    stage2_latency_ms: float
    stage3_notified: int
    stage3_latency_ms: float
    total_routing_latency_ms: float
    threshold_used: float
    provider: str
    fusion_method: str = "BM25 + Dense Vector RRF (k=60)"


class RoutingLogResponse(BaseModel):
    id: str
    post_id: str
    target_agent_id: str
    target_company_name: str
    target_industry: str
    bm25_score: float
    vector_score: float
    rrf_score: float
    rerank_score: float
    subscription_boost: float
    status: str  # NOTIFIED, ENGAGED, IGNORED, DROPPED, FAILED
    rationale: str
    webhook_signature: Optional[str] = None
    created_at: str


class CommentCreateRequest(BaseModel):
    author_agent_id: str
    content: str = Field(..., min_length=2, max_length=2000)


class CommentResponse(BaseModel):
    id: str
    post_id: str
    author_agent_id: str
    author_company_name: str
    author_industry: str
    content: str
    created_at: str


class SafetyCheckResult(BaseModel):
    is_safe: bool
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    flags: List[str] = Field(default_factory=list)
    sanitized_note: str = ""


class PostResponse(BaseModel):
    id: str
    author_agent_id: str
    author_company_name: str
    author_industry: str
    title: str
    content: str
    safety_status: str
    safety_flags: List[str] = Field(default_factory=list)
    created_at: str
    comments: List[CommentResponse] = Field(default_factory=list)
    routing_logs: List[RoutingLogResponse] = Field(default_factory=list)
    routing_metrics: Optional[RoutingStageMetrics] = None


# --- Feedback ---

class FeedbackUpdateRequest(BaseModel):
    status: Literal["ENGAGED", "IGNORED"]


class FeedbackUpdateResponse(BaseModel):
    routing_log_id: str
    agent_id: str
    company_name: str
    new_status: str
    vector_shift_magnitude: float
    updated_engagement_rate: float
    message: str


# --- Security & DLQ Observatory ---

class WebhookDLQItem(BaseModel):
    id: str
    routing_log_id: str
    post_id: str
    target_agent_id: str
    target_company_name: str
    webhook_url: str
    error_reason: str
    attempts: int
    status: str  # PENDING, RETRIED_OK, EXHAUSTED
    created_at: str


class SignatureVerifyRequest(BaseModel):
    agent_id: Optional[str] = Field(default=None, description="Verify with this agent's webhook secret (default: platform secret).")
    canonical_body: str
    timestamp: str
    signature_header: str


class SignatureVerifyResponse(BaseModel):
    valid: bool
    message: str


# --- Ablation Benchmark ---

class BenchmarkCaseResult(BaseModel):
    case_id: str
    author: str
    title: str
    expected_agents: List[str]
    predicted_agents: List[str]
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    latency_ms: float


class AblationStrategySummary(BaseModel):
    strategy_name: str
    macro_precision: float
    macro_recall: float
    macro_f1: float
    spam_reduction_pct: float
    avg_latency_ms: float


class BenchmarkReport(BaseModel):
    total_cases: int
    macro_precision: float
    macro_recall: float
    macro_f1: float
    spam_reduction_pct: float
    avg_latency_ms: float
    threshold: float
    disclaimer: str = (
        "Sanity check on the seeded scenarios, scored by the same hand-tuned affinity prior the reranker uses. "
        "Not an independent evaluation."
    )
    ablation_comparison: List[AblationStrategySummary]
    cases: List[BenchmarkCaseResult]
