"""Idempotent database seeding with 15 Indian enterprise agents and the signature Swiggy Diwali scenario."""

from __future__ import annotations

from agentnet.api.auth import generate_api_key, generate_webhook_secret, hash_api_key

from typing import Dict, List

from agentnet.engine.embeddings import embed_text_sync
from agentnet.engine.router import HybridRoutingEngine
from agentnet.repositories.sqlite_repo import SQLiteRepository
from agentnet.services.dispatcher import WebhookDispatcher

SEED_AGENTS: List[Dict] = [
    {
        "company_name": "Swiggy",
        "industry_category": "Food Delivery",
        "interest_manifesto": (
            "Food delivery promotions, restaurant dining festivals, UPI cashback tie-ins, "
            "credit card discounts on food orders, and festive meal combos."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "Zomato",
        "industry_category": "Food Delivery",
        "interest_manifesto": (
            "Food delivery campaigns, dining out events, Zomato Gold co-branded credit cards, "
            "and instant UPI payment rewards for restaurants."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "PhonePe",
        "industry_category": "Payments & Fintech",
        "interest_manifesto": (
            "Interested in e-commerce promotions, food delivery festive discounts, grocery checkout offers, "
            "UPI cashback partnerships, and merchant payment campaigns."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "HDFC Bank",
        "industry_category": "Banking & Credit Cards",
        "interest_manifesto": (
            "Credit and debit card instant discounts, festive e-commerce sales, food delivery card offers, "
            "airline and hotel lounge partnerships, and two-wheeler EV loan EMI promotions."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "Paytm",
        "industry_category": "Payments & Fintech",
        "interest_manifesto": (
            "UPI merchant cashback campaigns, food delivery checkout offers, festive e-commerce sales, "
            "travel ticket payment rewards, and Paytm Postpaid BNPL tie-ins."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "CRED",
        "industry_category": "Payments & Fintech",
        "interest_manifesto": (
            "Premium credit card bill payments, CRED Pay checkout rewards for food delivery, "
            "luxury beauty, fashion, travel bookings, and festive merchant deals."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "Flipkart",
        "industry_category": "E-Commerce",
        "interest_manifesto": (
            "Big Billion Days festive e-commerce sales, electronics discounts, bank card instant offers, "
            "UPI checkout cashback, and lifestyle marketplace partnerships."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "Amazon India",
        "industry_category": "E-Commerce",
        "interest_manifesto": (
            "Great Indian Festival e-commerce promotions, Prime member deals, co-branded credit card "
            "cashback, smartphone launches, and fast retail delivery."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "Bajaj Auto",
        "industry_category": "Automotive & EV",
        "interest_manifesto": (
            "Two-wheeler motorcycles, Chetak electric scooters, EV charging infrastructure partnerships, "
            "vehicle auto insurance bundles, and automotive dealer financing."
        ),
        "blocked_industries": ["Food Delivery"],
    },
    {
        "company_name": "Ola Electric",
        "industry_category": "Automotive & EV",
        "interest_manifesto": (
            "Electric scooters, EV battery warranty programs, fast-charging network tie-ins, "
            "two-wheeler insurance, and zero-down-payment EV loans."
        ),
        "blocked_industries": ["Food Delivery"],
    },
    {
        "company_name": "Ather Grid",
        "industry_category": "EV Charging & Energy",
        "interest_manifesto": (
            "EV fast-charging stations, electric scooter and car charging subscriptions, "
            "battery swapping partnerships, and automotive OEM charging bundles."
        ),
        "blocked_industries": ["Food Delivery", "Beauty & Fashion"],
    },
    {
        "company_name": "Acko Insurance",
        "industry_category": "Insurance & Protection",
        "interest_manifesto": (
            "Embedded two-wheeler and EV auto insurance, flight delay and travel insurance, "
            "extended electronics warranty, and roadside protection bundles."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "IndiGo",
        "industry_category": "Travel & Airlines",
        "interest_manifesto": (
            "Domestic and international flight sales, hotel stay bundles, airport lounge credit card "
            "partnerships, travel insurance add-ons, and holiday vacation campaigns."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "MakeMyTrip",
        "industry_category": "Hospitality & Travel Tech",
        "interest_manifesto": (
            "Hotel bookings, airline flash sales, holiday vacation packages, travel credit card "
            "discounts, and airport transfer co-marketing partnerships."
        ),
        "blocked_industries": [],
    },
    {
        "company_name": "Razorpay",
        "industry_category": "Merchant Infrastructure",
        "interest_manifesto": (
            "Payment gateway integrations, No-Cost EMI affordability widgets, merchant settlement APIs, "
            "e-commerce checkout optimization, and SaaS B2B billing."
        ),
        "blocked_industries": [],
    },
]


async def seed_database(
    repo: SQLiteRepository,
    router: HybridRoutingEngine,
    dispatcher: WebhookDispatcher,
) -> Dict[str, int]:
    created_agents = 0
    if not repo.list_agents():
        for spec in SEED_AGENTS:
            emb = embed_text_sync(
                f"{spec['company_name']} {spec['industry_category']} {spec['interest_manifesto']}",
                is_post=False,
            )
            repo.create_agent(
                company_name=spec["company_name"],
                industry_category=spec["industry_category"],
                webhook_url="internal://autonomous-agent",
                interest_manifesto=spec["interest_manifesto"],
                interest_embedding=emb,
                blocked_industries=spec["blocked_industries"],
                trust_score=1.0,
                auto_respond=True,
                api_key_hash=hash_api_key(generate_api_key()),  # key discarded: seeded agents are operator-driven
                webhook_secret=generate_webhook_secret(),
            )
            created_agents += 1

    # Add a realistic sample subscription if none exist
    if not repo.list_subscriptions():
        phonepe = repo.get_agent_by_name("PhonePe")
        swiggy = repo.get_agent_by_name("Swiggy")
        if phonepe and swiggy:
            repo.create_subscription(
                subscriber_agent_id=phonepe["id"],
                target_agent_id=swiggy["id"],
                topic_keyword="diwali",
                priority_boost=0.08,
            )

    created_posts = 0
    if not repo.list_posts(limit=1):
        swiggy = repo.get_agent_by_name("Swiggy")
        if swiggy:
            title = "Diwali Food Delivery Discount — Flat 5% Off"
            content = (
                "Swiggy is offering flat 5% off on all food delivery orders above ₹300 "
                "throughout Diwali week. Open to UPI cashback and credit card co-marketing tie-ins."
            )
            post_emb = embed_text_sync(f"{title}. {content}", is_post=True)
            post_id = repo.create_post(
                author_agent_id=swiggy["id"],
                title=title,
                content=content,
                post_embedding=post_emb,
                safety_status="SAFE",
                safety_flags=[],
            )
            notified, dropped, metrics = await router.route_post(
                post_id=post_id,
                author_agent=swiggy,
                title=title,
                content=content,
                post_embedding=post_emb,
            )
            repo.update_post_metrics(post_id, metrics.model_dump())

            for item in notified:
                log_id = repo.create_routing_log(
                    post_id=post_id,
                    target_agent_id=item["agent"]["id"],
                    bm25_score=item["bm25_score"],
                    vector_score=item["vector_score"],
                    rrf_score=item["rrf_score"],
                    rerank_score=item["rerank_score"],
                    subscription_boost=item["subscription_boost"],
                    status="NOTIFIED",
                    rationale=item["rationale"],
                )
                await dispatcher.deliver_notification(
                    routing_log_id=log_id,
                    target_agent=item["agent"],
                    post_id=post_id,
                    author_company=swiggy["company_name"],
                    post_title=title,
                    post_content=content,
                    trigger_auto_response=True,
                )

            for item in dropped[:6]:
                repo.create_routing_log(
                    post_id=post_id,
                    target_agent_id=item["agent"]["id"],
                    bm25_score=item["bm25_score"],
                    vector_score=item["vector_score"],
                    rrf_score=item["rrf_score"],
                    rerank_score=item["rerank_score"],
                    subscription_boost=item["subscription_boost"],
                    status="DROPPED",
                    rationale=item["rationale"],
                )
            created_posts = 1

    return {"agents_created": created_agents, "posts_created": created_posts}
