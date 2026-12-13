"""Dense semantic embedding engine (Gemini/OpenAI API + B2B concept-cluster hybrid fallback) and Rocchio vector shifting."""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Sequence, Tuple

import httpx
import numpy as np

from agentnet.core.config import get_settings

CONCEPT_LEXICONS: List[Tuple[str, List[str]]] = [
    ("food_delivery", ["swiggy", "zomato", "food", "delivery", "deliveries", "restaurant", "dining", "meal", "order", "orders", "biryani", "cafe"]),
    ("payments_upi", ["upi", "payment", "payments", "cashback", "wallet", "phonepe", "paytm", "razorpay", "checkout", "merchant", "fintech", "pay", "cred"]),
    ("cards_banking", ["card", "cards", "credit", "debit", "bank", "hdfc", "emi", "reward", "rewards", "cred", "lounge", "points", "loan", "loans", "financing"]),
    ("festive_promo", ["diwali", "festive", "festival", "sale", "offer", "offers", "discount", "discounts", "promo", "promotion", "cashback", "flat", "off", "deal", "deals"]),
    ("ecommerce_retail", ["flipkart", "amazon", "ecommerce", "e-commerce", "shopping", "retail", "marketplace", "electronics", "smartphone", "smartphones", "big billion", "great indian"]),
    ("grocery_qcommerce", ["grocery", "groceries", "bigbasket", "blinkit", "instamart", "supermarket", "fresh", "essentials", "quick commerce", "household"]),
    ("beauty_fashion", ["nykaa", "beauty", "cosmetics", "skincare", "fashion", "apparel", "lifestyle", "makeup", "luxury"]),
    ("automotive_ev", ["bajaj", "auto", "scooter", "scooters", "bike", "motorcycle", "vehicle", "car", "ola electric", "ev", "electric", "mobility", "two-wheeler", "chetak", "battery"]),
    ("ev_charging", ["charging", "fast-charging", "fast charging", "charger", "ather", "battery swapping", "charging stations", "energy"]),
    ("travel_airlines", ["indigo", "flight", "flights", "airline", "airlines", "travel", "airport", "ticket", "tickets", "domestic", "international", "vacation", "flyers"]),
    ("hotels_hospitality", ["hotel", "hotels", "makemytrip", "stay", "staycation", "resort", "resorts", "booking", "holiday", "trip", "tourism", "hospitality"]),
    ("b2b_saas_infra", ["saas", "cloud", "api", "gateway", "settlement", "pos", "enterprise", "merchant", "b2b", "infrastructure", "webhook"]),
    ("insurance_protection", ["insurance", "policy", "claim", "coverage", "protection", "warranty", "roadside", "acko"]),
]

CONCEPT_SYNERGY: Dict[str, List[Tuple[str, float]]] = {
    "food_delivery": [("payments_upi", 0.88), ("cards_banking", 0.85), ("festive_promo", 0.50)],
    "ecommerce_retail": [("payments_upi", 0.88), ("cards_banking", 0.90), ("festive_promo", 0.55)],
    "grocery_qcommerce": [("payments_upi", 0.85), ("cards_banking", 0.78), ("food_delivery", 0.45)],
    "beauty_fashion": [("payments_upi", 0.80), ("cards_banking", 0.82), ("ecommerce_retail", 0.50)],
    "automotive_ev": [("ev_charging", 0.95), ("insurance_protection", 0.92), ("cards_banking", 0.82)],
    "travel_airlines": [("hotels_hospitality", 0.95), ("cards_banking", 0.88), ("insurance_protection", 0.84)],
    "hotels_hospitality": [("travel_airlines", 0.95), ("cards_banking", 0.88)],
    "payments_upi": [("food_delivery", 0.65), ("ecommerce_retail", 0.70), ("b2b_saas_infra", 0.65)],
    "cards_banking": [("travel_airlines", 0.65), ("ecommerce_retail", 0.70), ("food_delivery", 0.65), ("hotels_hospitality", 0.65)],
}

LOCAL_DIM = 128
HASH_OFFSET = 32
HASH_DIM = LOCAL_DIM - HASH_OFFSET


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())


def extract_concepts(text: str) -> Dict[str, float]:
    lower = text.lower()
    tokens = set(_tokenize(lower))
    scores: Dict[str, float] = {}
    for name, keywords in CONCEPT_LEXICONS:
        hits = 0
        for kw in keywords:
            if " " in kw:
                if kw in lower:
                    hits += 2
            elif kw in tokens:
                hits += 1
        if hits > 0:
            scores[name] = min(1.0, 0.55 + 0.15 * hits)
    return scores


def _local_hybrid_embedding(text: str, expand_synergy: bool = False) -> List[float]:
    vec = np.zeros(LOCAL_DIM, dtype=np.float32)
    concept_index = {name: i for i, (name, _) in enumerate(CONCEPT_LEXICONS)}
    active_concepts = extract_concepts(text)

    for cname, weight in active_concepts.items():
        idx = concept_index[cname]
        vec[idx] += weight * 2.5
        if expand_synergy and cname in CONCEPT_SYNERGY:
            for partner_concept, syn_w in CONCEPT_SYNERGY[cname]:
                p_idx = concept_index[partner_concept]
                vec[p_idx] += weight * syn_w * 2.1

    tokens = _tokenize(text)
    grams = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    for g in grams:
        h = int(hashlib.blake2b(g.encode("utf-8"), digest_size=4).hexdigest(), 16)
        bucket = HASH_OFFSET + (h % HASH_DIM)
        sign = 1.0 if (h & 1) == 0 else -1.0
        vec[bucket] += sign * 0.14

    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec = vec / norm
    return [round(float(x), 6) for x in vec.tolist()]


async def embed_text(text: str, is_post: bool = False) -> List[float]:
    cfg = get_settings()
    if cfg.openai_api_key:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {cfg.openai_api_key}"},
                    json={"model": "text-embedding-3-small", "input": text},
                )
                resp.raise_for_status()
                return resp.json()["data"][0]["embedding"]
        except Exception:
            pass

    if cfg.gemini_api_key:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"text-embedding-004:embedContent?key={cfg.gemini_api_key}"
            )
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(url, json={"content": {"parts": [{"text": text}]}})
                resp.raise_for_status()
                return resp.json()["embedding"]["values"]
        except Exception:
            pass

    return _local_hybrid_embedding(text, expand_synergy=is_post)


def embed_text_sync(text: str, is_post: bool = False) -> List[float]:
    return _local_hybrid_embedding(text, expand_synergy=is_post)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.shape != vb.shape:
        m = min(va.shape[0], vb.shape[0])
        va, vb = va[:m], vb[:m]
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-9:
        return 0.0
    return max(0.0, min(1.0, float(np.dot(va, vb) / denom)))


def shift_preference_vector(
    current_vec: Sequence[float],
    post_vec: Sequence[float],
    direction: float,
    learning_rate: float,
) -> Tuple[List[float], float]:
    """Rocchio-style closed-loop preference vector update with L2 normalization."""
    vc = np.asarray(current_vec, dtype=np.float32)
    vp = np.asarray(post_vec, dtype=np.float32)
    if vc.shape != vp.shape:
        m = min(vc.shape[0], vp.shape[0])
        vc, vp = vc[:m], vp[:m]
    updated = vc + (direction * learning_rate) * vp
    norm = float(np.linalg.norm(updated))
    if norm > 1e-9:
        updated = updated / norm
    return [round(float(x), 6) for x in updated.tolist()], round(float(np.linalg.norm(updated - vc)), 5)
