"""From-scratch Okapi BM25 lexical retriever and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "with", "at",
    "by", "is", "are", "from", "all", "our", "your", "this", "that", "up", "as",
}


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def compute_bm25_scores(
    query: str,
    documents: Sequence[Tuple[str, str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> Dict[str, float]:
    """
    Okapi BM25 lexical scoring over candidate agent manifestos.
    Captures exact product names, identifiers, and rare domain keywords.
    Returns {doc_id: normalized_bm25_score in [0, 1]}.
    """
    if not documents:
        return {}

    query_terms = tokenize(query)
    if not query_terms:
        return {doc_id: 0.0 for doc_id, _ in documents}

    tokenized_docs = [(doc_id, tokenize(text)) for doc_id, text in documents]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(toks) for _, toks in tokenized_docs) / max(1, n_docs)

    df: Counter[str] = Counter()
    for _, toks in tokenized_docs:
        for term in set(toks):
            df[term] += 1

    raw_scores: Dict[str, float] = {}
    for doc_id, toks in tokenized_docs:
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            n_q = df.get(term, 0)
            idf = math.log(((n_docs - n_q + 0.5) / (n_q + 0.5)) + 1.0)
            freq = tf[term]
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
        raw_scores[doc_id] = score

    max_score = max(raw_scores.values()) if raw_scores else 0.0
    if max_score <= 1e-9:
        return {doc_id: 0.0 for doc_id, _ in documents}

    return {doc_id: round(val / max_score, 4) for doc_id, val in raw_scores.items()}


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
) -> Dict[str, float]:
    """
    Reciprocal Rank Fusion (Cormack et al.):
        RRF(d) = sum_{r in retrievers} 1 / (k + rank_r(d))
    Combines BM25 lexical rank and Dense Vector rank without requiring brittle score normalization.
    """
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + (1.0 / (k + rank))
    return {item_id: round(val, 6) for item_id, val in scores.items()}
