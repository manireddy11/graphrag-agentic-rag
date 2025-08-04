"""Lexical reranking and diversity-aware selection."""
from .text import bigrams, content_tokens


def _doc_tokens(doc):
    return content_tokens(f"{doc.title} {doc.text}")


def _doc_map(docs):
    if isinstance(docs, dict):
        return docs
    return {doc.doc_id: doc for doc in docs}


def lexical_rerank(query, candidates, docs, top_k=5):
    """Score candidates with query coverage, title coverage, phrase overlap and prior.

    candidates: list of (doc_id, prior_score) tuples.
    Returns list of (doc_id, rerank_score) sorted descending.
    """
    doc_map = _doc_map(docs)
    q_tokens = content_tokens(query)
    q_set = set(q_tokens)
    q_bigrams = set(bigrams(q_tokens))
    prior = {doc_id: float(score) for doc_id, score in candidates}
    max_prior = max(prior.values()) if prior else 0.0
    scored = []
    seen = set()
    for doc_id, prior_score in candidates:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        doc = doc_map.get(doc_id)
        if doc is None:
            continue
        tokens = _doc_tokens(doc)
        token_set = set(tokens)
        title_set = set(content_tokens(doc.title))
        coverage = len(q_set & token_set) / len(q_set) if q_set else 0.0
        title_coverage = len(q_set & title_set) / len(q_set) if q_set else 0.0
        doc_bigrams = set(bigrams(tokens))
        bigram_coverage = len(q_bigrams & doc_bigrams) / len(q_bigrams) if q_bigrams else 0.0
        if coverage == 0.0 and bigram_coverage == 0.0:
            continue
        prior_norm = float(prior_score) / max_prior if max_prior > 0.0 else 0.0
        score = (
            0.55 * coverage
            + 0.15 * title_coverage
            + 0.15 * bigram_coverage
            + 0.15 * prior_norm
        )
        scored.append((doc_id, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]


def diversify(query, candidates, docs, top_k=5, penalty=0.2):
    """Greedy MMR-style selection penalizing Jaccard overlap with already selected docs."""
    doc_map = _doc_map(docs)
    pool = list(candidates)
    selected = []
    while pool and len(selected) < top_k:
        selected_tokens = set()
        for doc_id, _ in selected:
            if doc_id in doc_map:
                selected_tokens.update(_doc_tokens(doc_map[doc_id]))
        best = None
        best_value = None
        for doc_id, score in pool:
            tokens = set(_doc_tokens(doc_map[doc_id])) if doc_id in doc_map else set()
            union = tokens | selected_tokens
            jaccard = len(tokens & selected_tokens) / len(union) if union else 0.0
            value = float(score) - float(penalty) * jaccard
            if best_value is None or value > best_value or (value == best_value and doc_id < best[0]):
                best_value = value
                best = (doc_id, score)
        selected.append(best)
        pool = [item for item in pool if item[0] != best[0]]
    return selected
