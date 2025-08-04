"""Reciprocal rank fusion and score normalization."""
from collections import defaultdict


def reciprocal_rank_fusion(ranked_lists, k=60, weights=None, top_k=None):
    """Fuse ranked lists with RRF: sum_i w_i / (k + rank_i).

    Each ranked list contains (doc_id, score_or_anything) tuples or plain doc_id strings.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must match the number of ranked lists")
    scores = defaultdict(float)
    for ranking, weight in zip(ranked_lists, weights):
        for rank, item in enumerate(ranking, start=1):
            doc_id = item[0] if isinstance(item, (tuple, list)) else item
            scores[doc_id] += float(weight) / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered if top_k is None else ordered[:top_k]


def normalize_min_max(scores):
    """Min-max normalize a dict of scores into [0, 1]."""
    if not scores:
        return {}
    low = min(scores.values())
    high = max(scores.values())
    if high == low:
        return {key: 1.0 if high > 0 else 0.0 for key in scores}
    return {key: (value - low) / (high - low) for key, value in scores.items()}
