import math

import pytest

from graphrag.bm25 import BM25Index
from graphrag.corpus import corpus_stats, get_document, load_corpus
from graphrag.embeddings import DenseIndex, HashingEmbedder, cosine_similarity
from graphrag.fusion import normalize_min_max, reciprocal_rank_fusion
from graphrag.rerank import diversify, lexical_rerank
from graphrag.text import content_tokens, sentence_split, stem, tokenize


def test_text_helpers():
    assert tokenize("Aurora Labs' Atlas-2!") == ["aurora", "labs", "atlas", "2"]
    assert content_tokens("Who leads the Atlas team?") == ["lead", "atlas", "team"]
    assert stem("leads") == stem("leading") == stem("lead") == "lead"
    assert stem("rerankers") == stem("reranker") == "rerank"
    assert stem("is") == "is"
    assert sentence_split("Atlas is fast. Beacon monitors it!") == ["Atlas is fast.", "Beacon monitors it!"]
    assert sentence_split("   ") == []


def test_corpus_loading_and_stats():
    docs = load_corpus()
    assert len(docs) == 12
    assert {doc.doc_id for doc in docs} >= {"d1", "d2", "d5", "d7", "d10"}
    assert get_document("d2").title == "Aurora Labs company profile"
    stats = corpus_stats(docs)
    assert stats["documents"] == 12 and stats["tokens"] > 200
    with pytest.raises(KeyError):
        get_document("missing")


def test_bm25_prefers_relevant_documents():
    docs = load_corpus()
    index = BM25Index(docs)
    reranker_hits = index.search("Cobalt reranker model", top_k=3)
    assert reranker_hits[0][0] == "d7"
    alert_hits = index.search("latency alerts", top_k=3)
    assert alert_hits[0][0] == "d4"
    dashboard_hits = index.search("observability dashboard", top_k=3)
    assert dashboard_hits[0][0] == "d3"
    assert index.search("zzzunknownword", top_k=3) == []
    scores = [score for _, score in reranker_hits]
    assert scores == sorted(scores, reverse=True)


def test_hashing_embedder_is_deterministic_and_normalized():
    embedder = HashingEmbedder(dim=128)
    first = embedder.embed("Atlas hybrid retrieval")
    second = embedder.embed("Atlas hybrid retrieval")
    assert first == second and len(first) == 128
    assert abs(math.sqrt(sum(value * value for value in first)) - 1.0) < 1e-9
    assert all(value == 0.0 for value in embedder.embed(""))
    assert abs(cosine_similarity(first, first) - 1.0) < 1e-9
    assert cosine_similarity(first, [0.0] * 128) == 0.0
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


def test_dense_index_returns_positive_hits():
    docs = load_corpus()
    index = DenseIndex(docs)
    hits = index.search("observability latency dashboard Beacon", top_k=4)
    ids = [doc_id for doc_id, _ in hits]
    assert "d3" in ids[:2]
    assert all(score > 0.0 for _, score in hits)
    assert len(index.vectors) == len(docs)


def test_reciprocal_rank_fusion_and_normalization():
    ranked_a = [("a", 5.0), ("b", 4.0)]
    ranked_b = [("b", 0.9), ("c", 0.2)]
    fused = reciprocal_rank_fusion([ranked_a, ranked_b], k=60)
    assert [doc_id for doc_id, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert reciprocal_rank_fusion([["a", "b"], ["c"]], k=0, top_k=2)[0][0] == "a"
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([ranked_a], weights=[1.0, 2.0])
    assert normalize_min_max({"a": 2.0, "b": 4.0}) == {"a": 0.0, "b": 1.0}
    assert normalize_min_max({"a": 3.0, "b": 3.0}) == {"a": 1.0, "b": 1.0}
    assert normalize_min_max({}) == {}


def test_lexical_rerank_and_diversity():
    docs = load_corpus()
    candidates = [("d1", 0.01), ("d7", 0.02), ("d2", 0.03), ("d4", 0.015)]
    reranked = lexical_rerank("Cobalt reranker Atlas", candidates, docs, top_k=3)
    assert reranked[0][0] == "d7"
    assert [score for _, score in reranked] == sorted((score for _, score in reranked), reverse=True)
    assert lexical_rerank("Atlas", [("missing", 1.0)], docs) == []
    selected = diversify("Atlas Beacon", [(doc_id, 1.0) for doc_id, _ in candidates], docs, top_k=2)
    assert len(selected) == 2 and len({doc_id for doc_id, _ in selected}) == 2
