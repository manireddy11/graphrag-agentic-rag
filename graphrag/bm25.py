"""Okapi BM25 keyword retrieval."""
import math
from collections import Counter

from .text import content_tokens


class BM25Index:
    """In-memory BM25 index over a list of Documents."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_ids = [doc.doc_id for doc in docs]
        self.doc_tokens = {
            doc.doc_id: content_tokens(f"{doc.title} {doc.text}") for doc in docs
        }
        self.doc_len = {doc_id: len(tokens) for doc_id, tokens in self.doc_tokens.items()}
        self.avgdl = sum(self.doc_len.values()) / max(len(self.doc_ids), 1)
        self.term_freqs = {doc_id: Counter(tokens) for doc_id, tokens in self.doc_tokens.items()}
        self.doc_freqs = Counter()
        for tokens in self.doc_tokens.values():
            self.doc_freqs.update(set(tokens))
        total = len(self.doc_ids)
        self.idf = {
            term: math.log(1.0 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in self.doc_freqs.items()
        }

    def score(self, query, doc_id):
        """BM25 score for one query/document pair."""
        terms = set(content_tokens(query))
        freqs = self.term_freqs[doc_id]
        length = self.doc_len[doc_id]
        norm = self.k1 * (1.0 - self.b + self.b * length / max(self.avgdl, 1e-9))
        total = 0.0
        for term in terms:
            freq = freqs.get(term, 0)
            if not freq:
                continue
            total += self.idf[term] * freq * (self.k1 + 1.0) / (freq + norm)
        return total

    def search(self, query, top_k=5):
        """Return [(doc_id, score), ...] sorted by descending score."""
        scored = []
        for doc_id in self.doc_ids:
            value = self.score(query, doc_id)
            if value > 0.0:
                scored.append((doc_id, value))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
