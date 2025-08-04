"""Hashed dense embeddings and a cosine-similarity vector index."""
import hashlib
import math

from .text import bigrams, content_tokens


class HashingEmbedder:
    """Deterministic signed hashing embedder over word unigrams and bigrams."""

    def __init__(self, dim=256, bigram_weight=0.5):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.bigram_weight = float(bigram_weight)

    def features(self, text):
        tokens = content_tokens(text)
        features = [(token, 1.0) for token in tokens]
        features.extend(("pair:" + a + "_" + b, self.bigram_weight) for a, b in bigrams(tokens))
        return features

    def embed(self, text):
        vector = [0.0] * self.dim
        for feature, weight in self.features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            index = value % self.dim
            sign = 1.0 if (value >> 63) & 1 else -1.0
            vector[index] += sign * weight
        norm = math.sqrt(sum(value * value for value in vector))
        if norm > 0.0:
            vector = [value / norm for value in vector]
        return vector


def cosine_similarity(a, b):
    """Cosine similarity between two equal-length numeric vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class DenseIndex:
    """Vector index over hashed document embeddings with cosine search."""

    def __init__(self, docs, embedder=None):
        self.embedder = embedder or HashingEmbedder()
        self.doc_ids = [doc.doc_id for doc in docs]
        self.vectors = {
            doc.doc_id: self.embedder.embed(f"{doc.title} {doc.text}") for doc in docs
        }

    def search(self, query, top_k=5):
        query_vector = self.embedder.embed(query)
        scored = [
            (doc_id, cosine_similarity(query_vector, vector))
            for doc_id, vector in self.vectors.items()
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [(doc_id, score) for doc_id, score in scored if score > 0.0][:top_k]
