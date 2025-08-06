"""Agentic GraphRAG loop: plan, retrieve, expand on the graph, rerank and cite."""
from dataclasses import dataclass, field

from .bm25 import BM25Index
from .corpus import load_corpus
from .embeddings import DenseIndex, HashingEmbedder
from .fusion import reciprocal_rank_fusion
from .graph import build_entity_graph
from .planner import QueryPlanner
from .rerank import lexical_rerank
from .text import content_tokens, sentence_split


@dataclass
class AgentConfig:
    top_k: int = 3
    candidate_pool: int = 8
    graph_hops: int = 1
    rrf_k: int = 60
    use_graph: bool = True
    max_docs_in_answer: int = 2
    max_sentences: int = 2
    score_ratio: float = 0.8


@dataclass
class AgentResult:
    question: str
    answer: str
    citations: list = field(default_factory=list)
    plan: object = None
    expanded_entities: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    retrieval: dict = field(default_factory=dict)


class GraphRAGAgent:
    """Hybrid retriever + entity graph + query planner with citation-first synthesis."""

    def __init__(self, docs=None, config=None, embedder=None):
        self.docs = list(docs) if docs is not None else load_corpus()
        self.doc_map = {doc.doc_id: doc for doc in self.docs}
        self.config = config or AgentConfig()
        self.embedder = embedder or HashingEmbedder()
        self.bm25 = BM25Index(self.docs)
        self.dense = DenseIndex(self.docs, self.embedder)
        self.graph, self.doc_entities = build_entity_graph(self.docs)
        self.planner = QueryPlanner(known_entities=sorted(set(self.graph.nodes)))

    def graph_context(self, entities):
        """Expand seed entities on the graph and collect documents mentioning them."""
        if not entities or not self.config.use_graph:
            return [], []
        expanded = self.graph.expand_entities(entities, hops=self.config.graph_hops)
        return expanded, self.graph.docs_for_entities(expanded)

    def retrieve(self, sub_query, extra_doc_ids=None):
        """Hybrid BM25 + dense retrieval, reciprocal rank fusion, optional graph docs, rerank."""
        pool = max(self.config.candidate_pool, self.config.top_k)
        bm25_ranked = self.bm25.search(sub_query, top_k=pool)
        dense_ranked = self.dense.search(sub_query, top_k=pool)
        fused = reciprocal_rank_fusion([bm25_ranked, dense_ranked], k=self.config.rrf_k, top_k=pool)
        fused_scores = dict(fused)
        candidate_ids = [doc_id for doc_id, _ in fused]
        for doc_id in extra_doc_ids or []:
            if doc_id in self.doc_map and doc_id not in candidate_ids:
                candidate_ids.append(doc_id)
        candidates = [(doc_id, fused_scores.get(doc_id, 0.0)) for doc_id in candidate_ids]
        reranked = lexical_rerank(sub_query, candidates, self.doc_map, top_k=self.config.top_k)
        details = {"bm25": bm25_ranked, "dense": dense_ranked, "fused": fused}
        return reranked, details

    def select_sentences(self, sub_query, doc_id, limit=2):
        """Pick the sentences in a document that best cover query content terms."""
        doc = self.doc_map.get(doc_id)
        if doc is None:
            return []
        query_tokens = set(content_tokens(sub_query))
        if not query_tokens:
            return []
        scored = []
        for index, sentence in enumerate(sentence_split(doc.text)):
            tokens = set(content_tokens(sentence))
            if not tokens:
                continue
            overlap = len(query_tokens & tokens) / len(query_tokens)
            if overlap <= 0.0:
                continue
            scored.append((overlap, index, sentence))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [(sentence, score) for score, _, sentence in scored[:limit]]

    def synthesize(self, sub_query, ranked_docs):
        """Build a cited extractive answer from the top-ranked documents."""
        pieces = []
        citations = []
        top_score = float(ranked_docs[0][1]) if ranked_docs else 0.0
        selected_docs = [
            (doc_id, score)
            for doc_id, score in ranked_docs
            if score >= top_score * self.config.score_ratio
        ][: self.config.max_docs_in_answer]
        for doc_id, _ in selected_docs:
            selected = self.select_sentences(sub_query, doc_id, limit=1)
            if selected:
                sentence = selected[0][0]
            else:
                doc = self.doc_map.get(doc_id)
                sentences = sentence_split(doc.text) if doc is not None else []
                if not sentences:
                    continue
                sentence = sentences[0]
            if doc_id not in citations:
                citations.append(doc_id)
            pieces.append(f"{sentence} [{doc_id}]")
        return " ".join(pieces), citations

    def answer(self, question):
        """Run the full agentic loop and return an AgentResult with trace and citations."""
        plan = self.planner.plan(question)
        expanded, graph_doc_ids = self.graph_context(plan.entities)
        trace = [{
            "step": "plan",
            "sub_queries": list(plan.sub_queries),
            "entities": list(plan.entities),
            "needs_graph": bool(plan.needs_graph),
        }]
        if self.config.use_graph and plan.entities:
            trace.append({
                "step": "graph_expand",
                "seeds": list(plan.entities),
                "expanded": list(expanded),
                "graph_docs": list(graph_doc_ids),
            })
        answers = []
        citations = []
        retrieval = {}
        for sub_query in plan.sub_queries:
            ranked, details = self.retrieve(
                sub_query,
                extra_doc_ids=graph_doc_ids if self.config.use_graph else None,
            )
            retrieval[sub_query] = ranked
            trace.append({
                "step": "retrieve",
                "sub_query": sub_query,
                "bm25": [doc_id for doc_id, _ in details["bm25"][:3]],
                "dense": [doc_id for doc_id, _ in details["dense"][:3]],
                "fused": [doc_id for doc_id, _ in details["fused"][:5]],
                "reranked": [[doc_id, round(score, 4)] for doc_id, score in ranked],
            })
            piece, cites = self.synthesize(sub_query, ranked)
            if piece:
                answers.append(piece)
            for doc_id in cites:
                if doc_id not in citations:
                    citations.append(doc_id)
        if answers:
            answer_text = " ".join(answers)
        else:
            answer_text = "I could not find supporting documents for that question."
        trace.append({"step": "synthesize", "citations": list(citations)})
        return AgentResult(
            question=question,
            answer=answer_text,
            citations=citations,
            plan=plan,
            expanded_entities=expanded,
            trace=trace,
            retrieval=retrieval,
        )
