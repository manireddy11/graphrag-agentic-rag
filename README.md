# GraphRAG Agentic RAG

A compact **GraphRAG / agentic RAG** starter kit with **zero runtime dependencies** (Python standard
library only). It pairs hybrid retrieval with an entity knowledge graph, a heuristic query planner and a
citation-first extractive answer loop over a small synthetic corpus about a fictional company, Aurora Labs.

## Pipeline

```
question
  -> QueryPlanner: spot entities, decompose multi-part questions, flag multi-hop needs
  -> BM25 keyword search  +  hashed dense vector search
  -> Reciprocal Rank Fusion
  -> EntityGraph expansion (neighbors of matched entities add candidate documents)
  -> lexical reranker (coverage + title + phrase overlap + prior)
  -> extractive sentence selection with inline [doc_id] citations
```

## Layout

```
graphrag/text.py        tokenizer, stopwords, sentence splitting, overlap helpers
graphrag/corpus.py      12-document synthetic Aurora Labs corpus
graphrag/bm25.py        Okapi BM25 keyword index
graphrag/embeddings.py  signed hashing embedder + cosine vector index
graphrag/fusion.py      reciprocal rank fusion and min-max normalization
graphrag/rerank.py      lexical reranker and diversity selection
graphrag/graph.py       entity extraction, co-occurrence graph, label propagation, summaries
graphrag/planner.py     query decomposition and graph-need detection
graphrag/agent.py       GraphRAGAgent orchestration, trace and citations
graphrag/cli.py         command line interface
scripts/demo.py         sample questions and community overview
tests/                  retrieval, graph, planner and agent tests
docs/results.md         sample runs and design notes
```

## Quickstart

```bash
pip install -r requirements.txt   # only pytest for the test suite

python -m graphrag.cli --question "Who leads Atlas and where was Aurora Labs founded?"
python -m graphrag.cli --question "What is Beacon?" --show-trace
python -m graphrag.cli --question "Compare Atlas and Beacon." --json
python scripts/demo.py

pytest -q
```

## Example

```text
$ python -m graphrag.cli --question "Who leads Atlas and where was Aurora Labs founded?"
Question: Who leads Atlas and where was Aurora Labs founded?
Sub-queries: ['Who leads Atlas', 'where was Aurora Labs founded?']
Entities: ['Atlas', 'Aurora Labs']
Answer: Meera Nair is the lead maintainer of Atlas. [d5] Aurora Labs was founded in 2019 in Bengaluru by Meera Nair and Arjun Rao. [d2] Arjun Rao is the architect of Beacon and a co-founder of Aurora Labs. [d6]
Citations: d5, d2, d6
```

The planner splits compound questions into focused sub-queries, both hybrid retrievers vote through RRF,
the entity graph expands seeds like `Atlas` and `Aurora Labs` to neighboring entities, and the reranker
selects the final documents before sentence-level extraction adds `[doc_id]` citations. Only documents
within 0.8 of the top rerank score are added to the answer, keeping supporting context focused.

## Design notes

- **Pure standard library**: BM25, signed hashing embeddings and the graph all run offline with no services.
- **Deterministic**: stable sorting and tie-breaking make tests and demo outputs reproducible.
- **Traceable**: every `AgentResult` carries a trace (`plan`, `graph_expand`, `retrieve`, `synthesize`) and per-sub-query rankings.
- **GraphRAG, not just RAG**: multi-hop questions are decomposed and graph expansion adds documents via neighboring entities before reranking.
- **Synthetic corpus**: the Aurora Labs documents are fictional and exist for demonstration and tests.

## Results

See [docs/results.md](docs/results.md) for sample plans, citations and graph statistics.

## License

MIT
