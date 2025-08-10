# Results and Design Notes

All results below are from the built-in synthetic Aurora Labs corpus (12 documents) and are
reproducible with `python scripts/demo.py` and `pytest -q`.

## Knowledge graph

- Entities are extracted from capitalized spans in each document (sentence-start words such as
  `The`, `Every` and weekdays are filtered).
- Every pair of entities co-occurring in a document becomes a weighted undirected edge.
- `Aurora Labs`, `Atlas`, `Beacon`, `Meera Nair`, `Arjun Rao`, `Cobalt`, `Orion`, `Bengaluru`
  and `Singapore` form the main connected component.

## Example multi-hop question

```
Q: Who leads Atlas and where was Aurora Labs founded?
Sub-queries: ['Who leads Atlas', 'where was Aurora Labs founded?']
Entities: ['Atlas', 'Aurora Labs']
Answer: Meera Nair is the lead maintainer of Atlas. [d5] Aurora Labs was founded in 2019 in Bengaluru by Meera Nair and Arjun Rao. [d2] Arjun Rao is the architect of Beacon and a co-founder of Aurora Labs. [d6]
Citations: d5, d2, d6
```

- `Who leads Atlas` -> BM25 and dense hits rank `d5` first; the reranker keeps `d5` on top.
- `where was Aurora Labs founded?` -> `d2` wins with coverage of `aurora`, `labs`, `founded`;
  `d6` is also within the 0.8 relative-score window and adds co-founder context.
- Graph expansion from `Atlas` and `Aurora Labs` reaches `Meera Nair`, `Arjun Rao`, `Bengaluru`,
  `Beacon`, `Cobalt` and `Orion`, adding candidate documents before reranking.

## Example single-hop question

```
Q: Which reranker does Atlas use?
Answer: Cobalt reranks the top twenty candidates returned by Atlas. [d7] The suite compares Atlas with and without Cobalt reranking. [d9]
```

`d7` ranks first because `rerank` appears in both its title and body and `Atlas` occurs in the
second sentence; `d9` also mentions both `Cobalt` and `Atlas` within the relative-score window.

## Example comparison question

`Compare Atlas and Beacon.` is not split into fragments; `needs_graph` is set by the multi-hop cue
`compare`, and the planner keeps a single retrieval query so both entities are scored together.

## Fusion and reranking

- RRF score: `sum over retrievers of 1 / (k + rank)` with `k = 60`.
- Rerank score: `0.55 * query_term_coverage + 0.15 * title_coverage + 0.15 * query_bigram_overlap + 0.15 * normalized_prior`.
  Candidates with zero term and zero bigram coverage are dropped to filter hash-collision noise.
- BM25 uses `k1 = 1.5`, `b = 0.75`; dense embeddings are 256-dimensional signed hashes of unigrams
  and bigrams, L2-normalized for cosine search. A light suffix stemmer maps `leads`/`leading`/`lead`
  and `reranker`/`reranks`/`reranking` to shared tokens.

## Limitations

- The planner is heuristic (conjunction splitting + entity spotting), not an LLM.
- Answer synthesis is extractive: it selects sentences and attaches document ids instead of generating prose.
- The corpus is tiny and synthetic, so scores are illustrative rather than benchmark numbers.
