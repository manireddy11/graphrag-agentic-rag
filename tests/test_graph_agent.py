from graphrag.agent import AgentConfig, GraphRAGAgent
from graphrag.corpus import load_corpus
from graphrag.graph import (
    EntityGraph,
    build_entity_graph,
    community_summaries,
    extract_entities,
)
from graphrag.planner import QueryPlanner


def test_entity_extraction_cleans_sentence_start_words():
    entities = extract_entities(
        "The Atlas service sends telemetry to Beacon. Meera Nair leads Atlas at Aurora Labs."
    )
    assert "Atlas" in entities and "Beacon" in entities and "Meera Nair" in entities
    assert "Aurora Labs" in entities
    assert "The Atlas" not in entities and "Monday" not in extract_entities("Every Monday")
    assert extract_entities("nothing capitalized here") == []


def test_entity_graph_structure_and_paths():
    docs = load_corpus()
    graph, doc_entities = build_entity_graph(docs)
    assert set(doc_entities) == {doc.doc_id for doc in docs}
    assert {"Atlas", "Beacon", "Aurora Labs", "Meera Nair", "Arjun Rao"} <= set(graph.nodes)
    assert graph.has_edge("Atlas", "Aurora Labs")
    assert graph.degree("Meera Nair") <= len(graph.nodes) - 1
    neighbors = dict(graph.neighbors("Meera Nair"))
    assert "Atlas" in neighbors and "Aurora Labs" in neighbors
    path = graph.shortest_path("Arjun Rao", "Atlas")
    assert path is not None and path[0] == "Arjun Rao" and path[-1] == "Atlas"
    assert len(path) <= 4
    assert graph.shortest_path("Nope", "Atlas") is None
    assert graph.shortest_path("Atlas", "Atlas") == ["Atlas"]
    assert sum(len(component) for component in graph.connected_components()) == len(graph.nodes)
    expanded = graph.expand_entities(["Atlas"], hops=1)
    assert "Atlas" in expanded and "Beacon" in expanded and len(expanded) > 1
    assert graph.docs_for_entities(["Meera Nair"])


def test_label_propagation_and_community_summaries_are_deterministic():
    docs = load_corpus()
    graph, doc_entities = build_entity_graph(docs)
    communities = graph.label_propagation_communities()
    assert communities == graph.label_propagation_communities()
    assert sorted(entity for group in communities for entity in group) == graph.nodes
    summaries = community_summaries(graph, doc_entities, docs)
    assert len(summaries) == len(communities)
    assert summaries == community_summaries(graph, doc_entities, docs)
    assert all(entry["doc_ids"] and entry["titles"] for entry in summaries)
    tiny = EntityGraph()
    tiny.add_entity("Solo", "d1")
    assert tiny.label_propagation_communities() == [["Solo"]]
    assert tiny.expand_entities(["Solo"]) == ["Solo"]
    assert EntityGraph().label_propagation_communities() == []


def test_query_planner_decomposes_multi_part_questions():
    docs = load_corpus()
    graph, _ = build_entity_graph(docs)
    planner = QueryPlanner(known_entities=graph.nodes)
    plan = planner.plan("Who leads Atlas and where was Aurora Labs founded?")
    assert plan.sub_queries == ["Who leads Atlas", "where was Aurora Labs founded?"]
    assert "Atlas" in plan.entities and "Aurora Labs" in plan.entities
    assert plan.needs_graph is True
    compare = planner.plan("Compare Atlas and Beacon")
    assert compare.sub_queries == ["Compare Atlas and Beacon"] and compare.needs_graph is True
    single = planner.plan("What does Cobalt rerank?")
    assert single.sub_queries == ["What does Cobalt rerank?"] and single.needs_graph is False
    assert "Cobalt" in single.entities


def test_agent_answers_multi_hop_question_with_citations():
    agent = GraphRAGAgent()
    result = agent.answer("Who leads Atlas and where was Aurora Labs founded?")
    assert "Meera Nair" in result.answer and "Bengaluru" in result.answer
    assert "d5" in result.citations and "d2" in result.citations
    assert result.citations[0] == "d5"
    steps = [entry["step"] for entry in result.trace]
    assert steps[0] == "plan" and "graph_expand" in steps and "retrieve" in steps and steps[-1] == "synthesize"
    retrieve = [entry for entry in result.trace if entry["step"] == "retrieve"]
    assert len(retrieve) == 2
    assert retrieve[0]["reranked"][0][0] == "d5"
    assert retrieve[1]["reranked"][0][0] == "d2"
    assert result.expanded_entities and "Meera Nair" in result.expanded_entities


def test_agent_single_hop_and_no_graph_fallback():
    agent = GraphRAGAgent()
    result = agent.answer("What is Beacon?")
    assert "observability dashboard" in result.answer
    assert result.citations[0] == "d3"
    plain = GraphRAGAgent(config=AgentConfig(use_graph=False), docs=load_corpus())
    fallback = plain.answer("Who is the lead maintainer of Atlas?")
    assert fallback.expanded_entities == []
    assert all(entry["step"] != "graph_expand" for entry in fallback.trace)
    assert "Meera Nair" in fallback.answer
    assert fallback.citations[0] == "d5"
    unknown = agent.answer("What is the boiling point of xenon?")
    assert unknown.citations == [] and "could not find" in unknown.answer.lower()
