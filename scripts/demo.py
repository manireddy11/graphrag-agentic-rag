"""Run a few sample questions through the GraphRAG agent and show the knowledge graph."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from graphrag.agent import GraphRAGAgent
from graphrag.graph import community_summaries

QUESTIONS = [
    "Who leads Atlas and where was Aurora Labs founded?",
    "What is Beacon and which metrics does it track?",
    "Which reranker does Atlas use?",
    "Compare Atlas and Beacon.",
    "Where is Atlas deployed?",
]


def main():
    agent = GraphRAGAgent()
    print(f"Graph: {len(agent.graph.nodes)} entities, {agent.graph.edge_count} edges")
    print("Entities:", ", ".join(agent.graph.nodes))
    print()
    summaries = community_summaries(agent.graph, agent.doc_entities, agent.docs)
    print(f"Communities ({len(summaries)}):")
    for summary in summaries:
        print(f"  #{summary['community']}: {', '.join(summary['entities'][:5])} -> {summary['titles']}")
    print()
    for question in QUESTIONS:
        result = agent.answer(question)
        print("Q:", result.question)
        print("  plan:", result.plan.sub_queries, "| entities:", result.plan.entities)
        print("  answer:", result.answer)
        print("  citations:", result.citations)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
