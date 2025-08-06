"""Command line interface for the GraphRAG agent."""
import argparse
import json

from .agent import AgentConfig, GraphRAGAgent

DEFAULT_QUESTION = "Who leads Atlas and where was Aurora Labs founded?"


def build_parser():
    parser = argparse.ArgumentParser(description="Ask a question against the synthetic GraphRAG corpus")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--graph-hops", type=int, default=1)
    parser.add_argument("--no-graph", action="store_true", help="disable entity graph expansion")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--show-trace", action="store_true", help="print the agent trace")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = AgentConfig(
        top_k=args.top_k,
        graph_hops=args.graph_hops,
        use_graph=not args.no_graph,
    )
    agent = GraphRAGAgent(config=config)
    result = agent.answer(args.question)
    if args.json:
        payload = {
            "question": result.question,
            "answer": result.answer,
            "citations": result.citations,
            "sub_queries": result.plan.sub_queries,
            "entities": result.plan.entities,
            "expanded_entities": result.expanded_entities,
            "needs_graph": result.plan.needs_graph,
            "trace": result.trace,
        }
        print(json.dumps(payload, indent=2))
        return 0
    print("Question:", result.question)
    print("Sub-queries:", result.plan.sub_queries)
    print("Entities:", result.plan.entities)
    print("Answer:", result.answer)
    print("Citations:", ", ".join(result.citations) if result.citations else "(none)")
    if args.show_trace:
        print(json.dumps(result.trace, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
