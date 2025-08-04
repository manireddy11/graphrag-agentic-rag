"""Query planner: entity spotting, decomposition and graph need detection."""
import re
from dataclasses import dataclass, field

from .graph import extract_entities

SPLIT_RE = re.compile(r"\s+(?:and|also|then|plus)\s+", re.IGNORECASE)
MULTI_HOP_CUES = frozenset({
    "compare", "comparison", "connected", "related", "relationship", "both", "between",
    "via", "after", "before", "graph", "path", "multi-hop",
})
NO_SPLIT_PREFIXES = ("compare", "how are", "what is the relationship", "what connects", "relationship between")


@dataclass
class QueryPlan:
    question: str
    sub_queries: list = field(default_factory=list)
    entities: list = field(default_factory=list)
    needs_graph: bool = False


class QueryPlanner:
    """Heuristic planner that turns a question into focused retrieval sub-queries."""

    def __init__(self, known_entities=None):
        self.known_entities = sorted(set(known_entities or []), key=lambda entity: (-len(entity), entity))

    def find_entities(self, text):
        """Match known graph entities and capitalized spans in text order."""
        lowered = str(text).lower()
        spans = []
        for entity in self.known_entities:
            key = entity.lower()
            start = 0
            while True:
                index = lowered.find(key, start)
                if index == -1:
                    break
                end = index + len(key)
                before_ok = index == 0 or not lowered[index - 1].isalnum()
                after_ok = end == len(lowered) or not lowered[end].isalnum()
                overlaps = any(not (end <= s or index >= e) for s, e, _ in spans)
                if before_ok and after_ok and not overlaps:
                    spans.append((index, end, entity))
                    break
                start = index + 1
        for entity in extract_entities(text):
            key = entity.lower()
            if any(item[2].lower() == key for item in spans):
                continue
            index = lowered.find(key)
            if index == -1:
                continue
            end = index + len(key)
            if any(not (end <= s or index >= e) for s, e, _ in spans):
                continue
            spans.append((index, end, entity))
        spans.sort(key=lambda item: (item[0], item[1]))
        result = []
        seen = set()
        for _, _, entity in spans:
            key = entity.lower()
            if key in seen:
                continue
            seen.add(key)
            result.append(entity)
        return result

    def plan(self, question):
        question = " ".join(str(question).split())
        lowered = question.lower()
        entities = self.find_entities(question)
        parts = [part.strip() for part in SPLIT_RE.split(question) if part.strip()]
        can_split = (
            len(parts) > 1
            and not lowered.startswith(NO_SPLIT_PREFIXES)
            and all(len(part.split()) >= 3 for part in parts)
        )
        sub_queries = parts[:4] if can_split else [question]
        words = set(re.findall(r"[a-z0-9_-]+", lowered))
        needs_graph = (
            len(entities) >= 2
            or bool(words & MULTI_HOP_CUES)
            or "related to" in lowered
            or "connected to" in lowered
        )
        return QueryPlan(
            question=question,
            sub_queries=sub_queries,
            entities=entities,
            needs_graph=needs_graph,
        )
