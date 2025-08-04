"""Entity extraction, co-occurrence knowledge graph and community summaries."""
import re
from collections import Counter, defaultdict, deque

ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)*\b")

NON_ENTITY_WORDS = frozenset({
    "The", "This", "Its", "A", "An", "Every", "Each", "When", "If", "In", "On", "At",
    "For", "With", "Our", "Their", "There", "These", "Those", "It", "We", "You", "They",
    "He", "She", "But", "And", "Or", "No", "Not", "Teams", "Daily", "Monday", "Thursday",
    "After", "Before", "When", "While", "Although", "Because",
    "Who", "What", "Where", "Why", "How", "Which", "Whose", "Whom", "Does", "Do", "Is",
    "Are", "Can", "Could", "Would", "Should", "Did", "Has", "Have", "Had", "Will", "May",
    "Might", "Compare", "Explain", "Describe", "List", "Tell", "Show", "Give", "Find",
})


def extract_entities(text):
    """Extract capitalized entity mentions, filtering leading non-entity words."""
    entities = []
    seen = set()
    for match in ENTITY_RE.findall(str(text)):
        words = [word for word in match.split() if word not in NON_ENTITY_WORDS]
        if not words:
            continue
        phrase = " ".join(words)
        if len(phrase) < 2 or phrase in seen:
            continue
        seen.add(phrase)
        entities.append(phrase)
    return entities


class EntityGraph:
    """Undirected weighted co-occurrence graph between entities."""

    def __init__(self):
        self.adjacency = defaultdict(dict)
        self.mentions = defaultdict(list)

    @property
    def nodes(self):
        return sorted(self.adjacency)

    @property
    def edge_count(self):
        return sum(len(neighbors) for neighbors in self.adjacency.values()) // 2

    def add_entity(self, entity, doc_id=None):
        self.adjacency.setdefault(entity, {})
        if doc_id is not None and doc_id not in self.mentions[entity]:
            self.mentions[entity].append(doc_id)

    def add_edge(self, source, target, doc_id=None, weight=1.0):
        if source == target:
            return
        self.add_entity(source, doc_id)
        self.add_entity(target, doc_id)
        pair = ((source, target), (target, source))
        for left, right in pair:
            self.adjacency[left][right] = self.adjacency[left].get(right, 0.0) + float(weight)

    def neighbors(self, entity):
        """Named neighbors sorted by descending edge weight then name."""
        if entity not in self.adjacency:
            return []
        return sorted(self.adjacency[entity].items(), key=lambda item: (-item[1], item[0]))

    def degree(self, entity):
        return len(self.adjacency.get(entity, {}))

    def has_edge(self, source, target):
        return target in self.adjacency.get(source, {})

    def shortest_path(self, source, target):
        """BFS shortest path (list of entities) or None if unreachable."""
        if source not in self.adjacency or target not in self.adjacency:
            return None
        if source == target:
            return [source]
        queue = deque([source])
        parent = {source: None}
        while queue:
            node = queue.popleft()
            for neighbor, _ in self.neighbors(node):
                if neighbor in parent:
                    continue
                parent[neighbor] = node
                if neighbor == target:
                    path = [target]
                    current = node
                    while current is not None:
                        path.append(current)
                        current = parent[current]
                    return path[::-1]
                queue.append(neighbor)
        return None

    def connected_components(self):
        """Connected components as sorted lists of nodes, deterministically ordered."""
        seen = set()
        components = []
        for node in self.nodes:
            if node in seen:
                continue
            component = []
            queue = deque([node])
            seen.add(node)
            while queue:
                current = queue.popleft()
                component.append(current)
                for neighbor, _ in self.neighbors(current):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)
            components.append(sorted(component))
        components.sort(key=lambda component: (-len(component), component[0]))
        return components

    def label_propagation_communities(self, max_iterations=20):
        """Overlapping-free community detection via deterministic label propagation."""
        nodes = self.nodes
        labels = {node: node for node in nodes}
        if not nodes:
            return []
        for _ in range(max_iterations):
            changed = False
            for node in nodes:
                weights = defaultdict(float)
                for neighbor, weight in self.adjacency[node].items():
                    weights[labels[neighbor]] += weight
                if not weights:
                    continue
                best = max(sorted(weights), key=lambda label: weights[label])
                if best != labels[node]:
                    labels[node] = best
                    changed = True
            if not changed:
                break
        groups = defaultdict(list)
        for node, label in labels.items():
            groups[label].append(node)
        communities = [sorted(members) for members in groups.values()]
        communities.sort(key=lambda members: (-len(members), members[0]))
        return communities

    def expand_entities(self, entities, hops=1):
        """Return seeds plus all entities reachable within `hops` graph edges."""
        seen = {entity for entity in entities if entity in self.adjacency}
        frontier = set(seen)
        for _ in range(max(0, int(hops))):
            next_frontier = set()
            for node in frontier:
                for neighbor, _ in self.neighbors(node):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        next_frontier.add(neighbor)
            frontier = next_frontier
            if not frontier:
                break
        return sorted(seen)

    def docs_for_entities(self, entities):
        """Ordered unique document ids mentioning any of the given entities."""
        doc_ids = []
        for entity in entities:
            for doc_id in self.mentions.get(entity, []):
                if doc_id not in doc_ids:
                    doc_ids.append(doc_id)
        return doc_ids


def build_entity_graph(docs, extractor=extract_entities):
    """Build an EntityGraph and per-document entity lists from Documents."""
    graph = EntityGraph()
    doc_entities = {}
    for doc in docs:
        entities = extractor(f"{doc.title}. {doc.text}")
        doc_entities[doc.doc_id] = entities
        for position, entity in enumerate(entities):
            graph.add_entity(entity, doc.doc_id)
            for other in entities[position + 1:]:
                graph.add_edge(entity, other, doc_id=doc.doc_id)
    return graph, doc_entities


def community_summaries(graph, doc_entities, docs, max_docs=3):
    """Summarize each detected community with top entities and supporting documents."""
    doc_map = {doc.doc_id: doc for doc in docs}
    summaries = []
    for index, community in enumerate(graph.label_propagation_communities()):
        entity_set = set(community)
        doc_counts = Counter()
        for doc_id, entities in doc_entities.items():
            hits = len(entity_set & set(entities))
            if hits:
                doc_counts[doc_id] = hits
        ranked_docs = [
            doc_id
            for doc_id, _ in sorted(doc_counts.items(), key=lambda item: (-item[1], item[0]))[:max_docs]
        ]
        summaries.append({
            "community": index,
            "entities": sorted(
                community,
                key=lambda entity: (-len(graph.mentions.get(entity, [])), entity),
            ),
            "doc_ids": ranked_docs,
            "titles": [doc_map[doc_id].title for doc_id in ranked_docs if doc_id in doc_map],
        })
    return summaries
