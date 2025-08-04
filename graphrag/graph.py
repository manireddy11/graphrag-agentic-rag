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
