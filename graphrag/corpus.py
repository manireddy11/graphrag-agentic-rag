"""Synthetic knowledge corpus about a fictional company, Aurora Labs."""
from dataclasses import dataclass

from .text import tokenize


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    @property
    def full_text(self):
        return f"{self.title}. {self.text}"


CORPUS = (
    Document(
        "d1",
        "Atlas retrieval engine",
        "Atlas is a hybrid retrieval engine built by Aurora Labs. Atlas combines BM25 keyword search "
        "with dense vectors and reciprocal rank fusion. The Atlas team maintains the search quality benchmark.",
    ),
    Document(
        "d2",
        "Aurora Labs company profile",
        "Aurora Labs was founded in 2019 in Bengaluru by Meera Nair and Arjun Rao. Aurora Labs focuses "
        "on open retrieval infrastructure and developer tools. Its headquarters remain in Bengaluru.",
    ),
    Document(
        "d3",
        "Beacon observability dashboard",
        "Beacon is an observability dashboard designed by Arjun Rao. Beacon tracks latency, retrieval "
        "quality and evaluation drift for search services. Teams use Beacon to review weekly experiments.",
    ),
    Document(
        "d4",
        "Monitoring Atlas with Beacon",
        "The Atlas service sends daily telemetry to Beacon. Beacon raises alerts when Atlas retrieval "
        "latency or ranking drift exceeds thresholds. Atlas engineers review Beacon dashboards every Monday.",
    ),
    Document(
        "d5",
        "Meera Nair research profile",
        "Meera Nair is the lead maintainer of Atlas. Meera Nair previously studied information retrieval "
        "and now mentors the Atlas retrieval team at Aurora Labs.",
    ),
    Document(
        "d6",
        "Arjun Rao engineering profile",
        "Arjun Rao is the architect of Beacon and a co-founder of Aurora Labs. Arjun Rao works on "
        "observability and storage systems in Bengaluru.",
    ),
    Document(
        "d7",
        "Cobalt reranker model",
        "Cobalt is a compact cross-encoder reranker developed by Meera Nair. Cobalt reranks the top "
        "twenty candidates returned by Atlas. A distilled version of Cobalt runs on CPUs.",
    ),
    Document(
        "d8",
        "Atlas knowledge graph layer",
        "The Atlas graph layer links entities across documents and expands queries through neighboring "
        "entities. This graph expansion improves multi-hop questions about Atlas and Aurora Labs.",
    ),
    Document(
        "d9",
        "Beacon evaluation suite",
        "Beacon includes an evaluation suite with golden questions, recall at ten and answer citation "
        "checks. The suite compares Atlas with and without Cobalt reranking.",
    ),
    Document(
        "d10",
        "Orion query planner",
        "Orion is a query planner created by Meera Nair for the Atlas agent. Orion decomposes multi-hop "
        "questions into focused sub-queries and chooses retrieval tools.",
    ),
    Document(
        "d11",
        "Atlas deployment regions",
        "Atlas is deployed in two regions from Aurora Labs: Bengaluru and Singapore. Beacon monitors "
        "regional latency and failover for Atlas.",
    ),
    Document(
        "d12",
        "Citation-first answering",
        "Beacon reports include a citation-first review workflow. Every answer produced by the Atlas "
        "agent must cite supporting documents and avoid unsupported claims.",
    ),
)


def load_corpus():
    """Return the built-in corpus as a list of Documents."""
    return list(CORPUS)


def get_document(doc_id):
    """Look up one built-in document by id."""
    for document in CORPUS:
        if document.doc_id == doc_id:
            return document
    raise KeyError(doc_id)


def corpus_stats(docs):
    """Small summary of a document collection."""
    return {
        "documents": len(docs),
        "tokens": sum(len(tokenize(doc.full_text)) for doc in docs),
        "avg_title_chars": round(sum(len(doc.title) for doc in docs) / max(len(docs), 1), 2),
    }
