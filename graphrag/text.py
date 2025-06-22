"""Text normalization helpers shared by retrieval and graph modules."""
import re

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = frozenset(
    "a an and are as at be been being but by for from had has have he her hers him his how i if in "
    "into is it its me my no not of on or our ours she so than that the their them then there these "
    "they this those to too us was we were what when where which who whom why will with would you your".split()
)


def tokenize(text):
    """Lowercase and split text into alphanumeric tokens."""
    return TOKEN_RE.findall(str(text).lower())


def content_tokens(text):
    """Tokenize, drop stopwords/single chars and apply light suffix stemming."""
    return [stem(token) for token in tokenize(text) if token not in STOPWORDS and len(token) > 1]


def stem(token):
    """Small suffix stemmer so 'leads', 'leading' and 'lead' share a token."""
    token = str(token).lower()
    if len(token) <= 3 or not token.isalnum():
        return token
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("s") and not token.endswith(("ss", "us", "is", "as")) and len(token) > 3:
        token = token[:-1]
    if token.endswith("ing") and len(token) > 5:
        token = token[:-3]
    elif token.endswith("ed") and len(token) > 4:
        token = token[:-2]
    elif token.endswith("er") and len(token) > 4:
        token = token[:-2]
    return token


def bigrams(tokens):
    """Return adjacent token pairs."""
    return list(zip(tokens, tokens[1:]))


def sentence_split(text):
    """Split a paragraph into sentences on terminal punctuation."""
    text = str(text).strip()
    if not text:
        return []
    return [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]


def term_overlap(query_tokens, doc_tokens):
    """Fraction of unique query tokens that appear in the document tokens."""
    query_set = set(query_tokens)
    if not query_set:
        return 0.0
    return len(query_set & set(doc_tokens)) / len(query_set)
