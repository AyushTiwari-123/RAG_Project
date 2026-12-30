"""Hybrid keyword and local-vector retrieval for one document's Chroma index."""

from __future__ import annotations

import math
import re
from collections import Counter


TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "do",
    "does", "for", "from", "how", "i", "in", "is", "it", "of", "on", "or",
    "the", "their", "this", "to", "was", "what", "when", "where", "which",
    "who", "why", "with", "you",
}


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def _bm25_scores(query: str, documents: list[str]) -> list[float]:
    """Small dependency-free BM25 ranker, suitable for a single uploaded PDF."""
    tokenized = [_tokens(document) for document in documents]
    lengths = [len(tokens) for tokens in tokenized]
    average_length = sum(lengths) / max(len(lengths), 1)
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))

    scores = [0.0] * len(documents)
    for term in set(_tokens(query)) - STOP_WORDS:
        frequency = document_frequency[term]
        inverse_frequency = math.log(
            1 + (len(documents) - frequency + 0.5) / (frequency + 0.5)
        )
        for index, tokens in enumerate(tokenized):
            term_frequency = tokens.count(term)
            if not term_frequency:
                continue
            length_normalizer = 1.5 * (
                1 - 0.75 + 0.75 * lengths[index] / max(average_length, 1)
            )
            scores[index] += inverse_frequency * (
                term_frequency * 2.5 / (term_frequency + length_normalizer)
            )
    return scores


def hybrid_search(vectorstore, query: str, limit: int = 5) -> list[dict]:
    """Fuse BM25 and vector ranks, preserving page metadata for citations."""
    stored = vectorstore.get(include=["documents", "metadatas"])
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []
    if not documents:
        return []

    # Reciprocal rank fusion lets either exact keyword matches or local-vector
    # matches surface without mixing this PDF with another upload.
    ranked: dict[int, float] = {}
    scores = _bm25_scores(query, documents)
    bm25_order = [index for index in sorted(range(len(documents)), key=scores.__getitem__, reverse=True) if scores[index] > 0]
    for rank, index in enumerate(bm25_order[:30], start=1):
        # Give explicit query-term matches a modest preference over the
        # approximate hash-vector scores, which can contain collisions.
        ranked[index] = ranked.get(index, 0.0) + 2 / (60 + rank)

    vector_hits = vectorstore.similarity_search(query, k=min(len(documents), 12))
    # Match vector results back to collection entries, including repeated text
    # on different pages by consuming the first still-unmatched occurrence.
    remaining = set(range(len(documents)))
    for rank, hit in enumerate(vector_hits, start=1):
        match = next(
            (
                index
                for index in remaining
                if documents[index] == hit.page_content
                and metadatas[index] == hit.metadata
            ),
            None,
        )
        if match is None:
            match = next(
                (index for index in remaining if documents[index] == hit.page_content),
                None,
            )
        if match is not None:
            remaining.remove(match)
            ranked[match] = ranked.get(match, 0.0) + 1 / (60 + rank)

    selected = sorted(ranked, key=ranked.get, reverse=True)[:limit]
    return [
        {
            "page": int((metadatas[index] or {}).get("page", -1)) + 1,
            "text": documents[index],
            "source": (metadatas[index] or {}).get("source", ""),
            "source_type": (metadatas[index] or {}).get("source_type", "pdf"),
            "title": (metadatas[index] or {}).get("title", ""),
            "location_label": (metadatas[index] or {}).get("location_label", ""),
            "relevance": ranked[index],
        }
        for index in selected
    ]


def hybrid_search_many(vectorstores: list[tuple[str, str, object]], query: str, limit: int = 8) -> list[dict]:
    """Retrieve across independent source indexes and merge ranked passages."""
    hits = []
    for source_id, source_name, vectorstore in vectorstores:
        for hit in hybrid_search(vectorstore, query, limit=5):
            hit["source_id"] = source_id
            hit["source_name"] = source_name
            hits.append(hit)
    hits.sort(key=lambda item: item.get("relevance", 0), reverse=True)
    return hits[:limit]
