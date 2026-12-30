"""Free, deterministic local text embeddings for lexical document retrieval."""

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings


class LocalTextEmbeddings(Embeddings):
    """A small hashing vectorizer that needs no network or model downloads."""

    dimensions = 2048
    token_pattern = re.compile(r"[\w]+", re.UNICODE)

    def _embed(self, text: str) -> list[float]:
        tokens = self.token_pattern.findall(text.lower())
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        vector = [0.0] * self.dimensions
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            index = value % self.dimensions
            vector[index] += -1.0 if value >> 63 else 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def create_embeddings() -> LocalTextEmbeddings:
    return LocalTextEmbeddings()
