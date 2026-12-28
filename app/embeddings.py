"""Turns text into vectors of 384 numbers."""
import hashlib
import math
import os
import re
from functools import lru_cache

DIMENSION = 384
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # French, Arabic, English


@lru_cache
def _model():
    from fastembed import TextEmbedding

    return TextEmbedding(MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    if os.environ.get("EMBEDDINGS") == "hash":
        return [_hash_vector(text) for text in texts]
    return [vector.tolist() for vector in _model().embed(texts)]


def _hash_vector(text: str) -> list[float]:
    """Word-overlap vector used by the tests: no download, but no understanding of meaning."""
    vector = [0.0] * DIMENSION
    for word in re.findall(r"\w+", text.lower()):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSION] += 1
    norm = math.sqrt(sum(v * v for v in vector)) or 1
    return [v / norm for v in vector]
