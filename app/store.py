"""Documents and their chunks in PostgreSQL, searched with pgvector."""
import os

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from .embeddings import DIMENSION, embed

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id        bigserial PRIMARY KEY,
    document  text NOT NULL,
    position  int NOT NULL,
    content   text NOT NULL,
    embedding vector({DIMENSION}) NOT NULL,
    UNIQUE (document, position)
);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
"""


def connect() -> psycopg.Connection:
    url = os.environ.get("DATABASE_URL", "postgresql://app:app@localhost:5432/docs")
    return psycopg.connect(url, row_factory=dict_row)


def init() -> None:
    with connect() as db:
        db.execute(SCHEMA)


def split(text: str, size: int = 800) -> list[str]:
    """Groups whole paragraphs into chunks of about `size` characters."""
    chunks, current = [], ""
    for paragraph in (p.strip() for p in text.split("\n\n")):
        if not paragraph:
            continue
        if current and len(current) + len(paragraph) > size:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}".strip()
        while len(current) > size * 2:  # one very long paragraph
            chunks.append(current[:size])
            current = current[size:]
    return chunks + [current] if current else chunks


def add_document(name: str, text: str) -> int:
    """Indexes a document. Sending the same name again replaces the old version."""
    chunks = split(text)
    if not chunks:
        raise ValueError("The document contains no text")
    vectors = embed(chunks)
    with connect() as db:
        register_vector(db)
        db.execute("DELETE FROM chunks WHERE document = %s", [name])
        with db.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO chunks (document, position, content, embedding) VALUES (%s, %s, %s, %s)",
                [(name, i, c, Vector(v)) for i, (c, v) in enumerate(zip(chunks, vectors))],
            )
    return len(chunks)


def search(query: str, limit: int = 4) -> list[dict]:
    vector = Vector(embed([query])[0])
    with connect() as db:
        register_vector(db)
        return db.execute(
            """SELECT id, document, content, 1 - (embedding <=> %s) AS score
                 FROM chunks ORDER BY embedding <=> %s LIMIT %s""",
            [vector, vector, limit],
        ).fetchall()


def list_documents() -> list[dict]:
    with connect() as db:
        return db.execute(
            "SELECT document, count(*) AS chunks FROM chunks GROUP BY document ORDER BY document"
        ).fetchall()
