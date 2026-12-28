"""Real PostgreSQL + pgvector; Claude is replaced by scripted replies."""
import os

os.environ["EMBEDDINGS"] = "hash"

import pytest
from fastapi.testclient import TestClient

from app import agent, store
from app.main import app

DOC = "Le congé annuel est de 18 jours.\n\nLe télétravail est possible deux jours par semaine."


@pytest.fixture
def client():
    with TestClient(app) as client:
        with store.connect() as db:
            db.execute("TRUNCATE chunks")
        yield client


def upload(client, name="regles.md", content=DOC):
    return client.post("/documents", files={"file": (name, content.encode())})


def script(monkeypatch, *replies):
    """Each reply is a list of blocks, or a function of the messages that returns one."""
    remaining = list(replies)

    def fake(messages, use_tools):
        reply = remaining.pop(0)
        return reply(messages) if callable(reply) else reply

    monkeypatch.setattr(agent, "call_claude", fake)


def search_call(query="congé annuel"):
    return [{"type": "tool_use", "id": "t1", "name": "search_documents", "input": {"query": query}}]


def text(value):
    return [{"type": "text", "text": value}]


def test_split_keeps_all_the_text_and_respects_size():
    parts = store.split("\n\n".join(["a" * 300] * 5) + "\n\n" + "b" * 5000)
    assert "".join(parts).replace("\n", "") == "a" * 1500 + "b" * 5000
    assert max(len(p) for p in parts) <= 1600


def test_same_name_replaces_the_document(client):
    upload(client)
    assert upload(client).status_code == 201
    assert client.get("/documents").json() == [{"document": "regles.md", "chunks": 1}]


def test_search_returns_the_closest_document_first(client):
    upload(client, "conges.md", "Le congé annuel est de 18 jours.")
    upload(client, "bureau.md", "Le parking est ouvert à huit heures.")
    assert store.search("congé annuel")[0]["document"] == "conges.md"


def test_answer_carries_its_sources(client, monkeypatch):
    upload(client)
    passage = store.search("congé")[0]["id"]
    script(monkeypatch, search_call(), text(f"18 jours par an [{passage}]."))
    body = client.post("/ask", json={"question": "Combien de congés ?"}).json()
    assert body["answer"] == f"18 jours par an [{passage}]."
    assert body["sources"][0]["document"] == "regles.md"
    assert body["searches"] == 1


@pytest.mark.parametrize("reply", ["18 jours.", "18 jours [999999]."])
def test_answer_without_a_real_source_is_refused(client, monkeypatch, reply):
    upload(client)
    script(monkeypatch, search_call(), text(reply))
    body = client.post("/ask", json={"question": "Combien de congés ?"}).json()
    assert body == {"answer": agent.NO_ANSWER, "sources": [], "searches": 1}


def test_the_agent_stops_searching_after_three_rounds(client, monkeypatch):
    upload(client)
    allowed = []

    def fake(messages, use_tools):
        allowed.append(use_tools)
        return search_call() if use_tools else text(agent.NO_ANSWER)

    monkeypatch.setattr(agent, "call_claude", fake)
    assert client.post("/ask", json={"question": "Une question ?"}).json()["searches"] == 3
    assert allowed == [True, True, True, False]


@pytest.mark.parametrize(
    "name, content, status",
    [("photo.png", "x", 415), ("vide.txt", "  ", 422), ("faux.pdf", "pas un pdf", 422)],
)
def test_bad_files_are_rejected(client, name, content, status):
    assert upload(client, name, content).status_code == status
