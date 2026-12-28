# RAG Docs Agent

Ask questions about your own documents (PDF, Markdown, text) in French, Arabic
or English. A small agent searches the documents and answers with its sources.
If it finds nothing, it says so.

**Python · FastAPI · LangGraph · PostgreSQL + pgvector · Claude API · Docker · pytest**

## How it works

```
document ──► split into chunks ──► embeddings ──► PostgreSQL (pgvector)
                                                       ▲
question ──► agent (LangGraph) ──► search_documents ───┘
                  │
                  └──► answer ──► source check ──► answer + sources
```

1. A document is split by paragraph, turned into vectors and stored.
2. The agent chooses a tool (`search_documents` or `list_documents`), reads the
   result, and can search again, three times at most.
3. Every answer must cite the passages it uses. **An answer that cites nothing,
   or cites a passage that was never found, is replaced by "not found".** This
   check is plain Python, not a request to the model.

| File | Role |
| --- | --- |
| `app/embeddings.py` | text to vectors (multilingual model, runs locally) |
| `app/store.py` | chunks, indexing and vector search |
| `app/agent.py` | the LangGraph agent and the source check |
| `app/main.py` | the HTTP API |

## Run it

You need Docker and an [Anthropic API key](https://platform.claude.com).

```bash
cp .env.example .env          # put your key in it
docker compose up --build
curl -F file=@sample_docs/conges.md localhost:8000/documents
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "Combien de jours de congé par an ?"}'
```

Interactive documentation: <http://localhost:8000/docs>

## Tests

```bash
pip install -r requirements-dev.txt
docker compose up -d db
pytest
```

10 tests on a real PostgreSQL. Claude is replaced by scripted replies and the
embedding model by a word-overlap vector, so the tests are free and offline.

`python -m eval.run` measures the search with the real embedding model on ten
questions, some asked in French about a document in Arabic. CI prints the score.

## Limits

- The source check proves that a cited passage exists, not that the sentence
  reads it correctly.
- No user accounts: everyone sees every document.
- Scanned PDFs are not read (no OCR).
- The evaluation set is small and only measures the search, not the answers.

## License

MIT
