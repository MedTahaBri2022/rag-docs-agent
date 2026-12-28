"""HTTP API: send documents, then ask questions about them."""
import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from . import agent, store

MAX_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    store.init()
    yield


app = FastAPI(title="RAG Docs Agent", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def read_text(name: str, data: bytes) -> str:
    try:
        if name.lower().endswith(".pdf"):
            return "\n\n".join(page.extract_text() for page in PdfReader(io.BytesIO(data)).pages)
        if name.lower().endswith((".txt", ".md")):
            return data.decode("utf-8")
    except (PdfReadError, UnicodeDecodeError) as error:
        raise HTTPException(422, "The file cannot be read") from error
    raise HTTPException(415, "Only .pdf, .txt and .md files are accepted")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents", status_code=201)
def upload(file: UploadFile):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB")
    try:
        chunks = store.add_document(file.filename, read_text(file.filename or "", data))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return {"document": file.filename, "chunks": chunks}


@app.get("/documents")
def documents():
    return store.list_documents()


@app.post("/ask")
def ask(body: Question):
    return agent.ask(body.question)
