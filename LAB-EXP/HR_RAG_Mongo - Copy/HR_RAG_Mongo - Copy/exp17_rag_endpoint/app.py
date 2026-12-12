"""
Exp 17 - RAG endpoint (FastAPI)

Run:    python app.py
Open:   http://127.0.0.1:8000          (web page)
        http://127.0.0.1:8000/docs     (try the /ask endpoint directly)
"""
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

import rag   # loads the embedding model, Chroma, MongoDB and OpenAI once

app = FastAPI(title="HR RAG endpoint")


class AskRequest(BaseModel):
    question: str
    k: int = rag.TOP_K          # how many chunks to retrieve (default from Exp 16)
    session_id: str = "web"


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/ask")
def ask(req: AskRequest):
    """Question in -> answer + citations + retrieved chunks out."""
    return rag.answer(req.question, req.k, req.session_id)


@app.get("/history")
def history(limit: int = 10):
    """Last questions and answers, read back from MongoDB."""
    rows = rag.conversations.find({}, {"_id": 0, "question": 1, "answer": 1, "created_at": 1})
    return list(rows.sort("created_at", -1).limit(limit))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
