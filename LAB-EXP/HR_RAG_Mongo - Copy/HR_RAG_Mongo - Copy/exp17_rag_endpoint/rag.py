
"""
Exp 17 - RAG pipeline using Ollama
"""

import re
import sys
import json
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    CHUNKS_COLLECTION,
    CONVERSATIONS_COLLECTION,
    EMBED_MODEL,
    MIN_SCORE,
    TOP_K,
    get_db,
)

NOT_FOUND = "I'm not sure based on current HR policies."
MAX_CONTEXT_CHARS = 4000

# Ollama settings
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"


# Load everything once
model = SentenceTransformer(EMBED_MODEL)

collection = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
).get_collection(CHROMA_COLLECTION)

db = get_db()
chunks_col = db[CHUNKS_COLLECTION]
conversations = db[CONVERSATIONS_COLLECTION]


SYSTEM_PROMPT = f"""
You are an HR Support Assistant for ABC Inc.

Rules:
1. Answer ONLY using the numbered SOURCES provided.
2. Do not use outside knowledge.
3. Cite every fact using source numbers such as [1] or [2].
4. If the sources do not contain the answer, reply exactly:
   "{NOT_FOUND}"
5. Keep answers clear and short, at most 5 sentences.
"""


# Generate answer using Ollama
def generate_with_ollama(question, context):

    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    f"SOURCES:\n{context}\n\n"
                    f"QUESTION: {question}"
                )
            }
        ],
        "options": {
            "temperature": 0
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        return result["message"]["content"].strip()

    except urllib.error.URLError as e:
        raise RuntimeError(
            "Cannot connect to Ollama. Start Ollama and check "
            "that llama3.2 is installed."
        ) from e


# Step 1 + 2: Retrieve from Chroma and fetch from MongoDB
def retrieve(question, k=TOP_K):

    q_vec = model.encode(
        question,
        normalize_embeddings=True
    )

    res = collection.query(
        query_embeddings=[q_vec.tolist()],
        n_results=k
    )

    ids = res["ids"][0]
    distances = res["distances"][0]

    docs = {
        d["_id"]: d
        for d in chunks_col.find({"_id": {"$in": ids}})
    }

    retrieved = []

    for cid, dist in zip(ids, distances):

        if cid in docs:
            d = docs[cid]

            retrieved.append({
                "chunk_id": cid,
                "score": round(1 - dist, 3),
                "title": d["title"],
                "page": d["page"],
                "doc_id": d["doc_id"],
                "text": d["text"]
            })

    return retrieved


# Step 4: Build context
def build_context(retrieved):

    sources = []
    seen = set()
    used_chars = 0

    for r in retrieved:

        if r["text"] in seen:
            continue

        if used_chars + len(r["text"]) > MAX_CONTEXT_CHARS:
            break

        seen.add(r["text"])
        used_chars += len(r["text"])
        sources.append(r)

    context = "\n\n".join(
        f"[{n}] ({s['title']}, page {s['page']})\n{s['text']}"
        for n, s in enumerate(sources, start=1)
    )

    return context, sources


# Complete RAG pipeline
def answer(question, k=TOP_K, session_id="default"):

    retrieved = retrieve(question, k)

    if not retrieved or retrieved[0]["score"] < MIN_SCORE:

        reply = NOT_FOUND
        sources = []
        citations = []
        refused = True

    else:

        context, sources = build_context(retrieved)

        # Generate grounded answer using Ollama
        reply = generate_with_ollama(question, context)

        # Extract citations
        used = sorted({
            int(n)
            for n in re.findall(r"\[(\d+)\]", reply)
            if 0 < int(n) <= len(sources)
        })

        citations = [
            {
                "n": n,
                "title": sources[n - 1]["title"],
                "page": sources[n - 1]["page"],
                "chunk_id": sources[n - 1]["chunk_id"]
            }
            for n in used
        ]

        refused = NOT_FOUND.lower() in reply.lower()

    # Save conversation in MongoDB
    conversations.insert_one({
        "session_id": session_id,
        "question": question,
        "answer": reply,
        "refused": refused,
        "chunk_ids": [r["chunk_id"] for r in retrieved],
        "scores": [r["score"] for r in retrieved],
        "citations": citations,
        "created_at": datetime.now(timezone.utc)
    })

    return {
        "question": question,
        "answer": reply,
        "refused": refused,
        "citations": citations,
        "retrieved": retrieved
    }
