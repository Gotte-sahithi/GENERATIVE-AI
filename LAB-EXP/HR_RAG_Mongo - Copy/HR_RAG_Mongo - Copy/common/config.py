"""
Shared settings for all experiments (Exp 14 - 17).
Every experiment script does:   from config import ...
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

COMMON_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------
# 1. Secrets and connection strings come from common/.env
# ---------------------------------------------------------------
load_dotenv(COMMON_DIR / ".env", override=True, encoding="utf-8-sig")

MONGODB_URI = os.getenv("MONGODB_URI") or "mongodb://localhost:27017"   # Atlas: mongodb+srv://...
DB_NAME = "hr_rag"
CHUNKS_COLLECTION = "chunks"              # system of record: chunk text + metadata
CONVERSATIONS_COLLECTION = "conversations"  # Exp 17: every question and answer

OPENAI_API_KEY = (os.getenv("OPENAI_API_KEY") or "").strip()
OPENAI_API_BASE = (os.getenv("OPENAI_API_BASE") or "").strip() or None
CHAT_MODEL = (os.getenv("MODEL") or "gpt-4o-mini").strip()

# ---------------------------------------------------------------
# 2. Folders
# ---------------------------------------------------------------
DOCS_DIR = COMMON_DIR / "documents"       # the 10 HR PDFs
CHROMA_DIR = COMMON_DIR / "chroma_db"     # Exp 15 saves the vector index here
CHROMA_COLLECTION = "hr_chunks"

# ---------------------------------------------------------------
# 3. Embedding model (sentence-transformers, runs on your laptop, free)
# ---------------------------------------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # 384 numbers per text

# ---------------------------------------------------------------
# 4. Chunking and retrieval settings
#    Exp 16 measures these and saves the best values in decision.json.
#    If decision.json exists, its values are used automatically.
# ---------------------------------------------------------------
CHUNK_SIZE = 600       # characters per chunk
CHUNK_OVERLAP = 100    # characters repeated between neighbouring chunks
TOP_K = 4              # how many chunks to retrieve per question

DECISION_FILE = COMMON_DIR / "decision.json"
if DECISION_FILE.exists():
    _d = json.loads(DECISION_FILE.read_text(encoding="utf-8"))
    CHUNK_SIZE = _d.get("chunk_size", CHUNK_SIZE)
    CHUNK_OVERLAP = _d.get("chunk_overlap", CHUNK_OVERLAP)
    TOP_K = _d.get("k", TOP_K)

MIN_SCORE = 0.30       # Exp 17: if the best chunk scores below this, refuse to answer


# ---------------------------------------------------------------
# Helper: connect to MongoDB and stop with a clear message if it fails
# ---------------------------------------------------------------
def get_db():
    from pymongo import MongoClient
    client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=8000)
    try:
        client.admin.command("ping")
    except Exception as e:
        raise SystemExit(
            f"\nCannot connect to MongoDB at: {MONGODB_URI.split('@')[-1]}\n"
            f"Reason: {e}\n"
            "Check MONGODB_URI in common/.env (Atlas: also allow your IP in Network Access;\n"
            "local: make sure the MongoDB service is running).\n")
    return client[DB_NAME]
