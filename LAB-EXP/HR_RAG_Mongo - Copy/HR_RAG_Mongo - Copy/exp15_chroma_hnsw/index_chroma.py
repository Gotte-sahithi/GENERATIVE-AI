"""
Exp 15 (Part A) - Index the chunk embeddings in Chroma
MongoDB chunks -> sentence-transformers -> vectors -> Chroma (HNSW index)

Chroma stores only:  chunk id + vector + small metadata (doc_id, page).
The full text stays in MongoDB (the system of record).

Run:   python index_chroma.py      (needs Exp 14 done first)
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
import chromadb
from sentence_transformers import SentenceTransformer

from config import (CHROMA_COLLECTION, CHROMA_DIR, CHUNKS_COLLECTION, EMBED_MODEL, TOP_K, get_db)

# ---------------------------------------------------------------
# STEP 1: read the chunks from MongoDB
# ---------------------------------------------------------------
mongo = get_db()[CHUNKS_COLLECTION]
chunks = list(mongo.find({}, {"text": 1, "doc_id": 1, "page": 1}).sort("_id", 1))
if not chunks:
    raise SystemExit("No chunks in MongoDB. Run Exp 14 (ingest.py) first.")
print(f"STEP 1  Read {len(chunks)} chunks from MongoDB")

# ---------------------------------------------------------------
# STEP 2: embed with sentence-transformers (first run downloads the model, ~90 MB)
# ---------------------------------------------------------------
model = SentenceTransformer(EMBED_MODEL)
t0 = time.time()
vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True)
print(f"STEP 2  Embedded {vectors.shape[0]} chunks -> {vectors.shape[1]} numbers each "
      f"({time.time() - t0:.1f} s)")

# ---------------------------------------------------------------
# STEP 3: store in Chroma (persistent, on disk in common/chroma_db)
# HNSW settings: space = cosine, max_neighbors (M) = 16, ef_construction = 100, ef_search = 50
# ---------------------------------------------------------------
client = chromadb.PersistentClient(path=str(CHROMA_DIR))
try:
    client.delete_collection(CHROMA_COLLECTION)          # start fresh every time
except Exception:
    pass
collection = client.create_collection(
    name=CHROMA_COLLECTION,
    configuration={"hnsw": {"space": "cosine", "max_neighbors": 16,
                            "ef_construction": 100, "ef_search": 50}},
)
collection.add(
    ids=[c["_id"] for c in chunks],
    embeddings=vectors.tolist(),
    metadatas=[{"doc_id": c["doc_id"], "page": c["page"]} for c in chunks],
)
print(f"STEP 3  Chroma collection '{CHROMA_COLLECTION}' now holds {collection.count()} vectors "
      f"(saved in {CHROMA_DIR})")

# ---------------------------------------------------------------
# STEP 4: test search - Chroma gives ids, MongoDB gives the text
# ---------------------------------------------------------------
question = "How many sick days do I get per year?"
q_vec = model.encode(question, normalize_embeddings=True)
result = collection.query(query_embeddings=[q_vec.tolist()], n_results=TOP_K)

print(f"\nSTEP 4  Test question: {question}")
for rank, (cid, dist) in enumerate(zip(result["ids"][0], result["distances"][0]), start=1):
    doc = mongo.find_one({"_id": cid})
    similarity = 1 - dist                                 # Chroma cosine distance = 1 - similarity
    print(f"  {rank}. score {similarity:.3f} | {doc['title']}, page {doc['page']}")
    print(f"     {doc['text'][:110]}...")
