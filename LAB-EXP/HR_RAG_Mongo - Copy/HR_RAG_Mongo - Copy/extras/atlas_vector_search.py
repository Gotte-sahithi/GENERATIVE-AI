"""
OPTIONAL - MongoDB Atlas Vector Search (needs a MongoDB Atlas cluster; the free M0 tier works)

Instead of a separate vector store (Chroma), the vectors are stored INSIDE the MongoDB chunk
documents and searched with the $vectorSearch aggregation stage.
    Chroma design :  MongoDB (text)  +  Chroma (vectors)       -> two systems to keep in sync
    Atlas design  :  MongoDB (text + vectors + search)         -> one system

Run:   python atlas_vector_search.py        (after Exp 14; MONGODB_URI must be an Atlas URI)
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
from pymongo.operations import SearchIndexModel
from sentence_transformers import SentenceTransformer

from config import CHUNKS_COLLECTION, EMBED_MODEL, get_db

col = get_db()[CHUNKS_COLLECTION]
model = SentenceTransformer(EMBED_MODEL)

# STEP 1: add an "embedding" field to every chunk document
chunks = list(col.find({}, {"text": 1}))
vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
for c, v in zip(chunks, vectors):
    col.update_one({"_id": c["_id"]}, {"$set": {"embedding": v.tolist()}})
print(f"STEP 1  Stored embeddings inside {len(chunks)} MongoDB documents")

# STEP 2: create the vector search index (once). Atlas builds it in the background.
if "vector_index" not in [ix["name"] for ix in col.list_search_indexes()]:
    col.create_search_index(SearchIndexModel(
        name="vector_index", type="vectorSearch",
        definition={"fields": [
            {"type": "vector", "path": "embedding", "numDimensions": 384, "similarity": "cosine"},
            {"type": "filter", "path": "doc_id"}]}))
print("STEP 2  Waiting for the vector index to be ready ...")
while not all(ix.get("queryable") for ix in col.list_search_indexes("vector_index")):
    time.sleep(5)

# STEP 3: semantic search with $vectorSearch (optionally filtered by metadata)
question = "How many sick days do I get per year?"
pipeline = [
    {"$vectorSearch": {"index": "vector_index", "path": "embedding",
                       "queryVector": model.encode(question, normalize_embeddings=True).tolist(),
                       "numCandidates": 100,      # like ef_search: more candidates = better recall, slower
                       "limit": 4}},
    {"$project": {"title": 1, "page": 1, "text": 1, "score": {"$meta": "vectorSearchScore"}}},
]
print(f"\nSTEP 3  {question}")
for d in col.aggregate(pipeline):
    print(f"  score {d['score']:.3f} | {d['title']}, page {d['page']}: {d['text'][:90]}...")
