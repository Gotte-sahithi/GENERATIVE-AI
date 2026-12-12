"""
Exp 14 - Ingestion pipeline
Load PDFs -> clean -> add metadata -> chunk with overlap -> store in MongoDB (system of record)

Run:   python ingest.py
Run it twice: the second run adds nothing (idempotent), because every chunk has a hash.
"""
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))   # use the shared common folder for files
from config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS_COLLECTION, DOCS_DIR, get_db
from text_utils import chunk_text, clean, load_pages

# ---------------------------------------------------------------
# STEP 1: LOAD - read every PDF page by page
# ---------------------------------------------------------------
pages = load_pages(DOCS_DIR)
print(f"STEP 1  Loaded {len(pages)} pages from {len(set(p['file'] for p in pages))} PDF files")

# ---------------------------------------------------------------
# STEP 2: CLEAN - show the difference on the first page
# ---------------------------------------------------------------
first = pages[0]
print("\nSTEP 2  Cleaning example (first page)")
print("  RAW  :", repr(first["raw_text"][:90]), f"... ({len(first['raw_text'])} characters)")
print("  CLEAN:", clean(first["raw_text"])[:90], f"... ({len(clean(first['raw_text']))} characters)") #cleaning

# ---------------------------------------------------------------
# STEP 3 + 4: CHUNK WITH OVERLAP and ADD METADATA
# Chunks are made inside each page, so every chunk knows its page (for citations).
# ---------------------------------------------------------------
records = []
for p in pages:
    text = clean(p["raw_text"]) 
    for i, chunk in enumerate(chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
        records.append({
            "_id": f"{p['doc_id']}_p{p['page']}_c{i}",          # unique chunk id
            "doc_id": p["doc_id"],                               # which document
            "title": p["title"],                                 # for citations
            "source": p["file"],
            "page": p["page"],
            "chunk_index": i,
            "text": chunk,
            "n_chars": len(chunk),
            "hash": hashlib.sha256(chunk.encode("utf-8")).hexdigest(),   # detects duplicates / changes
            "version": 1,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "created_at": datetime.now(timezone.utc),
        })
print(f"\nSTEP 3  Chunk size = {CHUNK_SIZE} characters, overlap = {CHUNK_OVERLAP}  ->  {len(records)} chunks")

# Show the overlap between the first two chunks of one page
two = [r for r in records if r["chunk_index"] in (0, 1)][:2]
if len(two) == 2 and two[0]["page"] == two[1]["page"]:
    print("  End of chunk 0  : ...", two[0]["text"][-80:])
    print("  Start of chunk 1:", two[1]["text"][:80], "...")

# ---------------------------------------------------------------
# STEP 5: STORE IN MONGODB (system of record)
# ---------------------------------------------------------------
db = get_db() ##connect to MongoDB
col = db[CHUNKS_COLLECTION]
col.create_index("doc_id")
col.create_index("hash")

added = updated = unchanged = 0
for r in records:
    old = col.find_one({"_id": r["_id"]}, {"hash": 1})
    if old and old["hash"] == r["hash"]:
        unchanged += 1                                   # same text already stored -> skip
        continue
    col.replace_one({"_id": r["_id"]}, r, upsert=True)   # insert new, or replace changed chunk
    if old:
        updated += 1
    else:
        added += 1

# Remove chunks that no longer exist (e.g. after changing the chunk size)
removed = col.delete_many({"_id": {"$nin": [r["_id"] for r in records]}}).deleted_count

print(f"\nSTEP 5  MongoDB '{db.name}.{CHUNKS_COLLECTION}':  added {added}, updated {updated}, "
      f"unchanged {unchanged}, removed {removed}")
print(f"        Total chunks stored: {col.count_documents({})}")

sample = col.find_one({}, {"text": 0})
print("\nOne stored record (text hidden):")
for key, value in sample.items():
    print(f"  {key:14}: {value}")
