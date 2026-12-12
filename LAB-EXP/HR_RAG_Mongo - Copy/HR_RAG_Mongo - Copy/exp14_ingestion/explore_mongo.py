"""
Exp 14 - Explore the system of record (run after ingest.py)
Shows why MongoDB is useful: count, filter, search and update by metadata.

Run:   python explore_mongo.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
from config import CHUNKS_COLLECTION, get_db

col = get_db()[CHUNKS_COLLECTION]

# 1. How many chunks does each document have?
print("1. Chunks per document")
for row in col.aggregate([{"$group": {"_id": "$title", "chunks": {"$sum": 1}}}, {"$sort": {"_id": 1}}]):
    print(f"   {row['chunks']:3}  {row['_id']}")

# 2. Filter by metadata: all chunks of the Leave policy, page 2
print("\n2. Leave policy, page 2")
for c in col.find({"doc_id": "doc07_leave", "page": 2}, {"text": 1}).limit(3):
    print(f"   {c['_id']}: {c['text'][:80]}...")

# 3. Simple keyword search on the text (not semantic search - that comes in Exp 15)
print("\n3. Chunks that mention 'parental'")
for c in col.find({"text": {"$regex": "parental", "$options": "i"}}, {"title": 1, "page": 1}):
    print(f"   {c['_id']}  ({c['title']}, page {c['page']})")

# 4. A policy update: mark the Leave policy as version 2 (in real life you would re-ingest the new PDF)
result = col.update_many({"doc_id": "doc07_leave"}, {"$set": {"version": 2}})
print(f"\n4. Policy update: {result.modified_count} Leave-policy chunks now have version 2")
print("   Leave chunks by version:",
      {r["_id"]: r["n"] for r in col.aggregate([{"$match": {"doc_id": "doc07_leave"}},
                                                  {"$group": {"_id": "$version", "n": {"$sum": 1}}}])})
col.update_many({"doc_id": "doc07_leave"}, {"$set": {"version": 1}})   # undo, so the lab can be repeated
