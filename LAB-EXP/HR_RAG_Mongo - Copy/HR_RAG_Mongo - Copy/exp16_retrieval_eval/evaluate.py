"""
Exp 16 - Measure retrieval with Hit Rate@k and MRR; choose chunk size and k by measurement

golden.json = 30 test questions, each with the correct document and page(s).
A retrieved chunk is "relevant" if it comes from the correct document AND one of the correct pages.
(We judge by document + page, not chunk id, because chunk ids change when the chunk size changes.)

Metrics (for each question, look at the ranked list of retrieved chunks):
  Hit Rate@k : 1 if a relevant chunk is anywhere in the top k, else 0      -> averaged over questions
  MRR        : 1 / (rank of the FIRST relevant chunk), 0 if none in top 10 -> averaged over questions
  NDCG@5     : (extra) rewards relevant chunks placed higher in the top 5

Run:   python evaluate.py
"""
import csv
import json
import math
import sys
from datetime import date
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
import chromadb
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

from config import DECISION_FILE, DOCS_DIR, EMBED_MODEL
from text_utils import chunk_text, clean, load_pages

CHUNK_SIZES = [300, 600, 1000]   # the chunk sizes we compare (characters)
OVERLAP_RATIO = 0.15             # overlap = 15% of the chunk size
MAX_K = 10                       # we look at the top 10 results

golden = json.loads(Path("golden.json").read_text(encoding="utf-8"))
pages = load_pages(DOCS_DIR)
for p in pages:
    p["text"] = clean(p["raw_text"])

model = SentenceTransformer(EMBED_MODEL)
q_vectors = model.encode([g["question"] for g in golden], normalize_embeddings=True)
client = chromadb.EphemeralClient()


def is_relevant(meta, g):
    return meta["doc_id"] == g["doc_id"] and meta["page"] in g["pages"]


def retrieve_for_size(size):
    """Chunk all pages with this size, index them in Chroma, return (chunk count, results per question)."""
    overlap = int(size * OVERLAP_RATIO)
    metas, texts = [], []
    for p in pages:
        for c in chunk_text(p["text"], size, overlap):
            metas.append({"doc_id": p["doc_id"], "page": p["page"]})
            texts.append(c)
    vectors = model.encode(texts, normalize_embeddings=True)

    name = f"size_{size}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name=name, configuration={"hnsw": {"space": "cosine"}})
    col.add(ids=[str(i) for i in range(len(texts))], embeddings=vectors.tolist(), metadatas=metas)
    res = col.query(query_embeddings=q_vectors.tolist(), n_results=MAX_K)

    results = []
    for g, ids, dists in zip(golden, res["ids"], res["distances"]):
        ranked = [metas[int(i)] for i in ids]
        results.append({
            "relevant": [is_relevant(m, g) for m in ranked],                    # True/False per rank
            "top": [(m["doc_id"], m["page"], round(1 - d, 3)) for m, d in zip(ranked, dists)],
            "n_relevant_total": sum(is_relevant(m, g) for m in metas),          # needed for NDCG
        })
    return len(texts), results


def hit_at(results, k):
    return sum(any(r["relevant"][:k]) for r in results) / len(results)


def mrr(results):
    total = 0
    for r in results:
        if True in r["relevant"]:
            total += 1 / (r["relevant"].index(True) + 1)
    return total / len(results)


def ndcg_at(results, k):
    total = 0
    for r in results:
        dcg = sum(1 / math.log2(i + 2) for i, rel in enumerate(r["relevant"][:k]) if rel)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, r["n_relevant_total"])))
        total += dcg / ideal if ideal else 0
    return total / len(results)


# ---------------------------------------------------------------
# EXPERIMENT 1: compare chunk sizes
# ---------------------------------------------------------------
print(f"{len(golden)} golden questions, model {EMBED_MODEL}\n")
print(f"{'Chunk size':>10} {'Chunks':>7} {'Hit@1':>7} {'Hit@3':>7} {'Hit@5':>7} {'MRR':>7} {'NDCG@5':>7}")
summary, all_results = [], {}
for size in CHUNK_SIZES:
    n_chunks, results = retrieve_for_size(size)
    all_results[size] = results
    row = {"chunk_size": size, "chunks": n_chunks,
           "hit@1": round(hit_at(results, 1), 3), "hit@3": round(hit_at(results, 3), 3),
           "hit@5": round(hit_at(results, 5), 3), "mrr": round(mrr(results), 3),
           "ndcg@5": round(ndcg_at(results, 5), 3)}
    summary.append(row)
    print(f"{size:>10} {n_chunks:>7} {row['hit@1']:>7} {row['hit@3']:>7} {row['hit@5']:>7} "
          f"{row['mrr']:>7} {row['ndcg@5']:>7}")

with open("results_chunk_size.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

# Choose the size with the best Hit@5, then best MRR; if tied, the smaller size wins
best = max(summary, key=lambda r: (r["hit@5"], r["mrr"], -r["chunk_size"]))
best_size = best["chunk_size"]
print(f"\nChosen chunk size: {best_size} (highest Hit@5, then MRR)")

# ---------------------------------------------------------------
# EXPERIMENT 2: choose k for the chosen chunk size
# Rule: the smallest k whose Hit@k is within 0.02 of Hit@10 (more chunks add little after that)
# ---------------------------------------------------------------
results = all_results[best_size]
hits = {k: hit_at(results, k) for k in range(1, MAX_K + 1)}
print("\nHit@k for the chosen size:")
print("  " + "  ".join(f"k={k}: {h:.2f}" for k, h in hits.items()))
best_k = min(k for k, h in hits.items() if h >= hits[MAX_K] - 0.02)
print(f"Chosen k: {best_k}  (prompt will hold about {best_k} x {best_size} = {best_k * best_size} characters)")

plt.figure(figsize=(7, 4.5))
for size in CHUNK_SIZES:
    plt.plot(range(1, MAX_K + 1), [hit_at(all_results[size], k) for k in range(1, MAX_K + 1)],
             "o-", label=f"chunk size {size}")
plt.axvline(best_k, linestyle="--", color="gray", label=f"chosen k = {best_k}")
plt.xlabel("k (chunks retrieved)")
plt.ylabel("Hit Rate@k")
plt.title("Hit Rate@k for different chunk sizes")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("hit_at_k.png", dpi=200)

# ---------------------------------------------------------------
# FAILURE CASES: questions with no relevant chunk in the top k
# ---------------------------------------------------------------
print(f"\nFailure cases (no correct chunk in the top {best_k}):")
for g, r in zip(golden, results):
    if not any(r["relevant"][:best_k]):
        got = ", ".join(f"{d} p{p} ({s})" for d, p, s in r["top"][:3])
        print(f"  [{g['type']:<10}] {g['question']}\n      want {g['doc_id']} p{g['pages']}   got {got}")

# ---------------------------------------------------------------
# Save the decision - Exp 14, 15 and 17 read it from common/decision.json
# ---------------------------------------------------------------
decision = {"chunk_size": best_size, "chunk_overlap": int(best_size * OVERLAP_RATIO), "k": best_k,
            "measured": best, "date": str(date.today())}
DECISION_FILE.write_text(json.dumps(decision, indent=2), encoding="utf-8")
print(f"\nSaved results_chunk_size.csv, hit_at_k.png and {DECISION_FILE.name}")
print("NEXT: re-run Exp 14 (ingest.py) and Exp 15 (index_chroma.py) so MongoDB and Chroma use these settings.")
