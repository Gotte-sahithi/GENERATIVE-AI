"""
Exp 15 (Part B) - HNSW recall against latency in Chroma

Idea:
  * EXACT search compares the query with EVERY vector -> always correct, but slow for big data.
  * HNSW (Chroma's index) walks a graph and checks only some vectors -> fast, but may miss a few.
  * ef_search = how many candidates HNSW keeps while searching.
        small ef_search -> faster, lower recall      large ef_search -> slower, higher recall

Recall@10 = (how many of the TRUE top-10 HNSW found) / 10

Part 1 uses our real HR chunks (a few hundred vectors).
Part 2 uses 20,000 random vectors, because the trade-off only shows up at scale.

Run:   python hnsw_tradeoff.py      (Part 1 needs index_chroma.py done first)
"""
import csv
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))
import chromadb
import matplotlib.pyplot as plt
import numpy as np

from config import CHROMA_COLLECTION, CHROMA_DIR

K = 10                                   # we measure Recall@10
EF_VALUES = [10, 20, 40, 80, 160, 320]   # ef_search values to test
client = chromadb.EphemeralClient()      # in-memory Chroma for the experiment


def exact_top_k(queries, vectors, k):
    """Exact search: dot product with every vector (vectors are normalised, so dot = cosine)."""
    scores = queries @ vectors.T
    return [set(np.argsort(-row)[:k]) for row in scores]


def measure(vectors, queries, ef, name):
    """Build a Chroma HNSW collection with this ef_search, then return (recall, ms per query)."""
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine", "max_neighbors": 16,
                                "ef_construction": 100, "ef_search": ef}})
    for start in range(0, len(vectors), 4000):                       # add in batches
        block = vectors[start:start + 4000]
        col.add(ids=[str(i) for i in range(start, start + len(block))], embeddings=block.tolist())

    t0 = time.perf_counter()
    res = col.query(query_embeddings=queries.tolist(), n_results=K)  # all queries in one call
    ms_per_query = (time.perf_counter() - t0) * 1000 / len(queries)

    truth = exact_top_k(queries, vectors, K)
    found = [set(int(i) for i in ids) for ids in res["ids"]]
    recall = np.mean([len(f & t) / K for f, t in zip(found, truth)])
    client.delete_collection(name)
    return recall, ms_per_query


def run(title, vectors, queries):
    print(f"\n{title}: {len(vectors)} vectors, {len(queries)} queries, Recall@{K}")
    t0 = time.perf_counter()
    exact_top_k(queries, vectors, K)
    exact_ms = (time.perf_counter() - t0) * 1000 / len(queries)
    print(f"  Exact search (numpy):  recall 1.000   {exact_ms:.3f} ms/query")
    rows = []
    for ef in EF_VALUES:
        recall, ms = measure(vectors, queries, ef, "tradeoff")
        rows.append({"ef_search": ef, "recall_at_10": round(recall, 3), "ms_per_query": round(ms, 3)})
        print(f"  HNSW ef_search={ef:<4}   recall {recall:.3f}   {ms:.3f} ms/query")
    return rows, exact_ms


# ---------------------------------------------------------------
# PART 1: real HR chunk vectors (read back from the Exp 15 Part A index)
# ---------------------------------------------------------------
hr = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(CHROMA_COLLECTION)
hr_vectors = np.array(hr.get(include=["embeddings"])["embeddings"], dtype=np.float32)
rng = np.random.default_rng(0)
hr_queries = hr_vectors[rng.choice(len(hr_vectors), 30, replace=False)]
hr_queries = hr_queries + rng.normal(0, 0.05, hr_queries.shape).astype(np.float32)   # similar, not identical
hr_queries /= np.linalg.norm(hr_queries, axis=1, keepdims=True)
run("PART 1  HR chunks", hr_vectors, hr_queries)
print("  -> With only a few hundred vectors, HNSW finds everything: no trade-off yet.")

# ---------------------------------------------------------------
# PART 2: 20,000 random vectors (same 384 dimensions as our embeddings)
# ---------------------------------------------------------------
big = rng.normal(size=(20000, 384)).astype(np.float32)
big /= np.linalg.norm(big, axis=1, keepdims=True)
big_queries = rng.normal(size=(200, 384)).astype(np.float32)
big_queries /= np.linalg.norm(big_queries, axis=1, keepdims=True)
rows, exact_ms = run("PART 2  Large synthetic index", big, big_queries)
print(f"  -> Exact search time grows in direct proportion to the number of vectors:\n"
      f"     at 10 million vectors it would take about {exact_ms * 500:.0f} ms per query,\n"
      f"     while HNSW grows only slowly. That is why vector stores use HNSW / IVF.")

# ---------------------------------------------------------------
# Save the results: CSV + chart
# ---------------------------------------------------------------
with open("hnsw_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

x = [r["ms_per_query"] for r in rows]
y = [r["recall_at_10"] for r in rows]
plt.figure(figsize=(7, 4.5))
plt.plot(x, y, "o-", color="#C00000", linewidth=2, label="Chroma HNSW")
for r in rows:
    plt.annotate(f"ef={r['ef_search']}", (r["ms_per_query"], r["recall_at_10"]),
                 textcoords="offset points", xytext=(6, -12), fontsize=9)
plt.axvline(exact_ms, linestyle="--", color="gray", label=f"Exact search ({exact_ms:.2f} ms)")
plt.xlabel("Latency (ms per query)")
plt.ylabel("Recall@10")
plt.title("HNSW recall vs latency (20,000 vectors)")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("recall_vs_latency.png", dpi=200)
print("\nSaved hnsw_results.csv and recall_vs_latency.png")
