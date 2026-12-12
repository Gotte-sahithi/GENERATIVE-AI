"""
OPTIONAL (Exp 15 extension) - IVF vs HNSW with FAISS
pip install faiss-cpu

IVF (Inverted File index):
  * splits the vectors into `nlist` clusters (like dividing a library into shelves)
  * at search time looks only inside the `nprobe` closest clusters
  * small nprobe -> fast, may miss neighbours     large nprobe -> slower, higher recall

Run:   python ivf_tradeoff_faiss.py
"""
import time

import faiss
import numpy as np

K, N, D = 10, 20000, 384
rng = np.random.default_rng(0)
data = rng.normal(size=(N, D)).astype(np.float32)
faiss.normalize_L2(data)
queries = rng.normal(size=(200, D)).astype(np.float32)
faiss.normalize_L2(queries)

flat = faiss.IndexFlatIP(D)                       # exact search (inner product = cosine here)
flat.add(data)
t0 = time.perf_counter()
_, truth = flat.search(queries, K)
print(f"Exact (Flat):        recall 1.000   {(time.perf_counter() - t0) * 1000 / len(queries):.3f} ms/query")


def recall(found):
    return np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth)])


# IVF: 100 clusters
ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(D), D, 100, faiss.METRIC_INNER_PRODUCT)
ivf.train(data)
ivf.add(data)
for nprobe in [1, 2, 4, 8, 16, 32]:
    ivf.nprobe = nprobe
    t0 = time.perf_counter()
    _, found = ivf.search(queries, K)
    ms = (time.perf_counter() - t0) * 1000 / len(queries)
    print(f"IVF  nprobe={nprobe:<3}      recall {recall(found):.3f}   {ms:.3f} ms/query")

# HNSW: 16 neighbours per node
hnsw = faiss.IndexHNSWFlat(D, 16, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = 100
hnsw.add(data)
for ef in [10, 20, 40, 80, 160, 320]:
    hnsw.hnsw.efSearch = ef
    t0 = time.perf_counter()
    _, found = hnsw.search(queries, K)
    ms = (time.perf_counter() - t0) * 1000 / len(queries)
    print(f"HNSW efSearch={ef:<4}   recall {recall(found):.3f}   {ms:.3f} ms/query")
