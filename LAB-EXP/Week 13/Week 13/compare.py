"""Embeddings lab (simple version): TF-IDF vs BM25 vs sentence-transformers.

Run:  python compare_simple.py
Needs corpus.json (notes) and queries.json (questions) in the same folder.
"""
import json
import re

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load the notes and the questions
notes = json.load(open("corpus.json", encoding="utf-8"))
queries = json.load(open("queries.json", encoding="utf-8"))
ids = [n["id"] for n in notes]                          # e.g. "stacks"
texts = [n["title"] + ". " + n["text"] for n in notes]  # e.g. "Stacks. A stack is ..."


def words(text):
    """'Stack, LIFO!' -> ['stack', 'lifo']"""
    return re.findall(r"\w+", text.lower())


# 2. Prepare the three search methods (done once)
tfidf = TfidfVectorizer()
note_tfidf = tfidf.fit_transform(texts)                 # sparse TF-IDF vectors

bm25 = BM25Okapi([words(t) for t in texts])             # k1 = 1.5, b = 0.75

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
note_vecs = model.encode(texts, normalize_embeddings=True)   # dense vectors


def get_scores(method, question):
    """Return one score per note (higher = better match)."""
    if method == "TF-IDF":
        return cosine_similarity(tfidf.transform([question]), note_tfidf)[0]
    if method == "BM25":
        return bm25.get_scores(words(question))
    q_vec = model.encode(question, normalize_embeddings=True)
    return note_vecs @ q_vec                             # cosine similarity


def best_note(scores):
    """Id of the highest-scoring note, or '(no match)' if nothing matched."""
    best = max(range(len(scores)), key=lambda i: scores[i])
    return ids[best] if scores[best] > 0 else "(no match)"


# 3. Ask every question to every method
methods = ["TF-IDF", "BM25", "Dense"]
correct = {"TF-IDF": 0, "BM25": 0, "Dense": 0}

for q in queries:
    print("\nQuestion:", q["query"], "   (correct note:", q["answer"] + ")")
    for m in methods:
        found = best_note(get_scores(m, q["query"]))
        if found == q["answer"]:
            correct[m] += 1
            result = "OK"
        else:
            result = "wrong"
        print(f"   {m:<7} -> {found:<15} {result}")

# 4. Final score
print("\nCorrect answers out of", len(queries))
for m in methods:
    print(f"   {m:<7}: {correct[m]}")