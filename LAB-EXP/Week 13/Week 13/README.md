# Embeddings Lab: TF-IDF vs BM25 vs Sentence-Transformers

Three search methods answer the same 15 questions over 15 DSA notes.
We count how often each method returns the correct note.

## Files
| File | What it is |
| --- | --- |
| corpus.json | 15 short DSA notes (stacks, queues, heaps, hashing, ...) |
| queries.json | 15 test questions, each with its correct note and a type |
| compare.py | Runs TF-IDF, BM25 and a sentence-transformer, prints and saves the results |
| requirements.txt | Packages to install |

## Question types
| Type | Meaning | Example |
| --- | --- | --- |
| keyword | Uses the same words as the note | "heapify priority queue" |
| paraphrase | Same meaning, different words | "last in first out" |
| multilingual | Telugu, Hindi or Hinglish | "స్టాక్ అంటే ఏమిటి" |

## How to run (Windows, VS Code terminal)
```
cd exp_embeddings
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python compare.py
```
The first run downloads the sentence-transformer model (about 470 MB). Later runs use the saved copy.

## Output
1. One line per question: the best note from each method, with OK (correct) or -- (wrong).
2. A score table: Top-1 correct and Correct-in-top-3 for each method (out of 15).
3. Top-1 correct broken down by question type.
4. Files: results.csv (all answers) and accuracy.png (bar chart).

"(no match)" means the method found no shared word at all (score 0 for every note).
