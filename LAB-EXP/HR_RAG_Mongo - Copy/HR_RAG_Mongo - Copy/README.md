# HR_RAG_Mongo – Module III Lab (Experiments 14 to 17)

One HR chatbot built in four stages. Each experiment uses the output of the one before.

```
Exp 14  PDFs → load → clean → metadata → chunk with overlap → MongoDB (system of record)
Exp 15  MongoDB chunks → sentence-transformers → Chroma (HNSW)  + recall vs latency
Exp 16  30 test questions → Hit Rate@k, MRR → choose chunk size and k  → decision.json
Exp 17  /ask endpoint → retrieve → MongoDB text → context → grounded answer + citations
```

| Folder | What is inside |
|---|---|
| `common/` | settings (`config.py`), helpers (`text_utils.py`), `requirements.txt`, `.env_example`, the 10 HR PDFs |
| `exp14_ingestion/` | `ingest.py`, `explore_mongo.py` |
| `exp15_chroma_hnsw/` | `index_chroma.py`, `hnsw_tradeoff.py` |
| `exp16_retrieval_eval/` | `golden.json` (30 questions), `evaluate.py` |
| `exp17_rag_endpoint/` | `rag.py`, `app.py` (FastAPI), `chatbot.py`, `static/index.html` |
| `extras/` | optional: FAISS IVF vs HNSW, MongoDB Atlas Vector Search, pgvector SQL |

---

## Step 0 – One-time setup (Python 3.11 – 3.14)

```
cd HR_RAG_Mongo
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r common\requirements.txt
```

### MongoDB – choose ONE

**A. MongoDB Atlas (free, recommended, nothing to install)**
1. Sign up at mongodb.com/atlas → **Create** a free **M0** cluster.
2. **Database Access** → Add a database user (username + password).
3. **Network Access** → Add IP Address → *Add current IP* (for a lab: `0.0.0.0/0`).
4. **Connect → Drivers → Python** → copy the string `mongodb+srv://USER:PASSWORD@cluster0.xxxx.mongodb.net/`

**B. Local MongoDB**
Install *MongoDB Community Server* (it installs as a Windows service) and *MongoDB Compass*.
Connection string: `mongodb://localhost:27017`

### Create `common\.env`

```
copy common\.env_example common\.env
```
Open `common\.env` in VS Code and fill in (no quotes, no spaces around `=`):
```
MONGODB_URI=mongodb+srv://USER:PASSWORD@cluster0.xxxx.mongodb.net/
OPENAI_API_KEY=sk-proj-...
MODEL=gpt-4o-mini
OPENAI_API_BASE=
```
The OpenAI key is needed only in Exp 17.

---

## Exp 14 – Ingestion pipeline → MongoDB

**Aim:** load, clean, add metadata and chunk with overlap; store the chunks in MongoDB.

```
cd exp14_ingestion
python ingest.py
python ingest.py          # run again: "added 0 ... unchanged 141" (idempotent)
python explore_mongo.py
```

**What you will see**
- STEP 1: 26 pages from 10 PDFs.
- STEP 2: RAW text has every word on its own line (`'Document\n \n1:\n \nWelcome...'`, 2,903 characters); CLEAN text is normal prose (2,163 characters) – cleaning removed about 25% noise.
- STEP 3: chunk size 600, overlap 100 → about 141 chunks; the end of chunk 0 is repeated at the start of chunk 1.
- STEP 5: `added 141`, then on the second run `unchanged 141`.
- One stored record with all metadata: `_id, doc_id, title, source, page, chunk_index, n_chars, hash, version, chunk_size, chunk_overlap, created_at`.
- `explore_mongo.py`: chunks per document, filter by document + page, keyword search, and a policy update by `doc_id` + `version`.

**Look in MongoDB Compass / Atlas → Browse Collections → `hr_rag.chunks`.**

**Viva questions**
1. Why do we clean PDF text before chunking? 2. Why does every chunk store a `hash`? 3. Why are chunks made inside one page? (citations) 4. What does "system of record" mean? 5. How would you replace only the Leave policy after it changes?

---

## Exp 15 – Chroma index + HNSW recall vs latency

**Aim:** index the embeddings in Chroma; measure HNSW recall against latency.

```
cd ..\exp15_chroma_hnsw
python index_chroma.py        # first run downloads all-MiniLM-L6-v2 (~90 MB)
python hnsw_tradeoff.py
```

**What you will see**
- `index_chroma.py`: 141 chunks → 384 numbers each → Chroma collection `hr_chunks` (saved in `common\chroma_db`). Test question "How many sick days do I get per year?" → top chunks from the Leave policy, page 1. **Chroma returns ids; the text is fetched from MongoDB.**
- `hnsw_tradeoff.py`
  - Part 1 (141 HR vectors): recall 1.000 for every `ef_search` → with small data there is no trade-off.
  - Part 2 (20,000 vectors): small `ef_search` → lower recall, faster; large `ef_search` → recall close to 1.0, slower.
  - Files: `hnsw_results.csv`, `recall_vs_latency.png`.
- Note: at 20,000 vectors plain numpy exact search is still fast. The script prints how exact search grows with size (10 million vectors ≈ 500 × slower), which is why real systems use HNSW / IVF.

**Optional:** `extras\ivf_tradeoff_faiss.py` (`pip install faiss-cpu`) compares IVF (`nprobe`) with HNSW (`efSearch`).

**Viva questions**
1. What does Chroma store and what stays in MongoDB? 2. What is HNSW? 3. What does `ef_search` control? 4. Define Recall@10. 5. Why does the trade-off appear only with many vectors? 6. How is IVF different from HNSW?

---

## Exp 16 – Hit Rate@k and MRR → choose chunk size and k

**Aim:** measure retrieval and choose chunk size and k by measurement.

```
cd ..\exp16_retrieval_eval
python evaluate.py
```

**How it works**
- `golden.json`: 30 questions (direct, paraphrase, Telugu, Hindi), each with the correct document and page(s).
- A retrieved chunk is correct if it is from the right document **and** page.
- For chunk sizes 300 / 600 / 1000 (15% overlap) it prints: number of chunks, Hit@1, Hit@3, Hit@5, MRR, NDCG@5.
- Picks the size with the best Hit@5 (then MRR), then the smallest k whose Hit@k is within 0.02 of Hit@10.
- Lists the **failure cases** (question, wanted doc/page, what was retrieved).
- Saves `results_chunk_size.csv`, `hit_at_k.png` and **`common\decision.json`**.

**Then re-run** `exp14_ingestion\ingest.py` and `exp15_chroma_hnsw\index_chroma.py` – they read `decision.json` and rebuild MongoDB and Chroma with the chosen settings.

**Formulas**
- Hit Rate@k = (questions with a correct chunk in the top k) ÷ (all questions)
- MRR = average of 1 ÷ (rank of the first correct chunk)   (0 if none in the top 10)

**Expected failure types:** Telugu/Hindi questions (all-MiniLM-L6-v2 is an English model), paraphrases with no shared meaning words, answers split across two chunks.

**Viva questions**
1. Hit@3 = 0.80 – what does it mean? 2. Two questions: first correct chunk at rank 1 and rank 4 – compute MRR. (Answer: (1 + 0.25) ÷ 2 = 0.625) 3. Why judge by document + page instead of chunk id? 4. Why not always choose a large k? 5. Why might Telugu questions fail?

---

## Exp 17 – RAG endpoint: context, grounded generation, citations

**Aim:** build the RAG endpoint.

```
cd ..\exp17_rag_endpoint
python chatbot.py          # quick test in the terminal
python app.py              # then open http://127.0.0.1:8000  (API docs: /docs)
```

**Pipeline in `rag.py`**
1. Retrieve – embed the question, Chroma top-k (k from Exp 16).
2. Fetch – full text, title and page from MongoDB.
3. Check – if the best score < 0.30, answer "I’m not sure based on current HR policies." without calling the LLM.
4. Context construction – numbered sources `[1] (Leave and Time Off Policies, page 1)`, duplicates removed, max 4,000 characters.
5. Grounded generation – GPT-4o-mini must use only the sources and cite `[1]`, `[2]`.
6. Citations – the source numbers used in the answer → title + page.
7. Log – question, answer, chunk ids and scores saved in MongoDB `hr_rag.conversations` (see `/history`).

**Demo questions** (expected behaviour; exact scores vary by model version)

| Question | What to observe |
|---|---|
| How many sick days do I get per year? | Correct answer with [1] → Leave policy, page 1 |
| Can I wear jeans to work? | Paraphrase → General Employment Policies, page 2 |
| What is the CEO's salary? | Not in the documents → "I’m not sure..." |
| సెలవులు ఎన్ని రోజులు ఇస్తారు? | Failure case: English embedding model, low scores |
| Change k from 4 to 2 | Fewer sources – sometimes a missing detail |

**Viva questions**
1. Why does Chroma return only ids? 2. What is "grounded generation"? 3. Why number the sources? 4. When does the system refuse to answer? 5. Why log every answer in MongoDB?

---

## Optional extras

| File | Topic |
|---|---|
| `extras\ivf_tradeoff_faiss.py` | IVF vs HNSW recall–latency with FAISS |
| `extras\atlas_vector_search.py` | Vectors inside MongoDB Atlas + `$vectorSearch` (Atlas URI needed) |
| `extras\pgvector_demo.sql` | The same design in PostgreSQL + pgvector (HNSW / IVFFlat index) |

## Common problems

| Message | Fix |
|---|---|
| `Cannot connect to MongoDB` | Check `MONGODB_URI`; Atlas: add your IP in Network Access; local: start the MongoDB service |
| `No chunks in MongoDB` | Run Exp 14 first |
| `Collection [hr_chunks] does not exist` | Run `exp15_chroma_hnsw\index_chroma.py` first |
| `OPENAI_API_KEY is empty` | Add the key to `common\.env` |
| Port 8000 already in use | Stop the old server (Ctrl+C) or change the port in `app.py` |
