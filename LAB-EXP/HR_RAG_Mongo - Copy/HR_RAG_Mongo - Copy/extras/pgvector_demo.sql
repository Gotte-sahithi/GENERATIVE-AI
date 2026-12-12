-- OPTIONAL - the same idea in PostgreSQL with the pgvector extension
-- Needs PostgreSQL with pgvector installed (e.g. the Docker image pgvector/pgvector:pg17).
-- Run in psql:   \i pgvector_demo.sql

CREATE EXTENSION IF NOT EXISTS vector;

-- One table holds text, metadata AND the vector (like Atlas Vector Search, but in SQL)
CREATE TABLE IF NOT EXISTS hr_chunks (
    id        TEXT PRIMARY KEY,          -- e.g. doc07_leave_p1_c2
    doc_id    TEXT,
    title     TEXT,
    page      INT,
    text      TEXT,
    embedding VECTOR(384)                -- all-MiniLM-L6-v2 gives 384 numbers
);

-- Approximate index: choose ONE
CREATE INDEX IF NOT EXISTS hr_chunks_hnsw ON hr_chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
-- CREATE INDEX hr_chunks_ivf ON hr_chunks
--     USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- Recall vs latency knobs (per session)
SET hnsw.ef_search = 40;        -- HNSW: like Chroma ef_search
-- SET ivfflat.probes = 10;     -- IVF : like FAISS nprobe

-- Semantic search: <=> is cosine distance (smaller = more similar)
-- (the query vector comes from Python: model.encode(question).tolist())
-- SELECT id, title, page, 1 - (embedding <=> '[0.01, -0.02, ...]') AS score
-- FROM hr_chunks
-- WHERE doc_id = 'doc07_leave'          -- metadata filter in plain SQL
-- ORDER BY embedding <=> '[0.01, -0.02, ...]'
-- LIMIT 4;
