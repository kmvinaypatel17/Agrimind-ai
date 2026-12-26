"""Hybrid search: FAISS vectors + BM25, merged by reciprocal rank fusion, then reranked.
Chunks and embeddings are kept in SQLite."""
import os, re, sqlite3
from functools import lru_cache
import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.data.load_data import ROOT
from src.rag.ingest import chunk

tokens = lambda s: re.findall(r"\w+", s.lower())

@lru_cache
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))

@lru_cache
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def embed(texts):
    return _embedder().encode(texts, normalize_embeddings=True)

def rerank(query, texts):
    return _reranker().predict([(query, t) for t in texts])

class Store:
    def __init__(self, path=ROOT / "storage" / "rag.db", embed_fn=embed, rerank_fn=rerank):
        path.parent.mkdir(exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS chunks(source TEXT, page INT, text TEXT, vec BLOB)")
        self.embed, self.rerank = embed_fn, rerank_fn
        self._load()

    def _load(self):
        rows = self.db.execute("SELECT source, page, text, vec FROM chunks").fetchall()
        self.docs = [{"source": s, "page": p, "text": t} for s, p, t, _ in rows]
        self.index = self.bm25 = None
        if rows:
            vecs = np.stack([np.frombuffer(r[3], dtype="float32") for r in rows])
            self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)
            self.bm25 = BM25Okapi([tokens(d["text"]) for d in self.docs])

    def add(self, path):
        chunks = chunk(path)
        if not chunks:
            return 0
        vecs = np.asarray(self.embed([c["text"] for c in chunks]), dtype="float32")
        with self.db:
            self.db.execute("DELETE FROM chunks WHERE source=?", (path.name,))
            self.db.executemany("INSERT INTO chunks VALUES(?,?,?,?)",
                                [(c["source"], c["page"], c["text"], v.tobytes()) for c, v in zip(chunks, vecs)])
        self._load()
        return len(chunks)

    def search(self, query, k=4, mode="rerank"):
        """mode: vector, bm25, hybrid or rerank."""
        if not self.docs:
            return []
        n = min(20, len(self.docs))
        ranks = []
        if mode != "bm25":
            q = np.asarray(self.embed([query]), dtype="float32")
            ranks.append(self.index.search(q, n)[1][0].tolist())
        if mode != "vector":
            ranks.append(np.argsort(self.bm25.get_scores(tokens(query)))[::-1][:n].tolist())
        fused = {}
        for ranking in ranks:
            for r, i in enumerate(ranking):
                fused[i] = fused.get(i, 0) + 1 / (60 + r)
        ids = sorted(fused, key=fused.get, reverse=True)
        if mode == "rerank":
            scores = self.rerank(query, [self.docs[i]["text"] for i in ids])
            ids = [i for _, i in sorted(zip(scores, ids), reverse=True)]
        return [self.docs[i] for i in ids[:k]]
