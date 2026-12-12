import math
import re
from collections import Counter

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

EMB_ID = "sentence-transformers/all-MiniLM-L6-v2"   # 384-dim, normalised output
CE_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOKEN_RE = re.compile(r"[a-z0-9]+")
RRF_K = 60


def tokenize(text):
    # "ZPOL-GC-04" -> ["zpol", "gc", "04"]
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.ids = [d["doc_id"] for d in docs]
        self.toks = [tokenize(f'{d["doc_id"]}: {d["text"]}') for d in docs]
        self.k1, self.b, self.N = k1, b, len(docs)
        self.avgdl = sum(map(len, self.toks)) / self.N
        df = Counter()
        for t in self.toks:
            df.update(set(t))
        self.idf = {w: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for w, n in df.items()}
        self.tfs = [Counter(t) for t in self.toks]

    def rank(self, query, n=10):
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tfs):
            dl, s = len(self.toks[i]), 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores.append(s)
        order = sorted(range(self.N), key=lambda i: -scores[i])
        return [self.ids[i] for i in order if scores[i] > 0][:n]


def rrf(rank_lists, k=RRF_K):
    score = {}
    for lst in rank_lists:
        for rank, doc in enumerate(lst, start=1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda d: -score[d])


class Retrieval:
    def __init__(self, docs, chroma_path="chroma_db"):
        self.text = {d["doc_id"]: f'{d["doc_id"]}: {d["text"]}' for d in docs}
        self.emb = SentenceTransformer(EMB_ID)
        self.ce = CrossEncoder(CE_ID)
        self.bm25 = BM25(docs)
        client = chromadb.PersistentClient(path=chroma_path)
        self.col = client.get_collection("policies")

    def dense(self, query, n=10, category=None):
        qv = self.emb.encode([query], normalize_embeddings=True)[0].tolist()
        kwargs = {"where": {"category": category}} if category else {}
        res = self.col.query(query_embeddings=[qv], n_results=n, **kwargs)
        ids = res["ids"][0]
        sims = [1 - d for d in res["distances"][0]]   # cosine similarity
        return ids, sims

    def hybrid(self, query, n=10):
        dense_ids, _ = self.dense(query, n=10)
        return rrf([dense_ids, self.bm25.rank(query, n=10)])[:n]

    def hybrid_rerank(self, query, n=10):
        ids = self.hybrid(query, n=10)
        scores = self.ce.predict([(query, self.text[i]) for i in ids])
        ranked = sorted(zip(ids, scores), key=lambda x: -x[1])
        return [i for i, _ in ranked][:n]
