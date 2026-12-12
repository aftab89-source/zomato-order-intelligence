"""Task 3: compare dense, BM25, hybrid (RRF k=60) and cross-encoder retrievers
on the 16 golden questions. Reports the rank of expected_doc_id (or 'miss' if
not in the top 10), Hit Rate@3 and MRR for each retriever."""

import glob
import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# ---- SETTINGS: make these match scripts/partD_build_index.py ----
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "policies"          # None = use the first collection found
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# ------------------------------------------------------------------

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K = 10
RRF_K = 60
OUT_FILE = Path("reports/partD_retrieval_table.md")


def tokenize(text):
    """Letter-and-digit tokeniser: ZPOL-GC-04 -> zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


def find_golden_file():
    candidates = [p for p in glob.glob("data/**/*.json", recursive=True)
                  if "golden" in Path(p).name.lower()]
    if not candidates:
        raise SystemExit("No golden questions file found in data/. "
                         "Run Get-ChildItem data -Recurse and paste the output.")
    return candidates[0]


def load_golden(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):  # e.g. {"questions": [...]}
        data = next(v for v in data.values() if isinstance(v, list))
    rows = []
    for item in data:
        q = item.get("question") or item.get("query") or item.get("text")
        d = item.get("expected_doc_id") or item.get("doc_id")
        if q is None or d is None:
            raise SystemExit(f"Unexpected fields in golden file: {list(item)}")
        rows.append((q, d))
    return rows


def doc_id_of(chunk_id, meta, text):
    if meta and meta.get("doc_id"):
        return meta["doc_id"]
    if ":" in text:
        return text.split(":", 1)[0].strip()
    return chunk_id


def dedupe(doc_ids):
    """Several chunks can share a doc_id; keep the first (best) one."""
    seen, out = set(), []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def main():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    name = COLLECTION_NAME or client.list_collections()[0]
    name = getattr(name, "name", name)
    col = client.get_collection(name)
    print(f"Collection '{name}': {col.count()} chunks")

    store = col.get(include=["documents", "metadatas"])
    ids, texts, metas = store["ids"], store["documents"], store["metadatas"]
    chunk_doc = [doc_id_of(i, m, t) for i, m, t in zip(ids, metas, texts)]
    text_by_doc = {}
    for d, t in zip(chunk_doc, texts):
        text_by_doc.setdefault(d, t)

    embedder = SentenceTransformer(EMBED_MODEL)
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    reranker = CrossEncoder(RERANK_MODEL)

    def dense(q):
        emb = embedder.encode([q], normalize_embeddings=True).tolist()
        res = col.query(query_embeddings=emb, n_results=min(30, col.count()),
                        include=["documents", "metadatas"])
        docs = [doc_id_of(i, m, t) for i, m, t in
                zip(res["ids"][0], res["metadatas"][0], res["documents"][0])]
        return dedupe(docs)[:TOP_K]

    def keyword(q):
        scores = bm25.get_scores(tokenize(q))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        docs = [chunk_doc[i] for i in order if scores[i] > 0]  # positive only
        return dedupe(docs)[:TOP_K]

    def hybrid(q):
        fused = {}
        for ranking in (dense(q), keyword(q)):
            for rank, d in enumerate(ranking, start=1):
                fused[d] = fused.get(d, 0) + 1 / (RRF_K + rank)
        return sorted(fused, key=lambda d: -fused[d])[:TOP_K]

    def rerank(q):
        cands = hybrid(q)
        scores = reranker.predict([(q, text_by_doc[d]) for d in cands])
        return [d for _, d in sorted(zip(scores, cands), key=lambda x: -x[0])]

    retrievers = {"Dense": dense, "BM25": keyword,
                  "Hybrid (RRF)": hybrid, "Hybrid + rerank": rerank}

    golden_path = find_golden_file()
    golden = load_golden(golden_path)
    print(f"Golden file: {golden_path} ({len(golden)} questions)\n")

    ranks = {n: [] for n in retrievers}
    lines = ["| # | Question | Expected | " + " | ".join(retrievers) + " |",
             "|---|---|---|" + "---|" * len(retrievers)]
    for n_q, (q, expected) in enumerate(golden, start=1):
        cells = []
        for name_r, fn in retrievers.items():
            result = fn(q)
            r = result.index(expected) + 1 if expected in result else None
            ranks[name_r].append(r)
            cells.append(str(r) if r else "miss")
        lines.append(f"| {n_q} | {q} | {expected} | " + " | ".join(cells) + " |")

    lines += ["", "| Retriever | Hit Rate@3 | MRR |", "|---|---|---|"]
    for name_r, rs in ranks.items():
        hit3 = sum(1 for r in rs if r and r <= 3) / len(rs)
        mrr = sum(1 / r if r else 0 for r in rs) / len(rs)
        lines.append(f"| {name_r} | {hit3:.3f} | {mrr:.3f} |")

    table = "\n".join(lines)
    print(table)
    OUT_FILE.parent.mkdir(exist_ok=True)
    OUT_FILE.write_text(table, encoding="utf-8")
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
