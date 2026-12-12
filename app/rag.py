"""Grounded RAG answers: hybrid (dense + BM25, RRF k=60) + cross-encoder rerank,
with a dense cosine-similarity guardrail."""

import os
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "policies"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
PROMPT_FILE = Path("prompts/rag_answer.txt")
REFUSAL = "I don't have information about that. Please contact support."
THRESHOLD = 0.25        # update after running scripts/partD_rag_threshold.py
TOP_K, RRF_K, CONTEXT_DOCS = 10, 60, 3

_tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())

# ---- load index once ----
_col = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(COLLECTION_NAME)
_data = _col.get(include=["documents", "metadatas"])
IDS, DOCS = _data["ids"], _data["documents"]
METAS = _data["metadatas"] or [{} for _ in IDS]
_embedder = SentenceTransformer(EMBED_MODEL)
_reranker = CrossEncoder(RERANK_MODEL)
_bm25 = BM25Okapi([_tok(d) for d in DOCS])


def doc_id(i):
    """Policy ID of chunk i (metadata doc_id if present, else the chunk id)."""
    m = METAS[i] or {}
    return m.get("doc_id") or m.get("id") or IDS[i]


def top_similarity(question):
    """Top dense cosine similarity = 1 - cosine distance."""
    q = _embedder.encode([question], normalize_embeddings=True).tolist()
    res = _col.query(query_embeddings=q, n_results=1)
    return 1 - res["distances"][0][0]


def retrieve(question, k=CONTEXT_DOCS):
    """Hybrid RRF + cross-encoder rerank; returns chunk indices."""
    q = _embedder.encode([question], normalize_embeddings=True).tolist()
    dense = _col.query(query_embeddings=q, n_results=min(TOP_K, len(IDS)))["ids"][0]
    dense_idx = [IDS.index(x) for x in dense]
    scores = _bm25.get_scores(_tok(question))
    bm25_idx = sorted(range(len(DOCS)), key=lambda i: -scores[i])[:TOP_K]
    rrf = {}
    for ranking in (dense_idx, bm25_idx):
        for r, i in enumerate(ranking, 1):
            rrf[i] = rrf.get(i, 0) + 1 / (RRF_K + r)
    cands = sorted(rrf, key=lambda i: -rrf[i])[:TOP_K]
    ce = _reranker.predict([(question, DOCS[i]) for i in cands])
    return [i for _, i in sorted(zip(ce, cands), key=lambda t: -t[0])][:k]


def build_prompt(question, idx):
    context = "\n\n".join(f"[{doc_id(i)}] {DOCS[i]}" for i in idx)
    return PROMPT_FILE.read_text(encoding="utf-8").format(context=context, question=question)


def _generate_stub(question, idx):
    """Deterministic extractive stub: best-overlapping sentences of the top chunk."""
    qt = set(_tok(question))
    sents = re.split(r"(?<=[.!?])\s+", DOCS[idx[0]])
    best = sorted(sents, key=lambda s: -len(qt & set(_tok(s))))[:2]
    return f"According to {doc_id(idx[0])}: " + " ".join(best)


def _generate_llm(prompt):
    """Optional local model; enabled with the env var RAG_LLM=<hf model name>."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = os.environ["RAG_LLM"]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name)
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                     add_generation_prompt=True, return_tensors="pt",
                                     return_dict=True)
    out = model.generate(**inputs, max_new_tokens=150, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def answer(question, threshold=THRESHOLD):
    """Refuse if top cosine similarity is below threshold, else retrieve and generate."""
    if top_similarity(question) < threshold:
        return REFUSAL
    idx = retrieve(question)
    if os.environ.get("RAG_LLM"):
        return _generate_llm(build_prompt(question, idx))
    return _generate_stub(question, idx)
