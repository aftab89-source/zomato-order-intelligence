"""Grounded RAG answers: hybrid (dense + BM25, RRF k=60) + cross-encoder rerank,
with query expansion, a dense cosine-similarity guardrail and one chunk per policy."""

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
TOP_K = 20              # candidates from each retriever (dense and BM25)
RERANK_POOL = 20        # fused candidates sent to the cross-encoder
RRF_K = 60
CONTEXT_DOCS = 3        # unique policies passed to the answer step

# Customer words -> words used in the policy texts
_DELAY = "delay delayed delivery exceeds promised arrival time minutes credit"
_SYNONYMS = {
    "late": _DELAY,
    "delayed": _DELAY,
    "delay": _DELAY,
    "slow": _DELAY,
    "refund": "refund credit wallet compensation",
    "money": "refund credit wallet",
    "compensation": "credit wallet refund",
    "rider": "rider delivery partner",
    "driver": "rider delivery partner",
    "missing": "missing wrong items",
    "wrong": "wrong missing items",
}

_tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())

# ---- load index once ----
_col = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(COLLECTION_NAME)
_data = _col.get(include=["documents", "metadatas"])
IDS, DOCS = _data["ids"], _data["documents"]
METAS = _data["metadatas"] or [{} for _ in IDS]
_POS = {chunk_id: i for i, chunk_id in enumerate(IDS)}   # fast id -> index lookup
_embedder = SentenceTransformer(EMBED_MODEL)
_reranker = CrossEncoder(RERANK_MODEL)
_bm25 = BM25Okapi([_tok(d) for d in DOCS])


def doc_id(i):
    """Policy ID of chunk i (metadata doc_id if present, else the chunk id)."""
    m = METAS[i] or {}
    return m.get("doc_id") or m.get("id") or IDS[i]


def _embed(text):
    return _embedder.encode([text], normalize_embeddings=True).tolist()


def expand_query(question):
    """Append policy vocabulary for known customer words (no change if none match)."""
    extra = [_SYNONYMS[t] for t in dict.fromkeys(_tok(question)) if t in _SYNONYMS]
    return question + " " + " ".join(extra) if extra else question


def top_similarity(question, q_emb=None):
    """Top dense cosine similarity = 1 - cosine distance (on the ORIGINAL question)."""
    q_emb = q_emb or _embed(question)
    res = _col.query(query_embeddings=q_emb, n_results=1)
    return 1 - res["distances"][0][0]


def retrieve(question, k=CONTEXT_DOCS):
    """Expanded query -> hybrid RRF -> cross-encoder rerank; one chunk per policy."""
    eq = expand_query(question)
    n = min(TOP_K, len(IDS))

    # 1) dense retrieval
    dense = _col.query(query_embeddings=_embed(eq), n_results=n)["ids"][0]
    dense_idx = [_POS[x] for x in dense if x in _POS]

    # 2) BM25 retrieval
    scores = _bm25.get_scores(_tok(eq))
    bm25_idx = sorted(range(len(DOCS)), key=lambda i: -scores[i])[:n]

    # 3) reciprocal rank fusion
    rrf = {}
    for ranking in (dense_idx, bm25_idx):
        for r, i in enumerate(ranking, 1):
            rrf[i] = rrf.get(i, 0) + 1 / (RRF_K + r)
    cands = sorted(rrf, key=lambda i: -rrf[i])[:RERANK_POOL]

    # 4) cross-encoder rerank
    ce = _reranker.predict([(eq, DOCS[i]) for i in cands])
    ranked = [i for _, i in sorted(zip(ce, cands), key=lambda t: -t[0])]

    # 5) keep only the best chunk of each policy
    seen, result = set(), []
    for i in ranked:
        pid = doc_id(i)
        if pid not in seen:
            seen.add(pid)
            result.append(i)
        if len(result) == k:
            break
    return result


def retrieve_ids(question, k=CONTEXT_DOCS):
    """Policy IDs of the retrieved chunks (handy for testing/evaluation)."""
    return [doc_id(i) for i in retrieve(question, k)]


def build_prompt(question, idx):
    context = "\n\n".join(f"[{doc_id(i)}] {DOCS[i]}" for i in idx)
    return PROMPT_FILE.read_text(encoding="utf-8").format(context=context, question=question)


def _generate_stub(question, idx):
    """Deterministic extractive stub: best-overlapping sentences of the top chunk."""
    qt = set(_tok(expand_query(question)))
    pid = doc_id(idx[0])
    text = re.sub(rf"^\s*\[?{re.escape(pid)}\]?\s*:?\s*", "", DOCS[idx[0]])  # drop leading ID
    sents = re.split(r"(?<=[.!?])\s+", text)
    best = sorted(range(len(sents)), key=lambda j: -len(qt & set(_tok(sents[j]))))[:2]
    return f"According to {pid}: " + " ".join(sents[j] for j in sorted(best))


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
    if not idx:
        return REFUSAL
    if os.environ.get("RAG_LLM"):
        return _generate_llm(build_prompt(question, idx))
    return _generate_stub(question, idx)
