"""Rebuild the persisted ChromaDB index of the help-centre policies with one command.

Run from the project folder:  python -m scripts.partD_build_index
"""
import json

import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # CHANGE IF NEEDED
EXPECTED_DIM = 384                                     # CHANGE IF NEEDED
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "policies"

# 1. Load the corpus and build the "<doc_id>: <text>" strings
with open("data/help_center.json", encoding="utf-8") as f:
    docs = json.load(f)

assert len(docs) == 18, f"Expected 18 documents, found {len(docs)}"
ids = [d["doc_id"] for d in docs]
indexed = [f"{d['doc_id']}: {d['text']}" for d in docs]
categories = [d["doc_id"].split("-")[1] for d in docs]  # ZPOL-RF-01 -> RF

# 2. Chunking check: longest document, text alone and indexed string
max_text = max(len(d["text"]) for d in docs)
max_indexed = max(len(s) for s in indexed)
print(f"Number of documents: {len(docs)}")
print(f"Longest policy text alone: {max_text} characters")
print(f"Longest indexed string '<doc_id>: <text>': {max_indexed} characters")

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
chunks_text = sum(len(splitter.split_text(d["text"])) for d in docs)
chunks_indexed = sum(len(splitter.split_text(s)) for s in indexed)
print(f"Chunks with chunk_size=300 (text alone): {chunks_text}")
print(f"Chunks with chunk_size=300 (indexed string): {chunks_indexed}")
assert chunks_text == len(docs) and chunks_indexed == len(docs), "A document was split"
print("Check passed: one document = one chunk.")

# 3. Embed with normalised embeddings (the same model is used later for queries)
model = SentenceTransformer(MODEL_NAME)
embeddings = model.encode(indexed, normalize_embeddings=True)
embeddings = np.asarray(embeddings, dtype=np.float32)

assert embeddings.shape == (len(docs), EXPECTED_DIM), f"Unexpected shape {embeddings.shape}"
norms = np.linalg.norm(embeddings, axis=1)
assert np.all(np.abs(norms - 1.0) < 1e-6), f"Non-unit vectors, norms: {norms}"
print(f"Check passed: dimension {embeddings.shape[1]}, all vectors have unit length "
      f"(max deviation {np.max(np.abs(norms - 1.0)):.2e}).")

# 4. Store in a persisted ChromaDB collection using cosine distance
client = chromadb.PersistentClient(path=CHROMA_DIR)
try:
    client.delete_collection(COLLECTION_NAME)  # rebuild from scratch every run
except Exception:
    pass

collection = client.create_collection(
    name=COLLECTION_NAME,
    configuration={"hnsw": {"space": "cosine"}},
    embedding_function=None,  # we supply our own embeddings
)
collection.add(
    ids=ids,
    documents=indexed,
    embeddings=embeddings.tolist(),
    metadatas=[{"category": c} for c in categories],
)
print(f"Collection '{COLLECTION_NAME}' count: {collection.count()}")

# 5. Demonstrate a metadata-filtered query (refund policies only)
query = "How long does it take to get my money back after cancelling?"
q_emb = model.encode([query], normalize_embeddings=True).tolist()
result = collection.query(
    query_embeddings=q_emb,
    n_results=3,
    where={"category": "RF"},
)
print(f"\nMetadata-filtered query (category = RF): {query}")
for doc_id, dist, doc in zip(result["ids"][0], result["distances"][0], result["documents"][0]):
    print(f"  {doc_id}  similarity={1 - dist:.4f}  {doc}")
