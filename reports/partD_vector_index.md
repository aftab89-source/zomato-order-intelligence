# Part D, Task 2: Building the persisted vector index

The index is rebuilt with one command: `python -m scripts.partD_build_index`. The script loads the 18 policies from `data/help_center.json` and stores each one as a string in the form `<doc_id>: <text>`. It embeds these with `sentence-transformers/all-MiniLM-L6-v2` using normalised embeddings. The vectors are saved in a persisted ChromaDB collection called `policies`, which uses cosine distance and is stored in `chroma_db/`. That folder is listed in `.gitignore`. Each record also carries a `category` metadata field taken from its ID (for example, `ZPOL-RF-01` becomes `RF`).

**Chunking check.** The longest policy text is 130 characters on its own and 142 characters as the indexed string. With `RecursiveCharacterTextSplitter(chunk_size=300)`, both versions give 18 chunks, one per document. Every policy is a single short rule that fits easily inside one chunk, so splitting would only break a rule into fragments that lose their meaning, and no document is split. Keeping the `doc_id` inside the indexed string also lets each retrieved result identify its own source.

**Embedding check.** The embedding matrix has shape (18, 384). Every vector has unit length, with a largest deviation from 1 of 1.19e-07. Because the vectors are unit length, cosine similarity equals the dot product, so cosine distance in ChromaDB matches the similarity scores reported here. The same model and normalisation are used for queries.

**Collection count:** 18.

**Metadata-filtered query.** Query: *"How long does it take to get my money back after cancelling?"*, filtered to `category = RF`:

| Rank | doc_id | Similarity | Policy |
|---|---|---|---|
| 1 | ZPOL-RF-02 | 0.5639 | An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| 2 | ZPOL-RF-01 | 0.4331 | Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| 3 | ZPOL-RF-03 | 0.3695 | An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |

The top result, ZPOL-RF-02, is the policy that answers the question. The filter limits the search to refund policies, so policies from other categories can't appear in the results.
