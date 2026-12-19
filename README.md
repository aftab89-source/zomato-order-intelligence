# Zomato Orders – Capstone Project


Cleaning, delivery-time prediction, cancellation prediction and anomaly detection on ~12,000 food-delivery orders.

## Project structure
```
data/            raw, cleaned and split data; flagged orders; help-center docs; eval sets
src/             Parts A–C: cleaning, EDA, features, ETA/cancel/neural models, anomalies, charts
models/          saved models (.joblib, .pt) and cancel threshold
experiments/     experiment log
app/             FastAPI service: main API, RAG, retrieval, triage
guardrails/      input and output guards
prompts/         triage, RAG answer and judge prompts
scripts/         Part D index, retrieval, triage, RAG and evaluation scripts; helpers
mlops/           drift, monitoring, latency test, pipeline gates, responsible-AI tables
tests/           API checks
reports/         write-ups for Parts B–E
docs/            model cards, decisions, verification log, gate and API logs
Dockerfile       container build
requirements.txt pinned dependencies
```


## Free-path choices

| Dependency | What I used |
|---|---|
| Python stack | Python 3.12, CPU only, standard pip wheels on Windows; exact versions pinned in `requirements.txt` |
| Language model | Triage: Qwen2.5-0.5B-Instruct via transformers on CPU (`app/triage.py`). Answers: deterministic stub by default (top retrieved policy sentences, `app/rag.py`); a local model can be enabled with the env var `RAG_LLM=<hf model name>`. Judge: overlap-based stub scorer (`scripts/partD_evaluate.py`). |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 (384-dimensional), run locally (`app/rag.py`) |
| Cross-encoder re-ranker | cross-encoder/ms-marco-MiniLM-L-6-v2, run locally; re-ranks the top 20 candidates after hybrid retrieval (dense + BM25, fused with RRF k=60) (`app/rag.py`) |
| Vector store | ChromaDB, in-process with local persistence |
| BM25 | rank-bm25 |
| Text splitter | langchain-text-splitters 1.2.0 (RecursiveCharacterTextSplitter, chunk_size=300, chunk_overlap=0) (`scripts/partD_build_index.py`) |
| Docker | Image built and run locally; commands and output in the verification log |
| API test client | httpx (for FastAPI TestClient) |




## How to run
```
pip install -r requirements.txt
python -m scripts.partA_clean_and_audit
python src/explore.py
python src/train_eta.py
python src/train_cancel.py
python src/train_neural.py
python src/detect_anomalies.py
python src/make_charts.py
python src/partC.py
```


## Part A: Data foundation and statistical audit
### Data cleaning
- 12,400 rows → 12,000 after removing 400 duplicates
- Two date formats parsed (0 failures), city names standardised to 5 cities
- Dropped rows with `items = 0` → **11,960 clean rows**, 0 missing values


Full audit: [reports/partA_data_audit.md](reports/partA_data_audit.md)

## Part B: Delivery time and cancellation risk
### Delivery-time model
Lasso regression (run R04, alpha ≈ 0.017), chosen from 24 logged runs. Random 80/20 split (random_state=42, stratified on cancelled): 9,568 train / 2,392 test.

Leaky columns (`cancelled`, `refund_issued`) and IDs excluded.

| Metric | Value |
|---|---|
| Final model | Lasso (run R04) |
| Baseline RMSE (predict train mean) | 14.12 min |
| **Model RMSE** | **5.43 min** |
| Model MAE | 4.10 min |
| R² | 0.852 |

The model cuts RMSE by 61.5% compared with the baseline, beating the 30% target (source: `reports/partB_eta_model.md`, Tasks 1 and 6).



### Cancellation model
Logistic regression with default settings (`a_logreg_default`), chosen by best mean cross-validated PR-AUC (0.262; near-tie with the class-weighted version). Only 6.6% of orders are cancelled, so the decision threshold is set to 0.12 by minimising cost (INR 120 per missed cancellation, INR 15 per false alarm).
`refund_issued` and `delivery_time_min` excluded as leakage (with them, test ROC-AUC jumps to 0.997).

| Metric (test set, threshold 0.12) | Value |
|---|---|
| ROC-AUC | 0.779 |
| PR-AUC | 0.337 (no-skill baseline 0.066) |
| Recall (cancelled) | 0.54 |
| Precision (cancelled) | 0.25 |
| Cost | INR 5,249 per 1,000 orders |

The model catches 54% of cancellations, and its flags are about 3.7× more precise than random (0.246 vs 0.066).
Accuracy (0.86) is not used as the main metric, because always predicting "not cancelled" would score about 0.93.
(source: `reports/partB_cancel_risk.md`)



### Model details




It also tests a neural network as a challenger to the logistic-regression cancellation model.
The PyTorch MLP (64-32) scored test PR-AUC 0.277 and cost INR 5,744 per 1,000 orders, against 0.337 and INR 5,249 for logistic regression, so the simpler model is kept.


### Leakage

`refund_issued` is not used in the cancellation model, because it is only known after an order is cancelled. `delivery_time_min` is not used there either.




## Part C: Customer intelligence and anomaly detection
### Customer segments
PCA on customer behaviour, plus item-based collaborative filtering that recommends the top 5 restaurants for Users 1, 2 and 3.

- Code: `src/partC.py`
- Full report: [reports/partC_customer_intelligence.md](reports/partC_customer_intelligence.md)

Users with few ratings (e.g. User 3, 3 ratings) get less varied recommendations, because predictions rely on only a few similar restaurants.



### Anomaly detection
Compared an Isolation Forest with a robust z-score rule (order value vs the city median).

| Method | Flagged | Precision | Recall | F1 |
|---|---|---|---|---|
| Isolation Forest (300 trees, contamination = true anomaly rate) | 120 | 0.99 | 0.99 | 0.99 |
| Robust z-score rule | 120 | 1.00 | 1.00 | 1.00 |

Both methods do very well. The rule catches all 120 known anomalies, and the Isolation Forest catches 119 with 1 false alarm. That is because the anomalies in this dataset were created by inflating order value, so a single feature is enough to separate them.
Real-world fraud would be more varied and harder to detect.




## Part D: Help-Centre Support Assistant

A retrieval-augmented support assistant that answers customer questions using only the Zomato policy documents. It has a similarity threshold, input and output guardrails, and judge-based evaluation.

### What it does

| Task | What it covers | Report |
|---|---|---|
| 1 | Triage of customer queries | `reports/partD_triage_results.md` |
| 2 | Vector index over the policy documents | `reports/partD_vector_index.md` |
| 3 | Retrieval quality (hit@3) | `reports/partD_retrieval_table.md` |
| 4 | Similarity threshold guardrail (refuse when nothing matches well) | `reports/partD_threshold_table.md` |
| 5 | Prompt-injection guard and output guard | `reports/partD_guardrails.md` |
| 6 | Evaluation: judge scores, failure analysis, judge vs human grades | `reports/partD_evaluation.md` |

All six reports are combined in **`reports/partD_support_assistant.md`**, which includes the interpretation notes and a conclusion.

### Key results

| Metric | Result |
|---|---|
| Retrieval hit@3 (golden set) | 14/16 (0.875) |
| Groundedness / tone / safety | 5.00 / 5.00 / 5.00 |
| Answer accuracy (mean) | 4.31 |
| Injection guard recall | 10/10 attacks blocked (1.000), 2 keyword false positives |
| Threshold false refusals | 0 |
| Judge vs human accuracy | mean absolute difference 0.12, 8/8 within one point |

### Rebuilding the combined report

```
python -m scripts.partD_build_index
python -m scripts.partD_retrieval_eval
python -m scripts.partD_triage_eval
python -m scripts.partD_rag_threshold
python -m scripts.partD_guardrails
python -m scripts.partD_evaluate
python -m scripts.build_partD_report
python -m scripts.add_notes
```

`build_partD_report` merges the six task reports in task order. `add_notes` then inserts the interpretation notes for 6a to 6c.

### Known limitations

- Two retrieval misses (Q1, Q5) are vocabulary mismatches, and each one led to a wrong answer.
- The generator always copies the rank-1 document, which caused the Q3 error.
- The stub judge scores relevance by word overlap, so relevance (2.25) underrates correct answers.
- Next steps: query expansion or synonyms, choosing among the top 3 documents, a tighter keyword list for the injection guard, and an LLM judge.

### RAG retrieval fix (14 December 2026)
- Each policy ID now appears only once in the top 3 results.
- Queries are expanded with policy terms (for example, late becomes delay, credit, promised arrival time), so "refund for a late order" now finds `ZPOL-DL-01`.
- The off-topic check still uses the original question, so off-topic questions are still refused.

| Question | Top policy |
|---|---|
| How do I get a refund for a late order? | ZPOL-DL-01 |
| My item was missing from the order | ZPOL-RF-01 |
| I cancelled before the restaurant accepted | ZPOL-RF-02 |
| The rider is not answering my calls | ZPOL-DL-02 |
| Can I cancel after food is being prepared? | ZPOL-RF-03 |


## Part E: Serving, MLOps and Responsible AI

### What it does

- **Serving:** a FastAPI service returns the ETA and cancel-risk predictions. It is packaged with a `Dockerfile`.
- **Release gates:** `mlops/pipeline_gates.py` runs data, model and output checks and exits with code 1 if any gate fails, which blocks the release.
- **Monitoring:** KS and PSI drift checks on model inputs (`reports/drift_tables.md`).
- **Latency test:** `mlops/latency_test.py` measures API response times.
- **Responsible AI:** fairness by city, a privacy review of every data column, model cards, decision records, human oversight bands and a risk register.

### How to run

```
python mlops/drift.py
python mlops/pipeline_gates.py
python mlops/latency_test.py
python mlops/responsible_ai_tables.py
docker build -t zomato-order-intelligence .
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence
```

### Key results

| Check | Result |
|---|---|
| ETA model RMSE | 5.434 min vs a baseline of 14.123 min (62% lower; the gate requires at least 30%) |
| Cancel model PR-AUC | 0.337 vs a positive rate of 0.066 (5.1 times random; the gate requires at least 2 times) |
| Cancel threshold | 0.120 (`models/cancel_threshold.json`) |
| Release gates | Results in `reports/gates_result.json` |
| Latency | Results in `reports/latency_results.json` |
| Human oversight | 5% of orders go to human review; the medium and high bands catch about 54% of cancellations |

### Outputs

| File | Contents |
|---|---|
| `reports/partE_serving_and_responsible_ai.md` | Full responsible AI report |
| `reports/responsible_ai_tables.md` | Fairness and oversight tables generated by the script |
| `reports/drift_tables.md` | Drift results |
| `docs/verification_log.md` | API and serving checks |

### Known limitations

- - One global threshold treats cities unevenly. Mumbai is over-flagged (flag rate 0.190 vs 0.122 in Delhi; flag-rate ratio 0.642) and Bengaluru has the lowest recall (0.455). Flags in those cities go to a human until per-city thresholds can be tested on more data.
- - Each city has only about 25-41 cancellations in the test set, so the fairness numbers are noisy.
- All data is synthetic. The privacy controls describe how real data would be handled.
- No order is ever cancelled or refused automatically.

### API checks
Command (run from the repository root):
```
PYTHONPATH=. python tests/api_checks.py
# Windows PowerShell:
$env:PYTHONPATH="."; python tests/api_checks.py
```
Result: `All API checks passed`, exit code 0. The API and offline predictions match within 1e-9, invalid input returns 422, and the prompt injection is refused.
The full output is saved in `docs/api_checks_after_rag_fix.txt`.

### How to run the API
With Docker:
```
docker build -t zomato-order-intelligence .
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence
```
Without Docker:
```
PYTHONPATH=. uvicorn app.main:app --port 8000
# Windows PowerShell:
$env:PYTHONPATH="."; uvicorn app.main:app --port 8000
```
Then open http://localhost:8000/docs in a browser to try the endpoints.



## Limitations & next steps
- Synthetic data: results, especially the anomaly results, are likely to be better than on real data
- Cancellation model could improve with customer history features (past cancel rate)
- Tune the decision threshold to match business cost of false alarms vs missed cancellations

