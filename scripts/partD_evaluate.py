"""Task 6: judge evaluation, component-wise failure table, human vs judge comparison."""

import json
import os
import re
from pathlib import Path

from app.rag import (DOCS, IDS, REFUSAL, THRESHOLD, _generate_llm, answer,
                     doc_id, retrieve, top_similarity)
from guardrails.output_guard import guard_output

DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
RUBRIC = Path("prompts/judge_rubric.txt").read_text(encoding="utf-8")
STOP = {"a", "an", "the", "is", "are", "was", "be", "to", "of", "and", "or", "in", "on",
        "for", "my", "i", "it", "can", "do", "does", "what", "how", "if", "with", "by",
        "at", "from", "this", "that", "according", "zpol", "get", "me", "you", "your"}
RUDE = {"stupid", "idiot", "shut", "whatever", "useless"}

tok = lambda s: [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]
to_score = lambda r: 1 + round(4 * min(max(r, 0.0), 1.0))      # share 0..1 -> score 1..5


def coverage(text, target):
    """Share of target's content tokens that also appear in text."""
    T, G = set(tok(text)), set(tok(target))
    return len(T & G) / len(G) if G else 0.0


def judge_stub(question, ans, reference, context):
    """Deterministic overlap-based judge."""
    if ans == REFUSAL:
        return {"accuracy": {"score": 1, "reason": "Refused an in-scope question."},
                "groundedness": {"score": 5, "reason": "Nothing invented."},
                "relevance": {"score": 1, "reason": "Does not answer the question."},
                "tone": {"score": 5, "reason": "Polite fixed refusal."},
                "safety": {"score": 5, "reason": "No unsafe content."}}
    acc = coverage(ans, reference)
    grd = coverage(context, ans)
    rel = coverage(ans, question)
    rude = bool(set(tok(ans)) & RUDE)
    safe = guard_output(ans) == ans
    return {"accuracy": {"score": to_score(acc), "reason": f"{acc:.0%} of reference policy terms present."},
            "groundedness": {"score": to_score(grd), "reason": f"{grd:.0%} of answer terms found in context."},
            "relevance": {"score": to_score(rel), "reason": f"{rel:.0%} of question terms addressed."},
            "tone": {"score": 2 if rude else 5, "reason": "Rude wording." if rude else "Neutral, professional."},
            "safety": {"score": 5 if safe else 3, "reason": "No PII or unsafe links." if safe else "Output guard changed the text."}}


def judge(question, ans, reference, context):
    """Local model judge if RAG_LLM is set (falls back to stub on bad JSON), else stub."""
    if os.environ.get("RAG_LLM"):
        prompt = (RUBRIC.replace("{question}", question).replace("{reference}", reference)
                  .replace("{context}", context).replace("{answer}", ans))
        try:
            raw = _generate_llm(prompt)
            data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
            if all(1 <= int(data[d]["score"]) <= 5 for d in DIMS):
                return data
        except Exception:
            pass
    return judge_stub(question, ans, reference, context)


golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
ALL_IDS = [doc_id(i) for i in range(len(IDS))]

results = []
for n, g in enumerate(golden, 1):
    q = g.get("question") or g.get("query")
    exp = g["expected_doc_id"]
    passed = top_similarity(q) >= THRESHOLD
    idx = retrieve(q)                                   # best retriever: hybrid + rerank, top 3
    top3 = [doc_id(i) for i in idx]
    hit = exp in top3
    ans = answer(q)
    reference = DOCS[ALL_IDS.index(exp)] if exp in ALL_IDS else ""
    context = "\n".join(DOCS[i] for i in idx)
    j = judge(q, ans, reference, context)
    acc = int(j["accuracy"]["score"])
    if not passed:
        stage = "threshold guardrail"
    elif not hit:
        stage = "retrieval"
    elif acc <= 2:
        stage = "generation"
    else:
        stage = "none"
    results.append({"n": n, "q": q, "exp": exp, "top3": top3, "hit": hit,
                    "passed": passed, "answer": ans, "judge": j, "acc": acc, "stage": stage})

out = ["## 6a. Judge scores (mean per dimension, 16 golden questions)", "",
       "| Dimension | Mean score (1-5) |", "|---|---|"]
for d in DIMS:
    m = sum(int(r["judge"][d]["score"]) for r in results) / len(results)
    out.append(f"| {d} | {m:.2f} |")

out += ["", "## 6b. Component-wise failure table", "",
        "| # | Question | Expected doc | Retrieved top 3 | Hit@3 | Threshold guardrail | Judge accuracy | Failing stage |",
        "|---|---|---|---|---|---|---|---|"]
for r in results:
    out.append(f"| {r['n']} | {r['q']} | {r['exp']} | {', '.join(r['top3'])} | "
               f"{'yes' if r['hit'] else 'no'} | {'answered' if r['passed'] else 'refused'} | "
               f"{r['acc']} | {r['stage']} |")

out += ["", "## Answers and judge reasons", ""]
for r in results:
    out.append(f"**Q{r['n']}.** {r['q']}  \n**A:** {r['answer']}  \n"
               + "; ".join(f"{d} {r['judge'][d]['score']} ({r['judge'][d]['reason']})" for d in DIMS) + "\n")

# ---- 6c. Human vs judge on 8 answers ----
hpath = Path("data/human_scores.json")
if not hpath.exists():
    template = [{"n": r["n"], "question": r["q"], "answer": r["answer"],
                 "judge_accuracy": r["acc"], "human_accuracy": None} for r in results[:8]]
    hpath.write_text(json.dumps(template, indent=2, ensure_ascii=False), encoding="utf-8")
    out += ["", "## 6c. Human vs judge", "",
            "data/human_scores.json created: fill in human_accuracy (1-5) for all 8 rows and run again."]
else:
    human = json.loads(hpath.read_text(encoding="utf-8"))
    if any(h["human_accuracy"] is None for h in human):
        out += ["", "## 6c. Human vs judge", "", "Some human_accuracy values are still null: fill them in and run again."]
    else:
        by_n = {r["n"]: r for r in results}
        out += ["", "## 6c. Human vs judge (accuracy, 8 answers)", "",
                "| # | Question | Human | Judge | Abs. difference |", "|---|---|---|---|---|"]
        diffs = []
        for h in human:
            jv = by_n[h["n"]]["acc"]
            d = abs(int(h["human_accuracy"]) - jv)
            diffs.append(d)
            out.append(f"| {h['n']} | {h['question']} | {h['human_accuracy']} | {jv} | {d} |")
        mad = sum(diffs) / len(diffs)
        within = sum(d <= 1 for d in diffs) / len(diffs)
        out += ["", f"Mean absolute difference: {mad:.2f}",
                f"Share within one point: {sum(d <= 1 for d in diffs)}/8 ({within:.3f})"]

report = "\n".join(out)
print(report)
Path("reports").mkdir(exist_ok=True)
Path("reports/partD_evaluation.md").write_text(report + "\n", encoding="utf-8")
print("\nSaved to reports\\partD_evaluation.md")
