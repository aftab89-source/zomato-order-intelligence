"""Insert interpretation notes into the combined Part D report."""
from pathlib import Path

path = Path("reports/partD_support_assistant.md")
lines = path.read_text(encoding="utf-8").splitlines()

NOTES = {
    "## 6a": """**Interpretation:**
- Groundedness, tone and safety all score 5.00: the assistant only quotes retrieved policy text, so it never invents facts, is never rude and never outputs personal data.
- Accuracy is 4.31: 13 of 16 answers are fully correct; the three failures (Q1, Q3, Q5) pull the mean down.
- Relevance (2.25) is low mainly because the stub judge counts question words in the answer. Q8 gets relevance 1 even though the account-deletion answer is correct, because it uses different words. An LLM judge would score meaning instead.""",

    "## 6b": """**Interpretation:**

| Stage | Failures | Questions |
|---|---|---|
| Threshold guardrail | 0 | none |
| Retrieval (hit@3 = no) | 2 | Q1, Q5 |
| Generation (hit, accuracy lte 2) | 1 | Q3 |
| Correct | 13 | all others |

- Retrieval hit@3 = 14/16 (0.875).
- Q1 and Q5 are retrieval failures that cascade into wrong answers: the correct policy (RF-01, DL-02) was not in the top 3, so the generator answered from wrong documents (RP-09, PY-02). Both are vocabulary mismatches.
- Q3 is a generation failure: RF-03 was retrieved at rank 2, but the answer copied rank-1 RF-02. Fix: better reranking, or let the generator choose among the top 3.
- The threshold guardrail made no false refusals.""",

    "## 6c": """**Interpretation:**
- Mean absolute difference 0.12; 8/8 within one point; 7 of 8 scores match exactly.
- The only gap is Q3: human 1, judge 2, because RF-02 and RF-03 share cancellation-refund words.
- The judge can be trusted for accuracy on this set, but not for relevance (see 6a).
- Limitations: only 8 answers, one grader, scores almost pass/fail. More answers, two graders and an LLM judge would be stronger.""",
}

if "**Interpretation:**" in "\n".join(lines):
    print("Notes already added - nothing changed.")
    raise SystemExit

out, pending = [], None
for line in lines:
    # A new heading ends the previous section: drop the pending note in first
    if line.startswith("## ") or line.startswith("---"):
        if pending:
            out += ["", NOTES[pending], ""]
            print("Added note for", pending)
            pending = None
    for key in NOTES:
        if line.startswith(key):
            pending = key
    out.append(line)

if pending:  # section was at the very end of the file
    out += ["", NOTES[pending], ""]
    print("Added note for", pending)

path.write_text("\n".join(out) + "\n", encoding="utf-8")
print("Saved", path)
