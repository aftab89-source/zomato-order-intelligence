"""Combine all reports/partD_*.md files into one Part D report."""
from pathlib import Path

reports = Path("reports")
target = reports / "partD_support_assistant.md"

# Every Part D report except the combined one, in alphabetical order
parts = sorted(p for p in reports.glob("partD_*.md") if p != target)

intro = """# Part D: Zomato Help-Centre Support Assistant

This report covers the retrieval-augmented support assistant built on the Zomato policy documents:
retrieval and the threshold guardrail, answer generation, input and output guardrails,
and evaluation with an LLM-style judge checked against human grades.
"""

conclusion = """## Conclusion

- Retrieval hit@3 on the golden set is 14/16 (0.875). The two misses (Q1, Q5) are vocabulary
  mismatches, and each one led directly to a wrong answer.
- Generation stays grounded (groundedness, tone and safety all 5.00). Its one error (Q3) came from
  always copying the rank-1 document.
- The combined injection guard blocks all 10 attacks (recall 1.000), at the cost of 2 keyword
  false positives.
- The judge agrees with human accuracy grades (mean absolute difference 0.12, 8/8 within one point),
  but its word-overlap relevance score is unreliable.
- Next steps: add synonyms or query expansion to retrieval, let the generator choose among the top 3
  documents, tighten the keyword list, and switch the judge to an LLM.
"""

sections = [intro]
for p in parts:
    print("Adding", p.name)
    sections.append(f"---\n\n<!-- from {p.name} -->\n\n" + p.read_text(encoding="utf-8").strip() + "\n")
sections.append("---\n\n" + conclusion)

target.write_text("\n".join(sections), encoding="utf-8")
print(f"\nSaved {target} ({len(parts)} sections)")
