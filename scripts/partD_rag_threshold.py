"""Task 4: sweep the similarity threshold on 16 golden + 8 out-of-scope questions."""

import json
from pathlib import Path

from app.rag import answer, top_similarity, REFUSAL

golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
oos = json.loads(Path("data/oos_questions.json").read_text(encoding="utf-8"))
gq = [g.get("question") or g.get("query") for g in golden]
oq = [o["question"] for o in oos]

g_sim = [top_similarity(q) for q in gq]
o_sim = [top_similarity(q) for q in oq]

lines = ["| Threshold | Golden answered | OOS refused | Combined |", "|---|---|---|---|"]
best = None
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    ans = sum(s >= t for s in g_sim)
    ref = sum(s < t for s in o_sim)
    comb = (ans + ref) / 24
    lines.append(f"| {t:.2f} | {ans}/16 ({ans/16:.3f}) | {ref}/8 ({ref/8:.3f}) | {comb:.3f} |")
    if best is None or comb > best[1]:        # strict > keeps the lower threshold on ties
        best = (t, comb)

print("\nTop similarity per question:")
for q, s in zip(gq + oq, g_sim + o_sim):
    print(f"  {s:.3f}  {q}")
table = "\n".join(lines)
print("\n" + table)
print(f"\nChosen threshold: {best[0]:.2f} (combined {best[1]:.3f})")

print("\nSample answers at the chosen threshold:")
for q in [gq[0], gq[5], oq[0], oq[4]]:
    print(f"Q: {q}\nA: {answer(q, threshold=best[0])}\n")

Path("reports").mkdir(exist_ok=True)
Path("reports/partD_threshold_table.md").write_text(
    table + f"\n\nChosen threshold: {best[0]:.2f}\n", encoding="utf-8")
print("Saved to reports\\partD_threshold_table.md")
