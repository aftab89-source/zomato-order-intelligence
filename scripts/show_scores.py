import json

golden = json.load(open("data/golden_set.json", encoding="utf-8"))
rows = json.load(open("data/human_scores.json", encoding="utf-8"))

for r in rows:
    correct = golden[r["n"] - 1]["expected_doc_id"]
    print(f"Q{r['n']}")
    print(f"  QUESTION : {r['question']}")
    print(f"  CORRECT  : {correct}")
    print(f"  SAID     : {r['answer']}")
    print()
