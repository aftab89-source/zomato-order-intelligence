import json
from pathlib import Path

golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
path = Path("data/human_scores.json")
rows = json.loads(path.read_text(encoding="utf-8"))

print("Score guide: 5 = correct and complete, 4 = correct but a bit messy,")
print("3 = half correct, 2 = mostly wrong, 1 = wrong policy or refused\n")

for r in rows:
    expected = golden[r["n"] - 1]["expected_doc_id"]
    print("=" * 70)
    print(f"Q{r['n']}: {r['question']}")
    print(f"CORRECT POLICY : {expected}")
    print(f"ASSISTANT SAID : {r['answer']}")
    while True:
        s = input("Your score (1-5): ").strip()
        if s in {"1", "2", "3", "4", "5"}:
            r["human_accuracy"] = int(s)
            break
        print("Please type a number from 1 to 5.")

path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nSaved your 8 scores to data/human_scores.json")
