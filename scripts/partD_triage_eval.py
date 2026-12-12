import os
import time

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from app.triage import LABELS, classify_ticket, load_prompt

# 1. Take the same 100 evaluation tickets every time
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)
eval_texts = set(sample["text"])
# Check: every category has at least 11 distinct texts not used in the test sample
for category, group in tickets.groupby("category"):
    unused_texts = set(group["text"]) - eval_texts
    assert len(unused_texts) >= 11, (
        f"{category}: only {len(unused_texts)} unused texts"
    )
    print(f"{category}: {len(unused_texts)} unused distinct texts (need at least 11)")


# 2. Load both prompts
prompts = {
    "zero_shot": load_prompt("prompts/triage_zero_shot.txt"),
    "few_shot": load_prompt("prompts/triage_few_shot.txt"),
}

# 3. Check that the few-shot examples are NOT in the test tickets (by text)
examples = [
    line[len("Ticket: "):].strip()
    for line in prompts["few_shot"].splitlines()
    if line.startswith("Ticket: ") and "{ticket}" not in line
]
assert len(examples) == 6, f"Expected 6 examples, found {len(examples)}"
overlap = [e for e in examples if e in eval_texts]
assert not overlap, f"Few-shot examples found in evaluation tickets: {overlap}"
print("Check passed: few-shot examples do not appear in the 100 test tickets.")

# 4. Run both prompts and collect the results
report_lines = []
for name, prompt in prompts.items():
    predictions = []
    start = time.time()
    for i, text in enumerate(sample["text"], start=1):
        label, _ = classify_ticket(text, prompt)
        predictions.append(label if label is not None else "invalid")
        if i % 10 == 0:
            print(f"{name}: {i}/100 tickets done ({time.time() - start:.0f} s)",
                  flush=True)

    y_true = list(sample["category"])
    y_pred = predictions
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    invalid_rate = y_pred.count("invalid") / len(y_pred)

    precision, recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )

    lines = [f"## {name}",
             f"accuracy={accuracy:.3f} invalid_rate={invalid_rate:.2f}"]
    for lab, p, r in zip(LABELS, precision, recall):
        lines.append(f"{lab}: precision={p:.2f} recall={r:.2f}")

    columns = LABELS + (["invalid"] if "invalid" in y_pred else [])
    matrix = (pd.crosstab(pd.Series(y_true, name="true"),
                          pd.Series(y_pred, name="predicted"))
              .reindex(index=LABELS, columns=columns, fill_value=0))
    lines.append(matrix.to_markdown())
    lines.append("")

    text_block = "\n".join(lines)
    print("\n" + text_block)
    report_lines.append(text_block)

# 5. Save the results to a file so they are not lost
os.makedirs("reports", exist_ok=True)
with open("reports/partD_triage_results.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
print("Results saved to reports/partD_triage_results.md")
