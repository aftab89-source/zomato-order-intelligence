"""Merge README_PartB.md into README.md, placed just before the Part C section."""
from pathlib import Path

main_path = Path("README.md")
partb_path = Path("README_PartB.md")

main_text = main_path.read_text(encoding="utf-8")
partb_lines = partb_path.read_text(encoding="utf-8").splitlines()

MARKER = "<!-- merged from README_PartB.md -->"
if MARKER in main_text:
    print("Part B is already merged, nothing to do.")
    raise SystemExit

# Move every heading down one level so Part B sits under the main title
converted = []
for line in partb_lines:
    if line.startswith("# "):
        converted.append("## Part B: Delivery Time and Cancellation Risk (details)")
    elif line.startswith("#"):
        converted.append("#" + line)
    else:
        converted.append(line)

partb_block = MARKER + "\n\n" + "\n".join(converted).strip() + "\n\n"

# Put it just before the Part C heading (or at the end if that heading isn't found)
lines = main_text.splitlines(keepends=True)
insert_at = next(
    (i for i, l in enumerate(lines) if l.startswith("## 5. Customer intelligence")),
    None,
)

if insert_at is None:
    print("WARNING: Part C heading not found, adding Part B at the end.")
    new_text = main_text.rstrip() + "\n\n" + partb_block
else:
    new_text = "".join(lines[:insert_at]) + partb_block + "".join(lines[insert_at:])

main_path.write_text(new_text, encoding="utf-8")
print(f"Merged {len(partb_lines)} lines from README_PartB.md into README.md")
