"""Quick CSV inspector — print row counts per (example_id, method)."""
import csv
import sys
from collections import Counter

path = sys.argv[1]
ctr_method = Counter()
ctr_example = Counter()
ctr_pair = Counter()
with open(path, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        m = row.get("method", "")
        e = row.get("example_id", "")
        ctr_method[m] += 1
        ctr_example[e] += 1
        ctr_pair[(e, m)] += 1

print(f"total methods: {len(ctr_method)}")
for m, n in sorted(ctr_method.items()):
    print(f"  method={m!r} rows={n}")
print(f"total examples: {len(ctr_example)}")
top_examples = ctr_example.most_common(3)
print(f"  top 3 examples by rows: {top_examples}")
pair_counts = Counter(v for v in ctr_pair.values())
print(f"rows per (example, method): {sorted(pair_counts.items())[:10]}")
