#!/usr/bin/env python3
"""Generate copy-edit.jsonl: "add type hints, change nothing else" prompts.

The answer to each prompt is mostly the prompt's own code repeated back, which
is the case n-gram (prompt lookup) speculative decoding is built for. The code
is synthetic and deterministic (fixed seed), so everyone benchmarks the same
requests. Regenerate with:  python3 datasets/make-copy-edit.py
"""
import json
import random
from pathlib import Path

rng = random.Random(42)
NOUNS = ["order", "invoice", "sensor", "reading", "ticket", "shipment", "account", "batch",
         "record", "event", "metric", "session", "payload", "segment", "window", "bucket"]
VERBS = ["normalize", "merge", "score", "filter", "group", "summarize", "validate", "rank",
         "dedupe", "resample", "split", "tag", "clip", "pivot", "flatten", "index"]
FIELDS = ["id", "amount", "status", "created_at", "region", "owner", "weight", "label",
          "count", "priority", "source", "duration"]


def func(i: int) -> str:
    noun, verb = rng.choice(NOUNS), rng.choice(VERBS)
    f1, f2, f3 = rng.sample(FIELDS, 3)
    limit = rng.choice([3, 5, 10, 25, 100])
    thresh = round(rng.uniform(0.1, 0.9), 2)
    name = f"{verb}_{noun}s_{i}"
    return f'''def {name}(items, key="{f1}", limit={limit}, threshold={thresh}):
    """{verb.capitalize()} {noun} rows by {f1}, keeping at most {limit} per group."""
    groups = {{}}
    for item in items:
        if item.get("{f2}") is None:
            continue
        bucket = groups.setdefault(item[key], [])
        bucket.append(item)
    result = []
    for group_key, rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: r.get("{f3}", 0), reverse=True)
        kept = [r for r in rows if r.get("{f3}", 0) >= threshold][:limit]
        if not kept:
            continue
        total = sum(r.get("{f3}", 0) for r in kept)
        result.append({{"key": group_key, "rows": kept, "total": total}})
    return result


def describe_{noun}_{i}(row, verbose=False):
    parts = [str(row.get("{f1}")), str(row.get("{f2}"))]
    if verbose:
        parts.append("{f3}=" + str(row.get("{f3}")))
    return " | ".join(parts)
'''


INSTRUCTION = ("Add Python type hints to every function parameter and return value in the "
               "code below. Change nothing else: keep names, docstrings, logic and formatting "
               "exactly as they are. Reply with only the complete updated code.\n\n")

out = Path(__file__).with_name("copy-edit.jsonl")
with out.open("w") as f:
    for i in range(120):
        code = func(i) + "\n\n" + func(i + 1000)
        f.write(json.dumps({"prompt": INSTRUCTION + "```python\n" + code + "```"}) + "\n")
print(f"wrote {out}")
