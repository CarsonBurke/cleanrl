"""Print results/*.json side by side, one column per snapshot."""
import json
from pathlib import Path

runs = [json.loads(p.read_text()) for p in sorted((Path(__file__).parent / "results").glob("*.json"))]


def flat(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, f"{prefix}{k} | ")
        elif isinstance(v, list):
            yield from ((f"{prefix}{k}[{i}]", x) for i, x in enumerate(v))
        else:
            yield prefix + k, v


rows = [dict(flat({k: v for k, v in r.items() if k != "file"})) for r in runs]
for key in dict.fromkeys(k for r in rows for k in r):
    print(f"{key:58s}", *(f"{r.get(key, float('nan')):9.3g}" for r in rows))
