"""Disambiguate legacy score timing labels without modifying raw evidence."""
import json
from pathlib import Path
import statistics
import sys

source,destination=map(Path,sys.argv[1:])
manifest=json.loads((source/"manifest.json").read_text())
assert "cache_module_sha256" in manifest
rows=[json.loads(line) for line in (source/"predictions.jsonl").read_text().splitlines()]
assert rows and all(r["status"]=="ok" for r in rows)
methods=[m["name"] for m in manifest["config"]["methods"]]
report={"samples":len(rows),"scope":"method wall time includes localization, generation and trace writes; excludes shared native input sizing",
    "legacy_score_field":"marginal_generation_seconds in scores.json is a legacy label and is NOT generation-only time for this cache runner",
    "limitations":"fixed method order; shared-server contention; no FLOPs or latency equivalence established","methods":{}}
for name in methods:
    pred=[r["predictions"][name] for r in rows]
    report["methods"][name]={"mean_method_wall_seconds":statistics.mean(p["generation_cost"]["seconds"] for p in pred),
        "median_method_wall_seconds":statistics.median(p["generation_cost"]["seconds"] for p in pred),
        "mean_cumulative_visual_prefill_tokens":statistics.mean(p["standalone_prefill_visual_tokens"] for p in pred)}
destination.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
