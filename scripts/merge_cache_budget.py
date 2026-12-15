"""Assemble secondary V3 comparison after both independent V4 runs finish."""
import hashlib
import json
from pathlib import Path
import sys

cache,budget,output=map(Path,sys.argv[1:])
assert not output.exists()
read=lambda p:[json.loads(line) for line in p.read_text().splitlines()]
old,new=read(cache/"predictions.jsonl"),read(budget/"predictions.jsonl")
assert len(old)==len(new)>0
assert [r["sample_id"] for r in old]==[r["sample_id"] for r in new]
assert len({r["sample_id"] for r in old})==len(old)
controls=json.loads((cache/"manifest.json").read_text())["config"]["methods"]
methods=[{**m,"name":"cache_v4" if m["name"]=="selected" else m["name"]} for m in controls]
methods.append({"name":"selected","kind":"budget_direct"})
rows=[]
for a,b in zip(old,new):
    assert a["status"]==b["status"]=="ok" and a["image_sha256"]==b["image_sha256"]
    assert a["predictions"]["vicrop"]["native_visual_tokens"]==b["predictions"]["selected"]["native_visual_tokens"]
    assert b["predictions"]["selected"]["standalone_prefill_visual_tokens"]<=a["predictions"]["vicrop"]["standalone_prefill_visual_tokens"]
    predictions={"cache_v4" if m["name"]=="selected" else m["name"]:a["predictions"][m["name"]] for m in controls}
    predictions["selected"]=b["predictions"]["selected"]
    rows.append({**a,"predictions":predictions})
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
provenance={"comparison_only":True,"baseline_origin":cache.name,"fresh_method_origin":budget.name,
    "baseline_predictions_sha256":sha(cache/"predictions.jsonl"),"fresh_predictions_sha256":sha(budget/"predictions.jsonl"),
    "native_view_tokens_match":True,"cumulative_visual_budget_not_exceeded":True,
    "primary_analysis_location":str(cache.name)+"/scores.json","secondary_comparisons_exploratory":True}
output.mkdir(parents=True)
(output/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
(output/"manifest.json").write_text(json.dumps({"config":{"methods":methods},"provenance":provenance},indent=2))
(output/"comparison_provenance.json").write_text(json.dumps(provenance,indent=2))
print(json.dumps({"samples":len(rows),"status":"merged"}))
