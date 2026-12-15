"""Compare fresh budget-reader outputs with explicitly reused frozen controls.

This runs outside inference and never writes either source prediction file.
"""
import hashlib
import json
from pathlib import Path
import sys

baseline,budget,output=map(Path,sys.argv[1:])
output.mkdir(parents=True,exist_ok=False)
def load(path):
    rows=[json.loads(line) for line in (path/"predictions.jsonl").read_text().splitlines()]
    assert len(rows)==len({r["sample_id"] for r in rows})
    return rows
old,new=load(baseline),load(budget)
assert {r["sample_id"] for r in old}=={r["sample_id"] for r in new}
by_id={r["sample_id"]:r for r in old}
old_manifest=json.loads((baseline/"manifest.json").read_text())
new_manifest=json.loads((budget/"manifest.json").read_text())
controls=[m for m in old_manifest["config"]["methods"] if m["name"] in ["direct","vicrop","random_padded","highres_padded","selected"]]
methods=[{**m,"name":"route_v1" if m["name"]=="selected" else m["name"]} for m in controls]
methods.append({"name":"selected","kind":"budget_direct"})
result=[]
for row in new:
    previous=by_id[row["sample_id"]]
    assert row["status"]==previous["status"]=="ok"
    assert row["image_sha256"]==previous["image_sha256"]
    pred=row["predictions"]["selected"]
    assert pred["native_visual_tokens"]==previous["predictions"]["direct"]["final_visual_tokens"]
    assert pred["standalone_prefill_visual_tokens"]<=previous["predictions"]["vicrop"]["standalone_prefill_visual_tokens"]
    predictions={"route_v1" if m["name"]=="selected" else m["name"]:previous["predictions"][m["name"]] for m in controls}
    predictions["selected"]=pred
    result.append({**row,"predictions":predictions})
(output/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in result))
provenance={"comparison_only":True,"methods":methods,
    "baseline_origin":baseline.name,"baseline_predictions_sha256":hashlib.sha256((baseline/"predictions.jsonl").read_bytes()).hexdigest(),
    "fresh_method_origin":budget.name,"fresh_predictions_sha256":hashlib.sha256((budget/"predictions.jsonl").read_bytes()).hexdigest(),
    "native_view_tokens_match":True,"cumulative_visual_budget_not_exceeded":True}
(output/"manifest.json").write_text(json.dumps({"config":{"phase":"explicit-frozen-control-reuse","methods":methods},"provenance":provenance},indent=2))
(output/"comparison_provenance.json").write_text(json.dumps(provenance,indent=2))
print(json.dumps({"comparison_samples":len(result),"new_method":"budget_direct","baseline_origin":baseline.name}))
