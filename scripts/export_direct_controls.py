"""Verify native inputs and unchanged primary predictions before publishing."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

root=Path(__file__).resolve().parents[1]
output=Path(sys.argv[1])
output.mkdir(parents=True,exist_ok=True)
read=lambda p:[json.loads(line) for line in p.read_text().splitlines()]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
sources=[root/"outputs"/f"native_direct_shard{i}" for i in range(5)]
native={}
inventory=[]
proof=[]
for source in sources:
    manifest=json.loads((source/"manifest.json").read_text())
    assert manifest["localization_forward_calls"]==0 and manifest["config"]["native_cap"]==256
    rows=read(source/"predictions.jsonl")
    for i,row in enumerate(rows):
        sid=row["sample_id"]
        assert sid not in native and row["status"]=="ok"
        pred=row["predictions"]["direct"]
        inputs=json.loads((source/str(i)/"input.json").read_text())
        tokens=sum(token==manifest["image_token_id"] for token in inputs["input_ids"][0])
        assert tokens==pred["final_visual_tokens"]==pred["native_visual_tokens"]==pred["standalone_prefill_visual_tokens"]==inputs["budget"]
        native[sid]=row
    proof.append({"run":source.name,"manifest":manifest,"isolation":json.loads((source/"isolation.json").read_text())})
    inventory.extend({"path":source.name+"/"+p.relative_to(source).as_posix(),"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(source.rglob("*")) if p.is_file())
assert len(native)==1502
for before,after in [("fresh501_budget_v4_comparison","fresh501_with_direct"),("final_v4_comparison","final1001_with_direct")]:
    source=root/"outputs"/after
    original=read(root/"outputs"/before/"predictions.jsonl")
    augmented=read(source/"predictions.jsonl")
    assert len(original)==len(augmented)
    for a,b in zip(original,augmented):
        pred=dict(b["predictions"])
        direct=pred.pop("direct")
        assert a=={**b,"predictions":pred}
        assert direct==native[a["sample_id"]]["predictions"]["direct"]
    score=json.loads((source/"scores.json").read_text())
    assert score["predictions_sha256"]==sha(source/"predictions.jsonl")
    destination=output/after
    destination.mkdir(exist_ok=True)
    for name in ["scores.json","predictions.jsonl","manifest.json"]:
        shutil.copyfile(source/name,destination/name)
(output/"native_predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in native.values()))
(output/"artifact_index.json").write_text(json.dumps(inventory,indent=2))
(output/"verification.json").write_text(json.dumps({"samples":len(native),"status":"passed","actual_input_token_counts_verified":True,
    "all_primary_predictions_unchanged":True,"posthoc_reporting_control":True,"sources":proof},indent=2))
print(json.dumps({"samples":len(native),"status":"passed","files":len(inventory)}))
