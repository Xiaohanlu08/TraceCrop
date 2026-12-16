"""Verify frozen controls, exact geometry and raw grids for V6 development."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument("cohort",choices=["dev81","dev501"])
args=parser.parse_args()
name=args.cohort
source=root/"outputs"/("region_v6_"+name)
read=lambda p:json.loads(Path(p).read_text())
rows=lambda p:[json.loads(line) for line in Path(p).read_text().splitlines()]
questions=root/("data/research_split/dev/questions.jsonl" if name=="dev81" else "data/fresh_validation500/questions.jsonl")
qs=rows(questions)
preds=rows(source/"predictions.jsonl")
assert [q["sample_id"] for q in qs]==[p["sample_id"] for p in preds]
manifest=read(source/"manifest.json")
assert hashlib.sha256(questions.read_bytes()).hexdigest()==manifest["questions_sha256"]
for file,digest in manifest["module_sha256"].items():
    assert hashlib.sha256((root/file).read_bytes()).hexdigest()==digest
for shard in manifest.get("shards",[]):
    other=read(Path(shard["source"])/"manifest.json")
    for key in ["config","runner_sha256","module_sha256","generation_config","generation_overrides","model_provenance"]:
        assert manifest[key]==other[key],key
old_v5=root/"outputs"/("reliability_dev81_v1" if name=="dev81" else "reliability_dev501_v1")
old_budget={p["sample_id"]:p for p in rows(old_v5/"predictions.jsonl")}
assert set(old_budget)=={p["sample_id"] for p in preds}
old_v4={p["sample_id"]:(i,p) for i,p in enumerate(rows(root/"outputs/cache_dev81_v1/predictions.jsonl"))} if name=="dev81" else {}
failures=[]
for i,(q,pred) in enumerate(zip(qs,preds)):
    binary=Path(q["image_path"]).read_bytes()
    assert hashlib.sha256(binary).hexdigest()==pred["image_sha256"]==old_budget[pred["sample_id"]]["image_sha256"]
    with Image.open(q["image_path"]) as image:
        width,height=image.size
    trace=source/str(i)
    with np.load(trace/"question_maps.npz",allow_pickle=False) as qm,np.load(trace/"general_maps.npz",allow_pickle=False) as gm:
        keys={str(layer) for layer in manifest["config"]["layers"]}
        assert set(qm.files)==set(gm.files)==keys
        assert all(qm[k].shape==gm[k].shape and qm[k].ndim==2 and np.isfinite(qm[k]).all() and np.isfinite(gm[k]).all() for k in keys)
        assert np.array_equal(qm["22"]/gm["22"],np.load(trace/"attention.npy",allow_pickle=False))
    for method,p in pred["predictions"].items():
        if p["status"]!="ok":
            failures.append({"sample_id":pred["sample_id"],"method":method,"error":p["error"]})
            continue
        if p["bbox"]:
            x1,y1,x2,y2=p["bbox"]
            assert 0<=x1<x2<=width and 0<=y1<y2<=height
    current=pred["predictions"]["budget_direct"]
    prior=old_budget[pred["sample_id"]]["predictions"]["budget_direct"]
    assert current["status"]=="ok"
    for key in ["answer","final_visual_tokens","standalone_prefill_visual_tokens"]:
        assert current[key]==prior[key],(pred["sample_id"],"budget_direct",key)
    if old_v4:
        j,prior_row=old_v4[pred["sample_id"]]
        current=pred["predictions"]["cache_fixed"]
        prior=prior_row["predictions"]["cache_fixed"]
        assert current["status"]=="ok"
        for key in ["answer","bbox","native_visual_tokens","final_visual_tokens","standalone_prefill_visual_tokens"]:
            assert current[key]==prior[key],(pred["sample_id"],"cache_fixed",key)
        assert np.array_equal(np.load(trace/"attention.npy",allow_pickle=False),np.load(root/"outputs/cache_dev81_v1"/str(j)/"cache_fixed_attention.npy",allow_pickle=False))
report={"status":"passed","cohort":name,"samples":len(preds),"same_source_image_bytes_as_prior_development":True,
    "full3N_answers_and_actual_visual_tokens_match_prior_v5":True,"v4_answer_bbox_tokens_and_attention_exact_parity":True if old_v4 else "no prior V4 on this development cohort; not asserted",
    "question_general_layer_grids_finite":True,"crop_bounds_verified":True,"shard_manifest_identities_match":True,"retained_method_failures":failures}
(root/"data/region_v6"/(name+"_control_parity.json")).write_text(json.dumps(report,indent=2))
destination=root/"reports/region_v6"/name
if destination.is_dir():
    (destination/"control_parity.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
