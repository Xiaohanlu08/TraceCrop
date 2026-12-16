"""Independent MMF development scoring, paired image-cluster uncertainty."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import numpy as np
from PIL import Image

parser=argparse.ArgumentParser()
for key in ["predictions","labels","output","reference"]:
    parser.add_argument("--"+key,required=True)
args=parser.parse_args()
path=Path(args.predictions)
rows=[json.loads(line) for line in path.read_text().splitlines()]
labels=[json.loads(line) for line in Path(args.labels).read_text().splitlines()]
assert len(rows)==len(labels)==len({r["sample_id"] for r in rows})==len({r["sample_id"] for r in labels})
targets={r["sample_id"]:r["labels"] for r in labels}
assert set(targets)=={r["sample_id"] for r in rows}
ref=Path(args.reference)
assert hashlib.sha256(ref.read_bytes()).hexdigest()=="e10a99e15c4658f8d0d83a05cc536c835922e701171fce0016718bec021b8c0a"
spec=importlib.util.spec_from_file_location("reference",ref)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
evaluator=module.TextVQAAccuracyEvaluator()
manifest=json.loads((path.parent/"manifest.json").read_text())
names=manifest["config"]["methods"]
scores={name:[] for name in names}
failures={name:0 for name in names}
groups={}
for index,row in enumerate(rows):
    assert set(row["predictions"])==set(names)
    groups.setdefault(row["image_sha256"],[]).append(index)
    trace=path.parent/str(index)
    for name,pred in row["predictions"].items():
        failed=pred["status"]!="ok"
        failures[name]+=int(failed)
        score=0 if failed else evaluator.eval_pred_list([{"pred_answer":pred["answer"],"gt_answers":targets[row["sample_id"]]}])
        scores[name].append(score)
        if not failed:
            inputs=json.loads((trace/(name+"_input.json")).read_text())
            assert sum(t==manifest["image_token_id"] for t in inputs["input_ids"][0])==pred["final_visual_tokens"]
            assert pred["standalone_prefill_visual_tokens"]<=3*pred["native_visual_tokens"]
            if pred["bbox"]:
                base=row["predictions"]["cache_fixed"]
                box=pred["bbox"]
                assert pred["final_visual_tokens"]==base["final_visual_tokens"]
                assert pred["standalone_prefill_visual_tokens"]==base["standalone_prefill_visual_tokens"]
                assert [box[2]-box[0],box[3]-box[1]]==[base["bbox"][2]-base["bbox"][0],base["bbox"][3]-base["bbox"][1]]
                with Image.open(trace/(name+"_crop.png")) as crop:
                    assert crop.size==(box[2]-box[0],box[3]-box[1])
blocks=list(groups.values())
def contrast(a,b):
    delta=np.asarray(scores[a])-np.asarray(scores[b])
    rng=random.Random(20261216)
    bootstrap=[]
    for _ in range(5000):
        indices=[i for block in rng.choices(blocks,k=len(blocks)) for i in block]
        bootstrap.append(100*float(delta[indices].mean()))
    bootstrap.sort()
    return {"delta_pp":100*float(delta.mean()),"exploratory_image_cluster_95_percent_pp":[bootstrap[124],bootstrap[4874]],
        "improved_samples":int((delta>0).sum()),"degraded_samples":int((delta<0).sum())}
contrasts={name+" minus cache_fixed":contrast(name,"cache_fixed") for name in names if name!="cache_fixed"}
for baseline in ["region22","region7","stable22","budget_direct"]:
    contrasts["multiconstraint minus "+baseline]=contrast("multiconstraint",baseline)
report={"scope":"previously unblinded development only; exploratory intervals are not confirmation or SOTA evidence",
    "samples":len(rows),"unique_images":len(blocks),"accuracy_percent":{name:100*statistics.mean(value) for name,value in scores.items()},
    "failed_methods":failures,"contrasts":contrasts,"predictions_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
    "metric":"MMF reference TextVQA soft VQA,20-token decoding","per_sample_scores":{r["sample_id"]:{n:scores[n][i] for n in names} for i,r in enumerate(rows)},
    "verified_actual_visual_budgets_and_crop_geometry":True,"costs":{}}
for name in names:
    valid=[r["predictions"][name] for r in rows if r["predictions"][name]["status"]=="ok"]
    report["costs"][name]={key:statistics.mean(p[key] for p in valid) for key in ["standalone_prefill_visual_tokens","standalone_forward_calls","standalone_dense_attention_pairs","accounted_seconds"]} if valid else {}
    if name not in ["cache_fixed","budget_direct"]:
        report["costs"][name]["changed_crop_samples"]=sum(p["region_diagnostic"]["changed_from_v4"] for p in valid)
Path(args.output).write_text(json.dumps(report,indent=2))
print(json.dumps({k:report[k] for k in ["samples","accuracy_percent","failed_methods","verified_actual_visual_budgets_and_crop_geometry"]}),flush=True)
