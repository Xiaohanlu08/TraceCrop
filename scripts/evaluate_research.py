"""Score all preregistered methods; labels are read only in this process."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import statistics

parser=argparse.ArgumentParser()
for key in ["predictions","labels","reference","output"]:
    parser.add_argument("--"+key,required=True)
parser.add_argument("--family-size",type=int,default=1)
args=parser.parse_args()
assert args.family_size>=1
path=Path(args.predictions)
rows=[json.loads(line) for line in path.read_text().splitlines()]
labels=[json.loads(line) for line in Path(args.labels).read_text().splitlines()]
assert len(rows)==len({r["sample_id"] for r in rows})
assert len(labels)==len({r["sample_id"] for r in labels})
assert {r["sample_id"] for r in rows}=={r["sample_id"] for r in labels}
reference=Path(args.reference)
assert hashlib.sha256(reference.read_bytes()).hexdigest()=="e10a99e15c4658f8d0d83a05cc536c835922e701171fce0016718bec021b8c0a"
spec=importlib.util.spec_from_file_location("reference",reference)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
evaluator=module.TextVQAAccuracyEvaluator()
targets={r["sample_id"]:r["labels"] for r in labels}
assert all(len(t)==10 for t in targets.values())
methods=list(json.loads((path.parent/"manifest.json").read_text())["config"]["methods"])
names=[m["name"] for m in methods]
scores={name:[] for name in names}
for row in rows:
    if row["status"]=="ok":
        assert set(row["predictions"])==set(names)
    for name in names:
        score=0.0
        if row["status"]=="ok":
            score=evaluator.eval_pred_list([{"pred_answer":row["predictions"][name]["answer"],"gt_answers":targets[row["sample_id"]]}])
        scores[name].append(score)
groups={}
for i,row in enumerate(rows):
    groups.setdefault(row.get("image_sha256",row["sample_id"]),[]).append(i)
indices=list(groups.values())
def interval(values):
    rng=random.Random(20261215)
    means=[]
    for _ in range(5000):
        sample=[v for group in rng.choices(indices,k=len(indices)) for v in group]
        means.append(100*sum(values[i] for i in sample)/len(sample))
    means.sort()
    lo=int(5000*0.05/args.family_size/2)
    return {"95":[means[124],means[4874]],"97.5":[means[62],means[4937]],
        "familywise":[means[lo],means[4999-lo]]}
report={"samples":len(rows),"image_groups":len(groups),"failed":sum(r["status"]!="ok" for r in rows),
    "predictions_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
    "metric":"MMF standard TextVQA soft VQA; cluster bootstrap by image SHA256",
    "bonferroni_family_size":args.family_size,"familywise_interval_level_percent":100*(1-0.05/args.family_size),
    "accuracy_percent":{name:100*statistics.mean(values) for name,values in scores.items()},
    "vs_vicrop":{},"costs":{},"per_sample_scores":{}}
for name in names:
    delta=[a-b for a,b in zip(scores[name],scores["vicrop"])]
    intervals=interval(delta)
    report["vs_vicrop"][name]={"delta_pp":100*statistics.mean(delta),"cluster_bootstrap_95_percent_pp":intervals["95"],
        "cluster_bootstrap_97_5_percent_pp":intervals["97.5"],"familywise_cluster_bootstrap_percent_pp":intervals["familywise"]}
    okay=[r["predictions"][name] for r in rows if r["status"]=="ok"]
    report["costs"][name]={key:statistics.mean(r[key] for r in okay) for key in ["final_visual_tokens","standalone_prefill_visual_tokens","standalone_forward_calls"]}
    report["costs"][name]["marginal_generation_seconds"]=statistics.mean(r["generation_cost"]["seconds"] for r in okay)
for i,row in enumerate(rows):
    report["per_sample_scores"][row["sample_id"]]={name:values[i] for name,values in scores.items()}
Path(args.output).write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ["per_sample_scores","costs"]},indent=2))
