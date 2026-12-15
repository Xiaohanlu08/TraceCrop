"""Independent pinned-metric grading; keep each benchmark's scale separate."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.benchmarks import PINS,score_answer
parser=argparse.ArgumentParser()
for key in ["predictions","labels","output"]:
    parser.add_argument("--"+key,required=True)
args=parser.parse_args()
read=lambda p:[json.loads(line) for line in Path(p).read_text().splitlines()]
rows,labels=read(args.predictions),read(args.labels)
assert len(rows)==len(labels)==len({r["sample_id"] for r in rows})==len({r["sample_id"] for r in labels})
targets={r["sample_id"]:r for r in labels}
assert set(targets)=={r["sample_id"] for r in rows}
manifest=json.loads((Path(args.predictions).parent/"manifest.json").read_text())
names=[m["name"] for m in manifest["config"]["methods"]]
assert all(set(row["predictions"])==set(names) for row in rows)
scores={name:[] for name in names}
invalid={name:0 for name in names}
failed={name:0 for name in names}
groups=collections.defaultdict(list)
strata=collections.defaultdict(list)
for i,row in enumerate(rows):
    label=targets[row["sample_id"]]
    assert row["image_sha256"]==label["image_sha256"]
    groups[row["image_sha256"]].append(i)
    strata[label.get("category","all")].append(i)
    for name in names:
        prediction=row["predictions"][name]
        if prediction["status"]!="ok":
            score,bad=0.,False
            failed[name]+=1
        else:
            score,bad=score_answer(prediction["answer"],label,root/"external/benchmark_metrics")
        scores[name].append(score)
        invalid[name]+=int(bad)
dataset=rows[0]["sample_id"].split(":")[0]
cycles=sorted({t.get("cycle_category") for t in labels if "cycle_category" in t})
def average(values,indices):
    if dataset!="hrbench4k":
        return statistics.mean(values[i] for i in indices)
    return statistics.mean(statistics.mean(values[i] for i in indices if targets[rows[i]["sample_id"]]["cycle_category"]==cycle) for cycle in cycles)
all_indices=list(range(len(rows)))
def contrast(a,b):
    delta=[x-y for x,y in zip(scores[a],scores[b])]
    rng=random.Random(20261221)
    blocks=list(groups.values())
    bootstrap=[]
    for _ in range(5000):
        sample=[i for block in rng.choices(blocks,k=len(blocks)) for i in block]
        bootstrap.append(100*average(delta,sample))
    bootstrap.sort()
    family=manifest["config"]["multiple_comparison_family_size"]
    lo=int(5000*.05/family/2)
    return {"delta_pp":100*average(delta,all_indices),"image_cluster_bootstrap_95_percent_pp":[bootstrap[124],bootstrap[4874]],
        "eight_primary_contrasts_interval_percent_pp":[bootstrap[lo],bootstrap[4999-lo]],"family_size":family,
        "familywise_individual_interval_level_percent":100*(1-.05/family),
        "soft_score_increased":sum(v>0 for v in delta),"soft_score_decreased":sum(v<0 for v in delta)}
report={"dataset":dataset,"samples":len(rows),"unique_images":len(groups),"metric":labels[0]["metric"],
    "score_scale":"0-100; do not average unlike metrics across datasets",
    "predictions_sha256":hashlib.sha256(Path(args.predictions).read_bytes()).hexdigest(),
    "reference_git_blobs":PINS,"failed_methods":failed,"invalid_choice_format":invalid,
    "accuracy_percent":{name:100*average(values,all_indices) for name,values in scores.items()},
    "by_category_percent":{category:{name:100*statistics.mean(values[i] for i in indices) for name,values in scores.items()} for category,indices in strata.items()},
    "primary_contrasts":{name+" minus vicrop":contrast(name,"vicrop") for name in ["cache_fixed","supported22"]},
    "exploratory_vs_budget":{name:contrast(name,"budget_direct") for name in ["cache_fixed","supported22"]},
    "costs":{},"per_sample_scores":{row["sample_id"]:{name:scores[name][i] for name in names} for i,row in enumerate(rows)}}
for name in names:
    valid=[r["predictions"][name] for r in rows if r["predictions"][name]["status"]=="ok"]
    report["costs"][name]={"successful_samples":len(valid),"token_limit_hits":sum(p["token_limit_hit"] for p in valid)}
    if valid:
        report["costs"][name].update({key:statistics.mean(p[key] for p in valid) for key in ["standalone_prefill_visual_tokens","standalone_forward_calls","standalone_dense_attention_pairs","accounted_seconds","observed_peak_allocated_bytes"]})
if dataset=="hrbench4k":
    units=collections.defaultdict(list)
    for i,row in enumerate(rows):
        units[targets[row["sample_id"]]["unit_id"]].append(i)
    assert len(units)==200 and all(len(v)==4 for v in units.values())
    report["logical_questions"]=len(units)
    report["secondary_all_four_rotations_correct_percent"]={name:100*statistics.mean(all(values[i]==1 for i in indices) for indices in units.values()) for name,values in scores.items()}
    report["by_option_cycle_percent"]={cycle:{name:100*statistics.mean(values[i] for i in all_indices if targets[rows[i]["sample_id"]]["cycle_category"]==cycle) for name,values in scores.items()} for cycle in cycles}
Path(args.output).write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k in ["dataset","samples","unique_images","metric","accuracy_percent","failed_methods","invalid_choice_format"]},indent=2))
