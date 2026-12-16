"""Independent label-only MMF scoring and exploratory paired development CI."""
import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import numpy as np

parser=argparse.ArgumentParser()
for key in ["predictions","labels","reference","output"]:
    parser.add_argument("--"+key,required=True)
args=parser.parse_args()
path=Path(args.predictions)
read=lambda p:json.loads(Path(p).read_text())
rows=[json.loads(line) for line in path.read_text().splitlines()]
labels=[json.loads(line) for line in Path(args.labels).read_text().splitlines()]
targets={r["sample_id"]:r["labels"] for r in labels}
assert len(rows)==len(labels)==len({r["sample_id"] for r in rows})==len(targets)
assert set(targets)=={r["sample_id"] for r in rows}
assert all(len(value)==10 for value in targets.values())
reference=Path(args.reference)
assert hashlib.sha256(reference.read_bytes()).hexdigest()=="e10a99e15c4658f8d0d83a05cc536c835922e701171fce0016718bec021b8c0a"
spec=importlib.util.spec_from_file_location("mmf_reference",reference)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
evaluator=module.TextVQAAccuracyEvaluator()
manifest=read(path.parent/"manifest.json")
names=manifest["config"]["methods"]
scores={name:[] for name in names}
groups=collections.defaultdict(list)
for i,row in enumerate(rows):
    assert set(row["predictions"])==set(names)
    assert row["status"]=="ok", "Retain and resolve failed engineering runs; do not silently drop IDs"
    groups[row["image_sha256"]].append(i)
    for name in names:
        prediction=row["predictions"][name]
        score=0.0 if prediction["status"]!="ok" else evaluator.eval_pred_list([{"pred_answer":prediction["answer"],"gt_answers":targets[row["sample_id"]]}])
        scores[name].append(score)
blocks=list(groups.values())
group_sums=np.asarray([[sum(scores[name][i] for i in indices) for name in names] for indices in blocks])
sizes=np.asarray([len(indices) for indices in blocks])
rng=random.Random(20261216)
replicates=np.stack([np.bincount(rng.choices(range(len(blocks)),k=len(blocks)),minlength=len(blocks)) for _ in range(5000)])
bootstrap=(replicates@group_sums)/(replicates@sizes)[:,None]
def contrast(a,b):
    values=np.asarray(scores[a])-np.asarray(scores[b])
    means=np.sort(100*(bootstrap[:,names.index(a)]-bootstrap[:,names.index(b)]))
    return {"delta_pp":100*float(values.mean()),"exploratory_image_cluster_95_percent_pp":[float(means[124]),float(means[4874])],
        "improved_samples":int((values>0).sum()),"degraded_samples":int((values<0).sum())}
contrasts={"robust_evidence minus "+name:contrast("robust_evidence",name) for name in names if name!="robust_evidence"}
for name in names:
    if name!="corroborated_evidence":
        contrasts["corroborated_evidence minus "+name]=contrast("corroborated_evidence",name)
for name in ["query_crop","paired_crop","duplicate_pair","confidence_select","entropy_select","evidence_gap","single_null_margin"]:
    contrasts[name+" minus vicrop"]=contrast(name,"vicrop")
contrasts["paired_crop minus duplicate_pair"]=contrast("paired_crop","duplicate_pair")
if "source_v7_manifest" in manifest:
    old_names=manifest["source_v7_manifest"]["config"]["methods"]
    for name in names:
        if name not in old_names:
            for baseline in ["vicrop","confidence_select","entropy_select","evidence_gap"]:
                contrasts[name+" minus "+baseline]=contrast(name,baseline)
report={"scope":manifest.get("evaluation_scope","previously unblinded development only; no independent confirmation or SOTA claim"),
    "metric":"MMF standard TextVQA soft VQA;20-token greedy outputs","samples":len(rows),"unique_images":len(blocks),
    "accuracy_percent":{name:100*statistics.mean(values) for name,values in scores.items()},"contrasts":contrasts,
    "predictions_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
    "per_sample_scores":{row["sample_id"]:{name:values[i] for name,values in scores.items()} for i,row in enumerate(rows)},
    "failed_methods":{name:sum(row["predictions"][name]["status"]!="ok" for row in rows) for name in names},
    "pair_enabled_samples":sum(row["pair_enabled"] for row in rows),
    "probe_skipped_identical_answers":sum(row["scoring_skipped_identical_answers"] for row in rows),
    "selected_view_counts":{name:dict(collections.Counter(row["predictions"][name]["selected_view"] for row in rows)) for name in names},
    "costs":{},"posthoc_candidate_oracle":{"not_deployable":True,"meaning":"Best per-sample generated candidate score using labels, computed only after inference; diagnostic upper bound"}}
for ledger in ["original_vicrop_standalone","complete_bank"]:
    report["costs"][ledger]={key:statistics.mean(row["costs"][ledger][key] for row in rows) for key in ["calls","visual_tokens","dense_attention_pairs"]}
report["costs"]["complete_bank"]["component_seconds_mean"]=statistics.mean(row["costs"]["accounted_seconds"] for row in rows)
oracle=[max(scores[name][i] for name in ["vicrop","query_crop","paired_crop"]) for i in range(len(rows))]
report["posthoc_candidate_oracle"].update({"accuracy_percent":100*statistics.mean(oracle),"samples_with_better_candidate":sum(value>scores["vicrop"][i] for i,value in enumerate(oracle))})
Path(args.output).write_text(json.dumps(report,indent=2))
print(json.dumps({key:report[key] for key in ["samples","accuracy_percent","failed_methods","pair_enabled_samples","probe_skipped_identical_answers"]}),flush=True)
