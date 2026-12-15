"""Independent MMF reference scoring, compared sample-by-sample with ViCrop."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys

parser=argparse.ArgumentParser()
parser.add_argument("--predictions",required=True)
parser.add_argument("--labels",required=True)
parser.add_argument("--reference",required=True)
parser.add_argument("--upstream",required=True)
parser.add_argument("--output",required=True)
args=parser.parse_args()
reference=Path(args.reference)
reference_hash=hashlib.sha256(reference.read_bytes()).hexdigest()
assert reference_hash=="e10a99e15c4658f8d0d83a05cc536c835922e701171fce0016718bec021b8c0a"
spec=importlib.util.spec_from_file_location("mmf_reference",reference)
mmf=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mmf)
sys.path.insert(0,args.upstream)
from get_score import get_acc

pred_path=Path(args.predictions)
rows=[json.loads(line) for line in pred_path.read_text().splitlines()]
labels=[json.loads(line) for line in Path(args.labels).read_text().splitlines()]
assert len(rows)==len({r["sample_id"] for r in rows}),"duplicate predictions"
assert len(labels)==len({r["sample_id"] for r in labels}),"duplicate labels"
assert {r["sample_id"] for r in rows}=={r["sample_id"] for r in labels},"missing/extra IDs"
assert all(len(r["labels"])==10 for r in labels)
targets={r["sample_id"]:r["labels"] for r in labels}
evaluator=mmf.TextVQAAccuracyEvaluator()
scores={method:[] for method in ["direct","vicrop","random_crop"]}
differences=[]
for row in rows:
    for method in scores:
        labels=targets[row["sample_id"]]
        prediction=row.get(method,"") if row["status"]=="ok" else ""
        score=evaluator.eval_pred_list([{"pred_answer":prediction,"gt_answers":labels}]) if row["status"]=="ok" else 0.0
        original=get_acc(prediction,labels)/100 if row["status"]=="ok" else 0.0
        if abs(score-original)>1e-8:
            differences.append({"sample_id":row["sample_id"],"method":method,"reference":score,"upstream":original})
        scores[method].append(score)
def paired_interval(a,b):
    values=[x-y for x,y in zip(a,b)]
    rng=random.Random(20261215)
    means=sorted(sum(rng.choice(values) for _ in values)/len(values) for _ in range(5000))
    return {"difference_pp":100*statistics.mean(values),"bootstrap_95_percent_pp":[100*means[124],100*means[4874]]}
report={"metric":"MMF TextVQAAccuracyEvaluator (EvalAI normalization + 10-answer leave-one-out soft VQA score)",
    "samples":len(rows),"failed":sum(r["status"]!="ok" for r in rows),
    "predictions_sha256":hashlib.sha256(pred_path.read_bytes()).hexdigest(),
    "reference_url":"https://raw.githubusercontent.com/facebookresearch/mmf/main/mmf/utils/m4c_evaluators.py",
    "reference_sha256":reference_hash,
    "accuracy_percent":{method:100*statistics.mean(values) for method,values in scores.items()},
    "upstream_score_discrepancies":differences,
    "vicrop_minus_direct":paired_interval(scores["vicrop"],scores["direct"]),
    "vicrop_minus_random":paired_interval(scores["vicrop"],scores["random_crop"]),
    "transitions_vs_direct":{
        "zero_to_positive":sum(a==0 and b>0 for a,b in zip(scores["direct"],scores["vicrop"])),
        "positive_to_zero":sum(a>0 and b==0 for a,b in zip(scores["direct"],scores["vicrop"]))},
    "per_sample_scores":{r["sample_id"]:{m:values[i] for m,values in scores.items()} for i,r in enumerate(rows)}}
Path(args.output).write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!="per_sample_scores"},indent=2))
