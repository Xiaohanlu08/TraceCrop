"""Paired contrasts from already-scored predictions, with image clustering."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics

parser=argparse.ArgumentParser()
for key in ["scores","predictions","a","b","output"]:
    parser.add_argument("--"+key,required=True)
parser.add_argument("--family-size",type=int,default=1)
args=parser.parse_args()
assert args.family_size>0
scores=json.loads(Path(args.scores).read_text())
pred=Path(args.predictions)
assert hashlib.sha256(pred.read_bytes()).hexdigest()==scores["predictions_sha256"]
rows=[json.loads(line) for line in pred.read_text().splitlines()]
per=scores["per_sample_scores"]
assert len(rows)==len({r["sample_id"] for r in rows})==scores["samples"]
assert {r["sample_id"] for r in rows}==set(per)
groups={}
values=[]
for i,row in enumerate(rows):
    groups.setdefault(row["image_sha256"],[]).append(i)
    s=per[row["sample_id"]]
    values.append(s[args.a]-s[args.b])
rng=random.Random(20261215)
blocks=list(groups.values())
boot=[]
for _ in range(5000):
    indices=[i for group in rng.choices(blocks,k=len(blocks)) for i in group]
    boot.append(100*statistics.mean(values[i] for i in indices))
boot.sort()
lo=int(5000*.05/args.family_size/2)
report={"samples":len(rows),"image_groups":len(groups),"contrast":args.a+" minus "+args.b,
    "delta_pp":100*statistics.mean(values),"cluster_bootstrap_95_percent_pp":[boot[124],boot[4874]],
    "family_size":args.family_size,"familywise_interval_level_percent":100*(1-.05/args.family_size),
    "familywise_cluster_bootstrap_percent_pp":[boot[lo],boot[4999-lo]],
    "soft_score_increased":sum(v>0 for v in values),"soft_score_decreased":sum(v<0 for v in values),
    "soft_score_unchanged":sum(v==0 for v in values),
    "zero_to_positive":sum(per[r["sample_id"]][args.b]==0<per[r["sample_id"]][args.a] for r in rows),
    "positive_to_zero":sum(per[r["sample_id"]][args.a]==0<per[r["sample_id"]][args.b] for r in rows)}
Path(args.output).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
