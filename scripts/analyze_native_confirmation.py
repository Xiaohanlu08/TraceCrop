"""Five locked image-cluster contrasts; independent MMF scores are input."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np

parser=argparse.ArgumentParser()
for key in ["predictions","scores","protocol","output"]:
    parser.add_argument("--"+key,required=True)
args=parser.parse_args()
read=lambda p:json.loads(Path(p).read_text())
protocol=read(args.protocol)
scores=read(args.scores)
predictions=Path(args.predictions)
rows=[json.loads(line) for line in predictions.read_text().splitlines()]
assert hashlib.sha256(predictions.read_bytes()).hexdigest()==scores["predictions_sha256"]
assert len(rows)==scores["samples"]>=protocol["minimum_questions"]
assert protocol["family_size"]==len(protocol["primary_contrasts"])==5
groups={}
for i,row in enumerate(rows):
    groups.setdefault(row["image_sha256"],[]).append(i)
names=sorted({name for pair in protocol["primary_contrasts"] for name in pair})
values=np.asarray([[scores["per_sample_scores"][row["sample_id"]][name] for name in names] for row in rows])
blocks=list(groups.values())
sums=np.asarray([values[indices].sum(axis=0) for indices in blocks])
sizes=np.asarray([len(block) for block in blocks])
rng=random.Random(protocol["seed"])
samples=protocol["bootstrap_resamples"]
draws=np.stack([np.bincount(rng.choices(range(len(blocks)),k=len(blocks)),minlength=len(blocks)) for _ in range(samples)])
bootstrap=(draws@sums)/(draws@sizes)[:,None]
contrasts={}
lo=int(samples*.05/protocol["family_size"]/2)
for a,b in protocol["primary_contrasts"]:
    ai,bi=names.index(a),names.index(b)
    distribution=np.sort(100*(bootstrap[:,ai]-bootstrap[:,bi]))
    delta=values[:,ai]-values[:,bi]
    contrasts[a+" minus "+b]={"delta_pp":100*float(delta.mean()),
        "descriptive_95_percent_pp":[float(distribution[124]),float(distribution[4874])],
        "familywise_individual_99_percent_pp":[float(distribution[lo]),float(distribution[samples-1-lo])],
        "improved_samples":int((delta>0).sum()),"degraded_samples":int((delta<0).sum())}
report={"phase":"frozen image-disjoint confirmation","samples":len(rows),"unique_images":len(groups),
    "metric":scores["metric"],"accuracy_percent":scores["accuracy_percent"],"primary_contrasts":contrasts,
    "family_size":5,"individual_interval_level_percent":99,"bootstrap_resamples":samples,"seed":protocol["seed"],
    "predictions_sha256":scores["predictions_sha256"],"protocol_sha256":hashlib.sha256(Path(args.protocol).read_bytes()).hexdigest(),
    "scope":"independent of project development images; no assertion about model pretraining or unreproduced paper baselines"}
Path(args.output).write_text(json.dumps(report,indent=2))
print(json.dumps({"samples":len(rows),"primary_contrasts":contrasts}),flush=True)
