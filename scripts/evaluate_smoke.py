"""Score only frozen predictions, with explicit subset and score limitations."""
import argparse
import hashlib
import json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--predictions",required=True)
parser.add_argument("--labels",required=True)
parser.add_argument("--output",required=True)
args=parser.parse_args()
predictions=Path(args.predictions)
rows=[json.loads(x) for x in predictions.read_text().splitlines()]
labels=[json.loads(x) for x in Path(args.labels).read_text().splitlines()]
assert len({r["sample_id"] for r in rows})==len(rows),"Duplicate predictions"
assert len({r["sample_id"] for r in labels})==len(labels),"Duplicate labels"
assert {r["sample_id"] for r in rows}=={r["sample_id"] for r in labels},"Missing/extra predictions"
targets={r["sample_id"]:r["labels"] for r in labels}
scores={method:0 for method in ["direct","vicrop","random_crop"]}
for row in rows:
    if row["status"]!="ok":
        continue
    for method in scores:
        scores[method]+=int(row[method].strip().casefold() in [str(t).strip().casefold() for t in targets[row["sample_id"]]])
report={"metric":"casefolded exact match for smoke diagnostics, NOT standard TextVQA VQA accuracy",
    "predictions_sha256":hashlib.sha256(predictions.read_bytes()).hexdigest(),
    "samples":len(labels),"failed":sum(r["status"]!="ok" for r in rows),
    "correct":scores,"accuracy":{k:v/len(labels) for k,v in scores.items()}}
Path(args.output).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
