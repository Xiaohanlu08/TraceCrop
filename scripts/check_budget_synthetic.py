"""Independent exact-match audit for fresh synthetic and blank budget runs."""
import hashlib
import json
from pathlib import Path
import sys

positive,blank,labels_path,output=map(Path,sys.argv[1:])
labels={r["sample_id"]:r["labels"] for r in map(json.loads,labels_path.read_text().splitlines())}
report={"metric":"synthetic casefolded exact match","samples":len(labels)}
for name,directory in [("synthetic",positive),("blank",blank)]:
    rows=[json.loads(line) for line in (directory/"predictions.jsonl").read_text().splitlines()]
    assert len(rows)==len(labels)==len({r["sample_id"] for r in rows})
    assert set(labels)=={r["sample_id"] for r in rows}
    report[name]={"correct":sum(r["predictions"]["selected"]["answer"].strip().casefold() in [t.casefold() for t in labels[r["sample_id"]]] for r in rows),
        "answers":[r["predictions"]["selected"]["answer"] for r in rows],
        "predictions_sha256":hashlib.sha256((directory/"predictions.jsonl").read_bytes()).hexdigest()}
output.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
