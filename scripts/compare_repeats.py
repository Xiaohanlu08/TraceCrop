"""Compare independent reruns without overwriting either prediction set."""
import json
from pathlib import Path
import sys
import numpy as np

first,second,output=map(Path,sys.argv[1:])
def load(root):
    rows=[json.loads(line) for line in (root/"predictions.jsonl").read_text().splitlines()]
    assert len({r["sample_id"] for r in rows})==len(rows)
    return rows
a,b=load(first),load(second)
assert [r["sample_id"] for r in a]==[r["sample_id"] for r in b]
fields=["direct","vicrop","random_crop","bbox","random_bbox","final_visual_tokens","status"]
changes=[]
max_delta=0.0
for i,(x,y) in enumerate(zip(a,b)):
    for field in fields:
        if x[field]!=y[field]:
            changes.append({"sample_id":x["sample_id"],"field":field,"first":x[field],"second":y[field]})
    att_a=np.load(first/str(i)/"attention.npy",allow_pickle=False)
    att_b=np.load(second/str(i)/"attention.npy",allow_pickle=False)
    assert att_a.shape==att_b.shape
    max_delta=max(max_delta,float(np.abs(att_a-att_b).max()))
report={"samples":len(a),"compared_fields":fields,"changed_fields":changes,"max_attention_absolute_difference":max_delta,
    "note":"timing and peak allocation are independently measured and intentionally not required to match"}
output.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
