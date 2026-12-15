"""Verify the refactored baseline matches the original frozen baseline."""
import json
from pathlib import Path
import sys
import numpy as np

old,new=map(Path,sys.argv[1:])
a=[json.loads(line) for line in (old/"predictions.jsonl").read_text().splitlines()]
b=[json.loads(line) for line in (new/"predictions.jsonl").read_text().splitlines()]
assert len(b)==20
delta=0.0
for i,(x,y) in enumerate(zip(a,b)):
    assert x["sample_id"]==y["sample_id"]
    assert x["direct"]==y["predictions"]["direct"]["answer"]
    assert x["vicrop"]==y["predictions"]["vicrop"]["answer"]
    assert x["random_crop"]==y["predictions"]["random_padded"]["answer"]
    before=np.load(old/str(i)/"attention.npy",allow_pickle=False)
    after=np.load(new/str(i)/"attention.npy",allow_pickle=False)
    delta=max(delta,float(np.abs(before-after).max()))
    token_values={v["final_visual_tokens"] for name,v in y["predictions"].items() if name not in ["direct","highres_padded"]}
    budget_values={v["standalone_prefill_visual_tokens"] for name,v in y["predictions"].items() if name not in ["direct","highres_padded"]}
    assert len(token_values)==1
    assert len(budget_values)==1
report={"samples":20,"original_answers_match":True,"random_answers_match":True,
    "max_attention_absolute_difference":delta,"crop_prefill_budget_matched":True}
(new/"baseline_parity.json").write_text(json.dumps(report,indent=2))
assert delta==0
print(json.dumps(report))
