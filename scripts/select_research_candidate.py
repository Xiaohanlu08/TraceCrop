"""Select one frozen primary candidate using development scores ONLY."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.attention import normalized_entropy

run,output=map(Path,sys.argv[1:])
output.mkdir(parents=True,exist_ok=False)
manifest=json.loads((run/"manifest.json").read_text())
assert manifest["config"]["phase"]=="development-only-layer-scan"
scores=json.loads((run/"scores.json").read_text())
assert hashlib.sha256((run/"predictions.jsonl").read_bytes()).hexdigest()==scores["predictions_sha256"]
rows=[json.loads(line) for line in (run/"predictions.jsonl").read_text().splitlines()]
assert len(rows)==scores["samples"] and scores["failed"]==0
methods=manifest["config"]["methods"]
by_name={m["name"]:m for m in methods}
crop_names=[m["name"] for m in methods if m["kind"] in ["layer","fusion"]]
best=max(crop_names,key=lambda name:scores["accuracy_percent"][name])
baseline=scores["accuracy_percent"]["vicrop"]
alternatives=[{"description":best,"score":scores["accuracy_percent"][best],"method":by_name[best]},
    {"description":"highres_padded","score":scores["accuracy_percent"]["highres_padded"],"method":by_name["highres_padded"]}]
entropy=[normalized_entropy(np.load(run/str(i)/"attention.npy",allow_pickle=False)) for i in range(len(rows))]
for name in ["vicrop",best]:
    for threshold in [0.7,0.8,0.85,0.9,0.95,0.98]:
        branch=[h>=threshold for h in entropy]
        fraction=sum(branch)/len(branch)
        if not 0.1<=fraction<=0.9:
            continue
        values=[scores["per_sample_scores"][row["sample_id"]]["highres_padded" if choose_highres else name]
            for row,choose_highres in zip(rows,branch)]
        alternatives.append({"description":name+"_route_"+str(threshold),"score":100*sum(values)/len(values),
            "highres_fraction":fraction,"method":{"name":"selected","kind":"route","threshold":threshold,"crop":by_name[name]}})
winner=max(alternatives,key=lambda item:item["score"])
selection={"dev_samples":len(rows),"dev_predictions_sha256":scores["predictions_sha256"],
    "baseline_dev_score":baseline,"best_crop":best,"alternatives":alternatives,"winner":winner,
    "holdout_accessed":False,"selection_rule":"max development soft VQA, fixed candidate/threshold order; route branches each >=10%"}
(output/"selection.json").write_text(json.dumps(selection,indent=2))
if winner["score"]<=baseline:
    print("No development improvement; holdout stays sealed",flush=True)
    sys.exit(2)
selected={**winner["method"],"name":"selected"}
config={"phase":"frozen-holdout-v1","layers":manifest["config"]["layers"],
    "fusion_layers":manifest["config"]["fusion_layers"],"dev_selection_sha256":hashlib.sha256((output/"selection.json").read_bytes()).hexdigest(),
    "methods":[{"name":"direct","kind":"direct"},{"name":"vicrop","kind":"baseline"},
        {"name":"random_padded","kind":"random"},{"name":"highres_padded","kind":"highres"},selected]}
(output/"holdout_config.json").write_text(json.dumps(config,indent=2))
print(json.dumps({"winner":winner,"baseline_dev_score":baseline},indent=2))
